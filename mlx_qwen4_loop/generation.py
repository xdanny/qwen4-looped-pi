"""Serialized MLX decoding with one reusable, token-exact chat boundary."""

import resource
import sys
import time

import mlx.core as mx
from mlx_lm.generate import generate_step, generation_stream
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.sample_utils import make_logits_processors, make_sampler


class TurnCache:
    def __init__(self):
        self.clear()

    def clear(self):
        self.tokens, self.bank = (), None

    def take(self, prompt):
        # Transfer exclusive ownership. A failed forward can never publish a partial state.
        n = len(self.tokens)
        bank = self.bank if 0 < n < len(prompt) and tuple(prompt[:n]) == self.tokens else None
        self.clear()
        return (n, bank) if bank is not None else (0, None)

    @staticmethod
    def checkpoint(bank, length):
        recurrent, kvs = [], []
        for visit in bank:
            if isinstance(visit, ArraysCache):
                arrays, padding, lengths = visit.state
                # GDN and PLE replace each state array, but mutate their enclosing list.
                recurrent.append((visit, (list(arrays), padding, lengths)))
            elif isinstance(visit, CacheList):
                for kv in visit.caches:
                    if not isinstance(kv, KVCache) or kv.offset != length:
                        raise ValueError("QSA cache disagrees with the turn boundary")
                    kvs.append(kv)
            else:
                raise TypeError(f"Unknown Qwen4 cache type {type(visit).__name__}")
        return recurrent, kvs

    def publish(self, tokens, bank, checkpoint):
        recurrent, kvs = checkpoint
        if any(kv.offset < len(tokens) for kv in kvs):
            raise RuntimeError("QSA cache moved behind the saved boundary")
        for visit, state in recurrent:
            visit.state = state
        # Attention and indexer only append valid rows. Reuse their allocation.
        for kv in kvs:
            kv.trim(kv.offset - len(tokens))
        self.tokens, self.bank = tuple(tokens), bank


class MLXGenerator:
    """Each service has its own model, cache, counters and generation lock."""

    def __init__(self, model, end_tokens, context, prefill_step_size, prefix_cache=True):
        self.model, self.end_tokens, self.context = model, end_tokens, context
        self.step = prefill_step_size
        self.cache = TurnCache() if prefix_cache else None
        self.requests = self.hits = 0
        self.last_metrics = {}

    def _prefill(self, prompt, bank, position):
        # Cut at the same message delimiters and chunk sizes on cold and warm runs.
        # Changing a matmul's sequence dimension can change floating-point rounding.
        boundaries = [i + 1 for i, t in enumerate(prompt[:-1]) if t in self.end_tokens]
        if not boundaries:
            boundaries = [((len(prompt) - 1) // self.step) * self.step]
        with mx.stream(generation_stream):
            for end in boundaries:
                while position < end:
                    stop = min(position + self.step, end)
                    self.model(mx.array(prompt[position:stop])[None], cache=bank)
                    mx.eval([c.state for c in bank])
                    if stop - position == self.step:
                        mx.clear_cache()
                    position = stop
        return boundaries[-1]

    def _processors(self, settings, prefix_ids, first_logits):
        processors = make_logits_processors(presence_penalty=settings["presence_penalty"],
                                            frequency_penalty=settings["frequency_penalty"],
                                            presence_context_size=self.context, frequency_context_size=self.context)
        if processors and len(prefix_ids):
            prefix = mx.array(prefix_ids)

            def with_history(tail, logits):
                history = mx.concatenate([prefix, tail])
                for processor in processors:
                    logits = processor(history, logits)
                return logits

            modifiers = [with_history]
        else:
            modifiers = processors
        if first_logits is not None:
            def capture_first(_, logits):
                if not first_logits:
                    # Preserve the raw bits before a penalty processor updates its input.
                    first_logits.append(mx.array(logits))
                return logits
            modifiers = [capture_first, *modifiers]
        return modifiers

    def __call__(self, prompt, limit, settings, *, first_logits=None):
        start = time.perf_counter()
        self.last_metrics = {}
        reused, bank = self.cache.take(prompt) if self.cache is not None else (0, None)
        if bank is None:
            bank = self.model.make_cache()
        boundary = self._prefill(prompt, bank, reused)
        prefix = prompt[:boundary]
        checkpoint = self.cache.checkpoint(bank, boundary) if self.cache is not None and boundary else None
        sampler = make_sampler(temp=settings["temperature"], top_p=settings["top_p"],
                               top_k=settings["top_k"], min_p=settings["min_p"])
        steps = generate_step(mx.array(prompt[boundary:]), self.model, max_tokens=limit, sampler=sampler,
                              prompt_cache=bank, logits_processors=self._processors(settings, prefix, first_logits),
                              prefill_step_size=self.step)
        count, first, last = 0, None, None
        valid = True
        try:
            for token, _ in steps:
                last = time.perf_counter()
                if first is None:
                    first = last
                count += 1
                yield int(token)
        except Exception:
            valid = False
            raise
        finally:
            steps.close()
            if valid and checkpoint is not None:
                # The next HTTP request may run on a different thread-local stream.
                mx.synchronize(generation_stream)
                self.cache.publish(prefix, bank, checkpoint)
            if first is not None:
                self.requests += 1
                self.hits += int(reused > 0)
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                self.last_metrics = {
                    "prompt_tokens": len(prompt), "cached_tokens": reused, "completion_tokens": count,
                    "prompt_tok_s": (len(prompt) - reused) / (first - start),
                    "decode_tok_s": (count - 1) / (last - first) if count > 1 else None,
                    "time_to_first_token_s": first - start,
                    "cached_token_fraction": reused / len(prompt),
                    "prefix_cache_hit_rate": self.hits / self.requests,
                    "peak_metal_gib": mx.get_peak_memory() / 2**30 if mx.metal.is_available() else None,
                    "peak_process_rss_gib": rss / (2**30 if sys.platform == "darwin" else 2**20),
                }

"""Model-state inputs and the drained, single-engine adapter reload operation."""

from __future__ import annotations

import asyncio
import weakref
from pathlib import Path

import torch

# The pinned Qwen4 renderer encodes each delimiter as one reserved token.
TOOL_OPEN, TOOL_CLOSE = 248058, 248059


def packed_tool_mask(input_ids, starts, history, request_indices, computed):
    """True after consuming a token outside an open tool call. All indexing stays on device."""
    offsets = torch.arange(history.shape[1], device=history.device)
    rows = history.index_select(0, request_indices.long())
    prefix = offsets < computed[:, None]
    last_open = torch.where(prefix & (rows == TOOL_OPEN), offsets, -1).amax(1)
    last_close = torch.where(prefix & (rows == TOOL_CLOSE), offsets, -1).amax(1)
    index = torch.arange(input_ids.numel(), device=input_ids.device)
    row = torch.searchsorted(starts[1:].contiguous(), index, right=True).clamp_max(len(computed) - 1)
    opened = torch.where(input_ids == TOOL_OPEN, index, -1).cummax(0).values
    closed = torch.where(input_ids == TOOL_CLOSE, index, -1).cummax(0).values
    has_delimiter = torch.maximum(opened, closed) >= starts[row]
    return torch.where(has_delimiter, closed > opened, last_close[row] >= last_open[row])


def tool_guard_model_state(native_state):
    class ToolGuardState(native_state):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.loop_mask = torch.ones(self.max_num_tokens, device=self.device, dtype=torch.bool)

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            values = super().prepare_dummy_inputs(num_reqs, num_tokens)
            values["loop_cd_mask"] = self.loop_mask[:num_tokens]
            return values

        def prepare_inputs(self, input_batch, req_states):
            values = super().prepare_inputs(input_batch, req_states)
            n, requests = input_batch.num_tokens, input_batch.num_reqs
            if n:
                indices = input_batch.idx_mapping[:requests].long()
                active = packed_tool_mask(input_batch.input_ids[:n], input_batch.query_start_loc[:requests + 1],
                                          req_states.all_token_ids.gpu, indices,
                                          req_states.num_computed_tokens.gpu[indices])
                self.loop_mask[:n].copy_(active)
            values["loop_cd_mask"] = self.loop_mask[:input_batch.num_tokens_after_padding]
            return values

    return ToolGuardState


def _synchronize(tensor):
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


class LoopedWorkerExtension:
    """Worker RPCs used together by reload_engine_loop_adapters on the engine client."""

    def _loop_model(self):
        model = self.model_runner.get_model()
        if not hasattr(model, "stage_loop_adapters"):
            raise ValueError("This worker needs a looped model to reload adapters")
        return model

    def prepare_loop_adapter_reload(self, profile):
        self._staged_loop_reload = None
        model = self._loop_model()
        digest, manifest, policy, copies = model.stage_loop_adapters(profile)
        self._staged_loop_reload = (digest, model.policy_epoch, Path(profile), manifest, policy, copies)
        return digest

    @torch.no_grad()
    def reload_loop_adapters(self, digest, *, drained=False):
        model = self._loop_model()
        candidate = getattr(self, "_staged_loop_reload", None)
        if not drained or candidate is None or candidate[:2] != (digest, model.policy_epoch):
            raise ValueError("Use reload_engine_loop_adapters to drain requests and select a staged policy")
        if getattr(self.model_runner, "execute_model_state", None) is not None:
            raise RuntimeError("The worker still has an outstanding forward")
        self._staged_loop_reload = None
        _, _, profile, manifest, policy, copies = candidate
        if digest != model.policy_digest:
            # All allocations finish before publication. A failing device stays paused at the client.
            backups = [(dst, dst.clone()) for dst, _ in copies]
            try:
                for dst, value in copies:
                    dst.copy_(value)
                _synchronize(model.execution.cd_omega_buf)
            except Exception:
                for dst, backup in backups:
                    dst.copy_(backup)
                _synchronize(model.execution.cd_omega_buf)
                raise
            model._policy = model.execution.policy = policy
            model.policy_digest = digest
            model.policy_epoch += 1
        model._profile_path, model._manifest = profile, manifest
        return {"sha256": digest, "epoch": model.policy_epoch}


_engine_locks = weakref.WeakKeyDictionary()


async def reload_engine_loop_adapters(engine, profile):
    """Serialize updates, drain admissions and drop prefix/recurrent state before resuming."""
    lock = _engine_locks.setdefault(engine, asyncio.Lock())
    async with lock:
        await engine.pause_generation(mode="wait", clear_cache=False)
        try:
            digests = await engine.collective_rpc("prepare_loop_adapter_reload", args=(str(profile),))
            if len(digests) != 1:
                raise ValueError("Loop reload requires one worker")
            if not await engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True):
                raise RuntimeError("Could not evict prior-policy KV, recurrent and PLE prefix blocks")
        except BaseException:
            await engine.resume_generation()
            raise
        # A transport/device failure during commit has an unknown outcome. Keep admissions paused.
        result = await engine.collective_rpc("reload_loop_adapters", args=(digests[0],), kwargs={"drained": True})
        await engine.resume_generation()
        return result[0]

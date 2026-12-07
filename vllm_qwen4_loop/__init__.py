r"""Install with `python -m pip install ./vllm_qwen4_loop` in the Qwen4 NVIDIA environment.

Set QWEN4_LOOP_PROFILE to the checkpoint's profile.json and launch, for example,

    vllm serve Qwen/Qwen4-35B-A3B-FP8 --language-model-only --tokenizer-mode qwen4 \
      --hf-overrides '{"architectures":["LoopedQwen4MoeForConditionalGeneration"]}' \
      --engram-config '{"cpu_offload":true}' --kv-cache-dtype bfloat16 \
      --attention-config '{"indexer_kv_dtype":"bf16"}' --additional-config '{"gdn_prefill_backend":"triton"}' \
      --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --worker-extension-cls vllm_qwen4_loop.worker_ext.LoopedWorkerExtension \
      --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
"""

import hashlib
import os
from pathlib import Path

STOCK = "Qwen4MoeForConditionalGeneration"
ARCH = "LoopedQwen4MoeForConditionalGeneration"
SCHEMA = "qwen4_loop_pi_v1"
SCHEMA_V2 = "qwen4_loop_pi_v2"


def register():
    from vllm import ModelRegistry
    from vllm.config.engram import _NGRAM_LAYER_FIELDS
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    if STOCK not in ModelRegistry.get_supported_archs():
        raise RuntimeError(f"The Qwen4 vLLM build must register {STOCK}")
    if STOCK not in MODELS_CONFIG_MAP:
        raise RuntimeError(f"The Qwen4 vLLM build must register the model verifier for {STOCK}")
    base_config = MODELS_CONFIG_MAP[STOCK]
    if _NGRAM_LAYER_FIELDS.get(STOCK) != "ple_layer_ids":
        raise RuntimeError("The Qwen4 Engram registry must use ple_layer_ids")
    if RENDERER_REGISTRY.renderers["qwen4"][1] != "Qwen4Renderer":
        raise RuntimeError("The native Qwen4Renderer is required")
    if "qwen4" not in TokenizerRegistry.tokenizers:
        raise RuntimeError("The native qwen4 tokenizer mode is required")

    existing = MODELS_CONFIG_MAP.get(ARCH)
    if getattr(existing, "_loop_stock_verifier", None) is base_config and ARCH in ModelRegistry.get_supported_archs():
        _NGRAM_LAYER_FIELDS[ARCH] = "ple_layer_ids"
        return

    class LoopModelConfig(base_config):
        _loop_stock_verifier = base_config

        @staticmethod
        def verify_and_update_model_config(model_config):
            base_config.verify_and_update_model_config(model_config)
            if model_config.tokenizer_mode == "auto":
                model_config.tokenizer_mode = "qwen4"
            if model_config.tokenizer_mode != "qwen4":
                raise ValueError("Select --tokenizer-mode qwen4 for the loop profile")

        @staticmethod
        def verify_and_update_config(config):
            base_config.verify_and_update_config(config)
            path = os.environ.get("QWEN4_LOOP_PROFILE")
            if not path:
                raise ValueError("Set QWEN4_LOOP_PROFILE to a profile.json file")
            # additional_config contributes to the native vLLM compile hash.
            stamp = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            config.additional_config = {**(config.additional_config or {}), "qwen4_loop_profile_sha256": stamp}
            if os.environ.get("VLLM_LOOPED_CONTROL_T1") == "1":
                config.additional_config["qwen4_loop_control_t1"] = True

    # This release selects the renderer by tokenizer mode. The alias needs
    # the same selection and hybrid-cache/PLE verifier as the stock model.
    MODELS_CONFIG_MAP[ARCH] = LoopModelConfig
    _NGRAM_LAYER_FIELDS[ARCH] = _NGRAM_LAYER_FIELDS[STOCK]
    ModelRegistry.register_model(ARCH, f"vllm_qwen4_loop.model:{ARCH}")

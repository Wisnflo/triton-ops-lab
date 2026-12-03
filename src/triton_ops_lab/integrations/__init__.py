"""Inference engine and LLM end-to-end integrations for triton_ops_lab."""

from .hf_patch import (
    DEEPSEEK_MLA_PRESETS,
    GQA_PRESETS,
    CompressedMLAKVCache,
    DeepSeekMLAAttention,
    DeepSeekMLABlock,
    DeepSeekMLAConfig,
    DeepSeekMLALM,
    GQAAttention,
    GQAConfig,
    GQALM,
    GQATransformerBlock,
    StaticKVCache,
    patch_hf_model,
    unpatch_hf_model,
)
from .serving_backend import (
    AttentionMetadata,
    TritonOpsLabAttentionBackend,
    TritonOpsLabAttentionImpl,
    prepare_gqa_decode_cpp,
)

__all__ = [
    "AttentionMetadata",
    "CompressedMLAKVCache",
    "DEEPSEEK_MLA_PRESETS",
    "DeepSeekMLAAttention",
    "DeepSeekMLABlock",
    "DeepSeekMLAConfig",
    "DeepSeekMLALM",
    "GQAAttention",
    "GQAConfig",
    "GQALM",
    "GQATransformerBlock",
    "GQA_PRESETS",
    "StaticKVCache",
    "TritonOpsLabAttentionBackend",
    "TritonOpsLabAttentionImpl",
    "patch_hf_model",
    "prepare_gqa_decode_cpp",
    "unpatch_hf_model",
]

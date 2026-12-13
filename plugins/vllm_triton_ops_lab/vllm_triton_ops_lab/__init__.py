"""Out-of-tree vLLM general plugin entry point for ``triton_ops_lab``."""

from __future__ import annotations


def register() -> str:
    """Register ``TRITON_OPS_LAB`` in vLLM's V1 attention backend registry."""
    from triton_ops_lab.integrations.vllm_plugin import register as _register

    return _register()


__all__ = ["register"]

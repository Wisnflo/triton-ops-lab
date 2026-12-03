"""Architecture- & protocol-aware tuning pruning and frozen policy-v2 schema.

Leaves ``policy.py`` byte-for-byte untouched so ``configs/policy-v1.json`` retains
its cryptographic ``feature_implementation_sha256`` seal while adding Phase 3/3.5
per-architecture (``sm_86``/``sm_89``/``sm_80``/reserved ``sm_90a``) and
per-protocol (``cuda_event`` vs ``cuda_graph``) candidate pruning and policy-v2.
"""

import hashlib
import json
import math
from pathlib import Path

from .policy import NEIGHBORS, SHORTLIST, config_key, features

POLICY_V2_SCHEMA = 2
SUPPORTED_PROTOCOLS = ("cuda_graph", "cuda_event")

ARCH_PROFILES = {
    "sm_86": {
        "name": "NVIDIA A10 / Ampere GA102",
        "min_stages": 2,
        "max_stages": 3,
        "allowed_warps": (4,),
        "long_attn_warps": (4, 8),
        "allowed_groups": (4, 8),
        "max_smem_bytes": 99 * 1024,
        "max_warps_per_sm": 48,
        "supports_tma": False,
        "warp_specialize": False,
    },
    "sm_89": {
        "name": "NVIDIA L4 / Ada AD104",
        "min_stages": 2,
        "max_stages": 3,
        "allowed_warps": (4,),
        "long_attn_warps": (4, 8),
        "allowed_groups": (4, 8),
        "max_smem_bytes": 99 * 1024,
        "max_warps_per_sm": 48,
        "supports_tma": False,
        "warp_specialize": False,
    },
    "sm_80": {
        "name": "NVIDIA A100 / Ampere GA100",
        "min_stages": 3,
        "max_stages": 5,
        "allowed_warps": (4, 8),
        "long_attn_warps": (4, 8),
        "allowed_groups": (4, 8),
        "max_smem_bytes": 163 * 1024,
        "max_warps_per_sm": 64,
        "supports_tma": False,
        "warp_specialize": False,
    },
    "sm_90a": {
        "name": "NVIDIA Hopper H100/H20 (reserved)",
        "min_stages": 3,
        "max_stages": 5,
        "allowed_warps": (4, 8),
        "long_attn_warps": (4, 8),
        "allowed_groups": (4, 8),
        "max_smem_bytes": 227 * 1024,
        "max_warps_per_sm": 64,
        "supports_tma": True,
        "warp_specialize": True,
    },
}


def detect_arch(capability=None):
    """Map CUDA compute capability tuple ``(major, minor)`` to a canonical arch tag."""
    if capability is None:
        import torch

        if torch.cuda.is_available():
            capability = tuple(torch.cuda.get_device_capability())
        else:
            return "sm_86"
    major, minor = int(capability[0]), int(capability[1])
    if (major, minor) == (8, 0):
        return "sm_80"
    if (major, minor) == (8, 6):
        return "sm_86"
    if (major, minor) == (8, 9):
        return "sm_89"
    if major >= 9:
        return "sm_90a"
    return "sm_86"


def arch_profile(arch):
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported architecture profile: {arch!r}")
    return ARCH_PROFILES[arch]


def estimate_smem_bytes(op, cfg, shape, elem_bytes=2):
    """Conservative shared-memory footprint estimate for pipeline pruning."""
    stages = cfg["stages"]
    if op == "attention":
        d = shape[-1]
        # K[BN, D] + V[BN, D] buffered per stage (Q resides primarily in registers).
        return stages * 2 * cfg["bn"] * d * elem_bytes
    bk = cfg.get("bk", 32)
    return stages * (cfg["bm"] + cfg["bn"]) * bk * elem_bytes


def _base_arch_pool(op, shape, arch, protocol):
    prof = arch_profile(arch)
    if protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"Unsupported timing protocol: {protocol!r}")
    if op == "attention":
        seq_len = shape[2]
        if arch in {"sm_86", "sm_89"}:
            if seq_len >= 512:
                # Long-sequence large-tile pool (fits 99 KB SMEM cap on A10/L4).
                return [
                    dict(bm=64, bn=32, warps=4, stages=2),
                    dict(bm=64, bn=64, warps=4, stages=2),
                    dict(bm=128, bn=32, warps=4, stages=2),
                    dict(bm=128, bn=64, warps=4, stages=2),
                    dict(bm=128, bn=64, warps=8, stages=2),
                    dict(bm=64, bn=32, warps=4, stages=3),
                    dict(bm=128, bn=32, warps=4, stages=2, eviction_policy="q_first_kv_last"),
                    dict(bm=128, bn=64, warps=8, stages=2, eviction_policy="q_first_kv_last"),
                ]
            if protocol == "cuda_event":
                return [
                    dict(bm=32, bn=32, warps=4, stages=2),
                    dict(bm=64, bn=32, warps=4, stages=2),
                    dict(bm=32, bn=64, warps=4, stages=2),
                    dict(bm=64, bn=64, warps=4, stages=2),
                ]
            return [
                dict(bm=32, bn=32, warps=4, stages=2),
                dict(bm=64, bn=32, warps=4, stages=2),
                dict(bm=32, bn=64, warps=4, stages=2),
                dict(bm=64, bn=64, warps=4, stages=3),
                dict(bm=64, bn=32, warps=4, stages=3),
            ]
        # sm_80 (164 KB SMEM, 64 warps/SM) and reserved sm_90a: deeper pipelines & 4/8 warps.
        return [
            dict(bm=32, bn=32, warps=4, stages=3),
            dict(bm=64, bn=32, warps=4, stages=3),
            dict(bm=32, bn=64, warps=4, stages=3),
            dict(bm=64, bn=64, warps=4, stages=4),
            dict(bm=64, bn=64, warps=8, stages=4),
            dict(bm=128, bn=64, warps=8, stages=3),
        ]

    if op == "matmul":
        if arch in {"sm_86", "sm_89"}:
            if protocol == "cuda_event":
                return [
                    dict(bm=32, bn=32, bk=32, warps=4, stages=2, group=4),
                    dict(bm=32, bn=64, bk=32, warps=4, stages=2, group=8),
                    dict(bm=64, bn=64, bk=32, warps=4, stages=2, group=8),
                    dict(bm=64, bn=64, bk=64, warps=4, stages=3, group=8),
                ]
            return [
                dict(bm=32, bn=32, bk=32, warps=4, stages=2, group=4),
                dict(bm=32, bn=64, bk=32, warps=4, stages=2, group=8),
                dict(bm=64, bn=64, bk=32, warps=4, stages=2, group=8),
                dict(bm=64, bn=64, bk=32, warps=4, stages=3, group=8),
                dict(bm=64, bn=64, bk=64, warps=4, stages=3, group=8),
                dict(bm=32, bn=64, bk=64, warps=4, stages=3, group=8),
                dict(bm=64, bn=128, bk=32, warps=4, stages=3, group=8),
                dict(bm=128, bn=64, bk=32, warps=4, stages=3, group=4),
            ]
        # sm_80 / sm_90a: stages 3..5, warps in (4, 8)
        return [
            dict(bm=32, bn=64, bk=32, warps=4, stages=3, group=8),
            dict(bm=64, bn=64, bk=32, warps=4, stages=3, group=8),
            dict(bm=64, bn=64, bk=64, warps=4, stages=4, group=8),
            dict(bm=64, bn=128, bk=32, warps=8, stages=4, group=8),
            dict(bm=128, bn=64, bk=32, warps=8, stages=4, group=8),
            dict(bm=128, bn=128, bk=32, warps=8, stages=5, group=8),
        ]

    if op == "conv2d":
        if arch in {"sm_86", "sm_89"}:
            return [
                dict(bm=32, bn=32, bk=32, warps=4, stages=2),
                dict(bm=32, bn=64, bk=32, warps=4, stages=2),
                dict(bm=64, bn=64, bk=32, warps=4, stages=2),
                dict(bm=64, bn=64, bk=64, warps=4, stages=3),
            ]
        return [
            dict(bm=32, bn=32, bk=32, warps=4, stages=3),
            dict(bm=32, bn=64, bk=32, warps=4, stages=3),
            dict(bm=64, bn=64, bk=32, warps=4, stages=4),
            dict(bm=64, bn=128, bk=32, warps=8, stages=4),
            dict(bm=64, bn=64, bk=64, warps=4, stages=4),
        ]
    raise ValueError(f"Unsupported operator for architecture pool: {op!r} ({prof['name']})")


def prune_candidates(op, shape, *, arch="sm_86", protocol="cuda_graph", budget=8):
    """Return architecture- and protocol-pruned candidate configs for an operator."""
    if not 1 <= budget <= 8:
        raise ValueError("budget must be in 1..8")
    if op not in {"matmul", "attention", "conv2d"}:
        return [None]
    prof = arch_profile(arch)
    pool = _base_arch_pool(op, shape, arch, protocol)
    is_long_attn = op == "attention" and shape[2] >= 512
    allowed_warps = prof["long_attn_warps"] if is_long_attn else prof["allowed_warps"]

    # Enforce hard microarchitecture constraints (SMEM cap, stage cap, warp cap, L2 swizzle).
    filtered = []
    for cfg in pool:
        if not (prof["min_stages"] <= cfg["stages"] <= prof["max_stages"]):
            continue
        if cfg["warps"] not in allowed_warps:
            continue
        if op == "matmul" and cfg.get("group", 8) not in prof["allowed_groups"]:
            continue
        if estimate_smem_bytes(op, cfg, shape) > prof["max_smem_bytes"]:
            continue
        filtered.append(cfg)

    extent = (
        shape[2]
        if op == "attention"
        else shape[0]
        if op == "matmul"
        else shape[0] * shape[2] * shape[3]
    )
    sized = [c for c in filtered if c["bm"] <= max(32, extent)]
    if op == "attention" and shape[-1] == 128 and not is_long_attn:
        sized = [c for c in sized if c["bm"] * c["bn"] <= 2048]
    if not sized:
        sized = filtered[:1]
    return sized[:budget]


class FrozenPolicyV2:
    """Architecture- and protocol-scoped frozen nearest-shape policy (schema_version=2)."""

    def __init__(self, data, digest=None):
        if (
            data.get("schema_version") != POLICY_V2_SCHEMA
            or data.get("purpose") != "development_only"
        ):
            raise ValueError("Only frozen development-trained v2 policies are accepted")
        if data.get("neighbors") != NEIGHBORS or data.get("shortlist") != SHORTLIST:
            raise ValueError("Policy algorithm/hyperparameters changed")
        self.data, self.sha256 = data, digest
        self.default_arch = data.get("default_arch", "sm_86")

    @classmethod
    def load(cls, filename):
        content = Path(filename).read_bytes()
        data = json.loads(content)
        if (
            data.get("feature_implementation_sha256")
            != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        ):
            raise ValueError("Frozen policy-v2 feature implementation does not match this source")
        return cls(data, hashlib.sha256(content).hexdigest())

    def _resolve_group(self, case, arch=None, protocol="cuda_graph"):
        target_arch = arch or self.default_arch
        key = f"{target_arch}:{protocol}:{case['op']}:{case['dtype']}"
        if key in self.data["groups"]:
            return self.data["groups"][key]
        fallback = f"{target_arch}:cuda_graph:{case['op']}:{case['dtype']}"
        if fallback in self.data["groups"]:
            return self.data["groups"][fallback]
        raise ValueError(f"Frozen policy-v2 has no coverage for {key}")

    def rank(self, case, *, arch=None, protocol="cuda_graph"):
        vector = features(case)
        group = self._resolve_group(case, arch=arch, protocol=protocol)
        donors = []
        for sample in group["samples"]:
            if len(sample["features"]) != len(vector):
                raise ValueError("Incompatible policy-v2 feature schema")
            distance = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(vector, sample["features"], strict=True))
            )
            donors.append((distance, sample))
        donors.sort(key=lambda x: (x[0], x[1]["identity"]))
        if not donors:
            raise ValueError("No development donors")
        selected = donors[:NEIGHBORS]
        exact = [x for x in selected if x[0] < 1e-12]
        if exact:
            selected = exact
        weight_sum = sum(1 / (0.25 + d) ** 2 for d, _ in selected)
        scores = []
        for index, cfg in enumerate(group["pool"]):
            score = (
                sum(sample["relative_costs"][index] / (0.25 + d) ** 2 for d, sample in selected)
                / weight_sum
            )
            if not math.isfinite(score) or score <= 0:
                raise ValueError("Invalid frozen candidate cost")
            scores.append(dict(config=dict(cfg), predicted_relative_cost=score))
        scores.sort(key=lambda x: (x["predicted_relative_cost"], config_key(x["config"])))
        return scores

    def choose(self, case, *, arch=None, protocol="cuda_graph"):
        return self.rank(case, arch=arch, protocol=protocol)[0]["config"]

    def shortlist(self, case, *, arch=None, protocol="cuda_graph"):
        result = [x["config"] for x in self.rank(case, arch=arch, protocol=protocol)[:SHORTLIST]]
        default = self._resolve_group(case, arch=arch, protocol=protocol)["pool"][0]
        if default not in result:
            result.append(dict(default))
        return result

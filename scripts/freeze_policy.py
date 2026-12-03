"""Fit a committed policy from a complete development study, never from eval.

All donor measurements and compilation identities are retained in the external
study archive. The small output stores sufficient statistics plus their hashes.
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from triton_ops_lab.artifacts import project_root, write_json
from triton_ops_lab.analysis.study import audit_study
from triton_ops_lab.benchmarks.config import assert_disjoint, identity, load_config
from triton_ops_lab.benchmarks.selection import candidates
from triton_ops_lab.policy import NEIGHBORS, SHORTLIST, POLICY_SCHEMA, config_key, features


def fit(study_path, output):
    started = time.perf_counter()
    path = Path(study_path)
    state = json.loads((path / "suite-status.json").read_text())
    if not state["complete"] or state["suite"]["purpose"] != "development":
        raise ValueError("A complete development suite is required; eval/replication is forbidden")
    audited = audit_study(path, "development")
    search_acquisition_ms = sum(
        float(item["row"]["tuning_ms"])
        for item in audited["rows"]
        if item["job"]["mode"] == "cuda_graph" and item["row"]["backend"] == "triton_search"
    )
    holdout = load_config(project_root() / "configs/eval.json")
    grouped, pools, sources = defaultdict(list), {}, []
    measured_environment = None
    for job in state["jobs"]:
        if job["job"]["mode"] != "cuda_graph":
            continue
        run = path / job["job"]["label"] / "raw"
        metrics = list(run.glob("*/metrics.csv"))
        if len(metrics) != 1:
            raise ValueError("Missing or duplicate development run")
        f = metrics[0]
        meta = json.loads((f.parent / "metadata.json").read_text())
        if (
            not meta["complete"]
            or meta["environment"]["git_dirty"]
            or meta["environment"]["git_commit"] != state["environment"]["git_commit"]
        ):
            raise ValueError("Unverified development provenance")
        assert_disjoint(meta["config"], holdout)
        by_id = {c["id"]: c for c in meta["config"]["cases"]}
        for row in csv.DictReader(f.open()):
            if row["backend"] != "triton_search":
                continue
            case = by_id[row["case_id"]]
            if measured_environment is None:
                measured_environment = meta["environment"]
            elif measured_environment != meta["environment"]:
                raise ValueError("Development measurement environments differ")
            if row["status"] != "passed":
                raise ValueError("Correctness/compilation failure must be resolved before freezing")
            attempts = json.loads(row["candidates"])
            if any(x["status"] != "passed" for x in attempts):
                raise ValueError("Every intended development candidate must pass before freeze")
            key = (case["op"], case["dtype"], identity(case))
            pool = candidates(case["op"], case["shape"], "search", 6)
            if [x["config"] for x in attempts] != pool:
                raise ValueError("Candidate-pool version mismatch")
            pools[case["op"] + ":" + case["dtype"]] = pool
            grouped[key].append(
                (case, {config_key(x["config"]): float(x["median_ms"]) for x in attempts})
            )
        sources.append(
            dict(
                run=f.parent.name,
                metrics_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                source_commit=meta["environment"]["git_commit"],
                source_sha256=meta["environment"]["source_sha256"],
            )
        )
    data = dict(
        schema_version=POLICY_SCHEMA,
        purpose="development_only",
        policy_id="nearest-shape-v1",
        frozen_at=datetime.now(timezone.utc).isoformat(),
        neighbors=NEIGHBORS,
        shortlist=SHORTLIST,
        training_environment=measured_environment,
        offline_development_search_ms=search_acquisition_ms,
        development_suite_elapsed_seconds=sum(j["seconds"] for j in state["jobs"]),
        acquisition_cost_note="Search acquisition is the sum of all three Graph donor-search runs; suite time also includes controls and ablation. CPU fitting alone excludes data acquisition.",
        selection_metric="cuda-graph-replay-v2 candidate medians normalized within each donor",
        source_measurements=sources,
        feature_implementation_sha256=hashlib.sha256(
            (project_root() / "src/triton_ops_lab/policy.py").read_bytes()
        ).hexdigest(),
        groups={},
    )
    for (op, dtype, sample_identity), values in sorted(grouped.items()):
        if len(values) != 3:
            raise ValueError("Require three Graph development runs per donor")
        pool_key = op + ":" + dtype
        pool = pools[pool_key]
        medians = [statistics.median(v[config_key(cfg)] for _, v in values) for cfg in pool]
        if any(not math.isfinite(x) or x <= 0 for x in medians):
            raise ValueError("Invalid development measurements")
        best = min(medians)
        group = data["groups"].setdefault(pool_key, dict(pool=pool, samples=[]))
        group["samples"].append(
            dict(
                identity=sample_identity,
                features=features(values[0][0]),
                candidate_medians_ms=medians,
                relative_costs=[x / best for x in medians],
            )
        )
    if set(data["groups"]) != {
        op + ":" + dtype
        for op in ("matmul", "attention", "conv2d")
        for dtype in ("float16", "bfloat16")
    }:
        raise ValueError("Missing an intended operator/dtype training group")
    if Path(output).exists():
        raise ValueError("Refusing to replace an already frozen policy")
    data["offline_fitting_ms"] = (time.perf_counter() - started) * 1000
    write_json(output, data)
    print(output, hashlib.sha256(Path(output).read_bytes()).hexdigest())


def fit_v2(study_path, output, *, arch=None, protocols=("cuda_graph", "cuda_event")):
    """Fit a schema_version=2 architecture- and protocol-scoped policy from development data."""
    from triton_ops_lab.policy_v2 import (
        ARCH_PROFILES,
        POLICY_V2_SCHEMA,
        SUPPORTED_PROTOCOLS,
        detect_arch,
    )

    started = time.perf_counter()
    path = Path(study_path)
    state = json.loads((path / "suite-status.json").read_text())
    if not state["complete"] or state["suite"]["purpose"] != "development":
        raise ValueError("A complete development suite is required; eval/replication is forbidden")
    audit_study(path, "development")
    holdout = load_config(project_root() / "configs/eval.json")
    grouped, pools, sources = defaultdict(list), {}, []
    measured_environment = None
    target_arch = arch

    for job in state["jobs"]:
        mode = job["job"]["mode"]
        if mode not in protocols or mode not in SUPPORTED_PROTOCOLS:
            continue
        run = path / job["job"]["label"] / "raw"
        metrics = list(run.glob("*/metrics.csv"))
        if len(metrics) != 1:
            raise ValueError("Missing or duplicate development run")
        f = metrics[0]
        meta = json.loads((f.parent / "metadata.json").read_text())
        if (
            not meta["complete"]
            or meta["environment"]["git_dirty"]
            or meta["environment"]["git_commit"] != state["environment"]["git_commit"]
        ):
            raise ValueError("Unverified development provenance")
        assert_disjoint(meta["config"], holdout)
        if target_arch is None:
            cap = (meta["environment"].get("gpu") or {}).get("capability")
            target_arch = detect_arch(tuple(cap)) if cap else "sm_86"
        by_id = {c["id"]: c for c in meta["config"]["cases"]}
        for row in csv.DictReader(f.open()):
            if row["backend"] != "triton_search":
                continue
            case = by_id[row["case_id"]]
            if measured_environment is None:
                measured_environment = meta["environment"]
            elif measured_environment != meta["environment"]:
                raise ValueError("Development measurement environments differ")
            if row["status"] != "passed":
                raise ValueError("Correctness/compilation failure must be resolved before freezing")
            attempts = json.loads(row["candidates"])
            if any(x["status"] != "passed" for x in attempts):
                raise ValueError("Every intended development candidate must pass before freeze")
            pool = [x["config"] for x in attempts]
            group_key = f"{target_arch}:{mode}:{case['op']}:{case['dtype']}"
            if group_key in pools and pools[group_key] != pool:
                raise ValueError(f"Candidate-pool mismatch within {group_key}")
            pools[group_key] = pool
            grouped[(group_key, identity(case))].append(
                (case, {config_key(x["config"]): float(x["median_ms"]) for x in attempts})
            )
        sources.append(
            dict(
                run=f.parent.name,
                mode=mode,
                metrics_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                source_commit=meta["environment"]["git_commit"],
                source_sha256=meta["environment"]["source_sha256"],
            )
        )

    if not grouped:
        raise ValueError("No matching development search measurements found for policy-v2")

    data = dict(
        schema_version=POLICY_V2_SCHEMA,
        purpose="development_only",
        policy_id=f"arch-protocol-v2-{target_arch}",
        default_arch=target_arch,
        arch_profiles=ARCH_PROFILES,
        frozen_at=datetime.now(timezone.utc).isoformat(),
        neighbors=NEIGHBORS,
        shortlist=SHORTLIST,
        training_environment=measured_environment,
        source_measurements=sources,
        feature_implementation_sha256=hashlib.sha256(
            (project_root() / "src/triton_ops_lab/policy_v2.py").read_bytes()
        ).hexdigest(),
        groups={},
    )
    for (group_key, sample_identity), values in sorted(grouped.items()):
        pool = pools[group_key]
        medians = [statistics.median(v[config_key(cfg)] for _, v in values) for cfg in pool]
        if any(not math.isfinite(x) or x <= 0 for x in medians):
            raise ValueError("Invalid development measurements")
        best = min(medians)
        group = data["groups"].setdefault(group_key, dict(pool=pool, samples=[]))
        group["samples"].append(
            dict(
                identity=sample_identity,
                features=features(values[0][0]),
                candidate_medians_ms=medians,
                relative_costs=[x / best for x in medians],
            )
        )
    if Path(output).exists():
        raise ValueError("Refusing to replace an already frozen policy")
    data["offline_fitting_ms"] = (time.perf_counter() - started) * 1000
    write_json(output, data)
    print(output, hashlib.sha256(Path(output).read_bytes()).hexdigest())


def tune_and_freeze_v2(
    output,
    *,
    arch=None,
    protocols=("cuda_graph", "cuda_event"),
    warmup=8,
    samples=15,
    repeats=8,
    overwrite=False,
):
    """Run live GPU tuning strictly on disjoint development configs and freeze policy-v2."""
    from triton_ops_lab.artifacts import environment
    from triton_ops_lab.benchmarks.cases import make_callable, make_inputs, oracle
    from triton_ops_lab.benchmarks.runner import measure
    from triton_ops_lab.ops import require_cuda
    from triton_ops_lab.policy_v2 import (
        ARCH_PROFILES,
        POLICY_V2_SCHEMA,
        SUPPORTED_PROTOCOLS,
        detect_arch,
        prune_candidates,
    )
    from triton_ops_lab.validation import compare

    require_cuda()
    if Path(output).exists() and not overwrite:
        raise ValueError(f"Refusing to replace an already frozen policy: {output}")

    started = time.perf_counter()
    root = project_root()
    holdout = load_config(root / "configs/eval.json")
    dev_files = (
        root / "configs/study/gemm-dev.json",
        root / "configs/study/attention-dev.json",
        root / "configs/study/conv-dev.json",
    )
    target_arch = arch or detect_arch()
    env = environment()
    groups = {}

    for dev_file in dev_files:
        dev_cfg = load_config(dev_file)
        assert_disjoint(dev_cfg, holdout)
        for protocol in protocols:
            if protocol not in SUPPORTED_PROTOCOLS:
                raise ValueError(f"Unsupported protocol: {protocol!r}")
            timing = dict(mode=protocol, warmup=warmup, samples=samples, repeats=repeats)
            by_group = defaultdict(list)
            for case in dev_cfg["cases"]:
                by_group[(case["op"], case["dtype"])].append(case)
            for (op, dtype), cases in sorted(by_group.items()):
                ref_shape = (
                    [256, 256, 256]
                    if op == "matmul"
                    else [1, 2, 256, 64]
                    if op == "attention"
                    else [1, 16, 32, 32, 32, 3]
                )
                pool = prune_candidates(op, ref_shape, arch=target_arch, protocol=protocol, budget=8)
                group_key = f"{target_arch}:{protocol}:{op}:{dtype}"
                samples_out = []
                for case in cases:
                    args, model = make_inputs(case, "cuda", seed=dev_cfg["seed"])
                    expected = oracle(case, args, model)
                    medians = []
                    for cfg in pool:
                        fn = make_callable(case, args, model, "triton_prepared", config=cfg)
                        acc = compare(fn(), expected, op, dtype)
                        if not acc["passed"]:
                            raise RuntimeError(
                                f"Dev candidate failed accuracy ({group_key}/{case['id']}): {cfg} -> {acc}"
                            )
                        m = measure(fn, timing, expected, case)
                        medians.append(float(m["median_ms"]))
                    best = min(medians)
                    samples_out.append(
                        dict(
                            identity=identity(case),
                            features=features(case),
                            candidate_medians_ms=medians,
                            relative_costs=[x / best for x in medians],
                        )
                    )
                groups[group_key] = dict(pool=pool, samples=samples_out)

    data = dict(
        schema_version=POLICY_V2_SCHEMA,
        purpose="development_only",
        policy_id=f"arch-protocol-v2-{target_arch}",
        default_arch=target_arch,
        arch_profiles=ARCH_PROFILES,
        frozen_at=datetime.now(timezone.utc).isoformat(),
        neighbors=NEIGHBORS,
        shortlist=SHORTLIST,
        training_environment=env,
        source_measurements=[dict(dev_config=str(p.relative_to(root))) for p in dev_files],
        feature_implementation_sha256=hashlib.sha256(
            (root / "src/triton_ops_lab/policy_v2.py").read_bytes()
        ).hexdigest(),
        groups=groups,
        offline_fitting_ms=(time.perf_counter() - started) * 1000,
    )
    write_json(output, data)
    print(output, hashlib.sha256(Path(output).read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?")
    parser.add_argument("--output", default="configs/policy-v1.json")
    parser.add_argument("--schema", choices=["v1", "v2"], default="v1")
    parser.add_argument("--arch", default=None)
    parser.add_argument("--tune-live", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.tune_live:
        tune_and_freeze_v2(args.output, arch=args.arch, overwrite=args.overwrite)
    elif args.schema == "v2":
        if not args.study:
            raise SystemExit("study directory is required unless --tune-live is passed")
        fit_v2(args.study, args.output, arch=args.arch)
    else:
        if not args.study:
            raise SystemExit("study directory is required")
        fit(args.study, args.output)


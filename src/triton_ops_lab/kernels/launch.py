"""Pre-bound CompiledKernel launch helper for Triton 3.4.0 and 3.7-3.9+ dual-ABI compatibility."""

from dataclasses import dataclass
import re

from .capture import capture

_TRITON_VER_CACHE = None
_APPROX_FDIV_CACHE = None
_SM_COUNT_CACHE: dict[int, int] = {}
_CAPABILITY_CACHE: dict[int, tuple[int, int]] = {}
_PROFILE_CACHE: dict[int, "DeviceProfile"] = {}


@dataclass(frozen=True)
class DeviceProfile:
    """Cached CUDA hardware architecture profile replacing fragile ``num_sms >= 100`` proxies."""

    sm_count: int
    capability: tuple[int, int]
    max_smem_optin: int
    l2_cache_bytes: int

    @property
    def has_large_smem(self) -> bool:
        """True on GPUs with >=140 KB opt-in shared memory/block (A100 163 KB, H100 227 KB, B200)."""
        return self.max_smem_optin >= 140 * 1024

    @property
    def is_datacenter_high_bw(self) -> bool:
        """True on high-SM, large-SMEM datacenter GPUs (A100/H100/B200); False on L4/A10/RTX 4090."""
        return self.sm_count >= 100 and self.has_large_smem

    @property
    def supports_native_fp8(self) -> bool:
        return self.capability >= (8, 9)


_DEFAULT_PROFILE = DeviceProfile(
    sm_count=58,
    capability=(8, 9),
    max_smem_optin=101376,
    l2_cache_bytes=48 * 1024 * 1024,
)


def triton_version_tuple(version_str=None):
    """Parse Triton version string into a ``(major, minor, patch)`` integer tuple.

    Returns ``(0, 0, 0)`` if Triton is not installed or the version cannot be parsed.
    """
    global _TRITON_VER_CACHE
    if version_str is None:
        if _TRITON_VER_CACHE is not None:
            return _TRITON_VER_CACHE
        try:
            import triton

            version_str = getattr(triton, "__version__", "")
        except Exception:
            return (0, 0, 0)
        parsed = triton_version_tuple(version_str)
        _TRITON_VER_CACHE = parsed
        return parsed
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", str(version_str))
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def has_approx_fdiv():
    """Return True when ``triton.language.fdiv(..., approx=True)`` is available (Triton 3.7-3.9+)."""
    global _APPROX_FDIV_CACHE
    if _APPROX_FDIV_CACHE is not None:
        return _APPROX_FDIV_CACHE
    try:
        import inspect

        import triton.language as tl

        fdiv = getattr(tl, "fdiv", None)
        if fdiv is None:
            _APPROX_FDIV_CACHE = False
            return False
        sig = inspect.signature(fdiv)
        _APPROX_FDIV_CACHE = "approx" in sig.parameters
        return _APPROX_FDIV_CACHE
    except Exception:
        return False


def _resolve_cuda_index(device) -> int:
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        if device.index is not None:
            return int(device.index)
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    return 0


def _fallback_smem_optin(cap: tuple[int, int]) -> int:
    major, minor = cap
    if major >= 9:
        return 232448  # Hopper sm_90 / Blackwell sm_100+ (227 KB opt-in)
    if (major, minor) == (8, 0):
        return 166912  # Ampere A100 sm_80 (163 KB opt-in)
    if major == 8:
        return 101376  # Ampere sm_86 / Ada sm_89 (99 KB opt-in)
    return 49152


def _fallback_l2_bytes(cap: tuple[int, int]) -> int:
    major, minor = cap
    if major >= 9:
        return 50 * 1024 * 1024
    if (major, minor) == (8, 0):
        return 40 * 1024 * 1024
    if (major, minor) == (8, 9):
        return 48 * 1024 * 1024
    if (major, minor) == (8, 6):
        return 6 * 1024 * 1024
    return 4 * 1024 * 1024


def device_profile(device) -> DeviceProfile:
    """Return cached ``DeviceProfile`` (SM count, capability, opt-in SMEM, L2 size)."""
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        idx = _resolve_cuda_index(device)
        cached = _PROFILE_CACHE.get(idx)
        if cached is not None:
            return cached
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(idx)
            cap = (int(props.major), int(props.minor))
            sm_count = int(props.multi_processor_count)
            smem_optin = int(
                getattr(props, "shared_memory_per_block_optin", 0)
                or getattr(props, "max_shared_memory_per_block", 0)
                or 0
            )
            # Some PyTorch builds expose only the 48 KB default limit in max_shared_memory_per_block.
            if smem_optin <= 49152 and cap >= (8, 0):
                smem_optin = max(smem_optin, _fallback_smem_optin(cap))
            l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
            if l2_bytes <= 0:
                l2_bytes = _fallback_l2_bytes(cap)
            prof = DeviceProfile(
                sm_count=sm_count,
                capability=cap,
                max_smem_optin=smem_optin,
                l2_cache_bytes=l2_bytes,
            )
            _PROFILE_CACHE[idx] = prof
            _SM_COUNT_CACHE[idx] = sm_count
            _CAPABILITY_CACHE[idx] = cap
            return prof
    return _DEFAULT_PROFILE


def device_sm_count(device) -> int:
    """Return cached SM count for a CUDA device (zero per-call driver property query)."""
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        idx = _resolve_cuda_index(device)
        cached = _SM_COUNT_CACHE.get(idx)
        if cached is not None:
            return cached
        return device_profile(device).sm_count
    return _DEFAULT_PROFILE.sm_count


def device_capability(device) -> tuple[int, int]:
    """Return cached ``(major, minor)`` compute capability for a CUDA device."""
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        idx = _resolve_cuda_index(device)
        cached = _CAPABILITY_CACHE.get(idx)
        if cached is not None:
            return cached
        return device_profile(device).capability
    return _DEFAULT_PROFILE.capability


def needs_fp8_u8_emul(tensor) -> bool:
    """Return True when ``float8_e4m3fn`` must be passed as ``uint8`` + in-register decoded (sm < 8.9)."""
    import torch

    fp8_ty = getattr(torch, "float8_e4m3fn", None)
    if fp8_ty is None or tensor.dtype != fp8_ty:
        return False
    return device_capability(tensor.device) < (8, 9)


def normalize_grid(grid):
    """Normalize a 1D/2D/3D grid tuple into the 3-tuple required by CompiledKernel."""
    if len(grid) == 1:
        return (int(grid[0]), 1, 1)
    if len(grid) == 2:
        return (int(grid[0]), int(grid[1]), 1)
    if len(grid) == 3:
        return (int(grid[0]), int(grid[1]), int(grid[2]))
    raise ValueError(f"Grid must have 1 to 3 dimensions, got {len(grid)}")


def _param_index(key, arg_names):
    if isinstance(key, tuple) and len(key) == 1:
        key = key[0]
    if isinstance(key, int):
        return key
    if isinstance(key, str) and key in arg_names:
        return arg_names.index(key)
    return None


def _signature_and_constants(compiled):
    """Extract (signature_dict, constants_dict) across Triton 3.4.0 and 3.7-3.9+."""
    src = getattr(compiled, "src", None)
    if src is not None and hasattr(src, "signature"):
        sig = src.signature
        consts = getattr(src, "constants", None) or {}
        return sig, consts
    meta = getattr(compiled, "metadata", None)
    if meta is not None and hasattr(meta, "signature"):
        sig = meta.signature
        consts = getattr(meta, "constants", None) or {}
        return sig, consts
    return None, {}


def runtime_arg_indices(jit_fn, compiled, num_args):
    """Resolve post-specialization positional argument indices for CompiledKernel.

    Triton's CompiledKernel C launcher accepts only runtime arguments present in
    ``signature`` and absent from ``constants`` (which excludes both ``tl.constexpr``
    parameters and values specialized as constants such as ``equal_to_1`` strides).
    Works across Triton 3.4.0 (``compiled.src``) and 3.7-3.9+ (``compiled.src`` or
    ``compiled.metadata``).
    """
    arg_names = list(getattr(jit_fn, "arg_names", ()))
    sig, raw_constants = _signature_and_constants(compiled)
    if sig is not None:
        const_indices = {_param_index(k, arg_names) for k in raw_constants}
        indices = []
        for key, ty in sig.items():
            if ty in ("constexpr", "None") or ty is None:
                continue
            idx = _param_index(key, arg_names)
            if idx is not None and idx not in const_indices and 0 <= idx < num_args:
                indices.append(idx)
        return tuple(indices)
    constexprs = set(getattr(jit_fn, "constexprs", ()))
    if not constexprs and hasattr(jit_fn, "params"):
        constexprs = {i for i, p in enumerate(jit_fn.params) if getattr(p, "is_constexpr", False)}
    return tuple(i for i in range(num_args) if i not in constexprs)


def extract_cubin_metadata(compiled):
    """Extract version-agnostic CUBIN binary and launch metadata from a CompiledKernel.

    Compatible with Triton 3.4.0 through 3.9+ metadata layouts.
    """
    asm = getattr(compiled, "asm", None) or {}
    cubin = asm.get("cubin")
    ptx = asm.get("ptx", "")
    meta = getattr(compiled, "metadata", None)
    meta_dict = {}
    if meta is not None:
        if hasattr(meta, "_asdict"):
            meta_dict = dict(meta._asdict())
        elif isinstance(meta, dict):
            meta_dict = dict(meta)
        else:
            for field in (
                "name",
                "num_warps",
                "num_ctas",
                "shared",
                "cluster_dims",
                "global_scratch_size",
                "global_scratch_align",
                "profile_scratch_size",
                "profile_scratch_align",
                "launch_cooperative_grid",
            ):
                if hasattr(meta, field):
                    meta_dict[field] = getattr(meta, field)
    name = meta_dict.get("name") or getattr(compiled, "name", None)
    if not name and isinstance(ptx, str):
        m = re.search(r"\.visible\s+\.entry\s+([A-Za-z0-9_$.]+)\s*\(", ptx)
        if m:
            name = m.group(1)
    return {
        "cubin": cubin,
        "ptx": ptx if isinstance(ptx, str) else "",
        "name": name or "",
        "num_warps": int(meta_dict.get("num_warps", getattr(compiled, "num_warps", 4))),
        "shared": int(meta_dict.get("shared", getattr(compiled, "shared", 0))),
        "num_ctas": int(meta_dict.get("num_ctas", 1)),
        "global_scratch_size": int(meta_dict.get("global_scratch_size", 0)),
        "profile_scratch_size": int(meta_dict.get("profile_scratch_size", 0)),
        "launch_cooperative_grid": bool(meta_dict.get("launch_cooperative_grid", False)),
    }


def _select_runner_and_mode(compiled, grid_3, full_args, runtime_indices):
    """Select CompiledKernel launcher callable and whether it expects full or runtime args.

    Triton 3.4.0's ``compiled[grid](*args)`` expects the full positional tuple
    (skipping constexpr/constants inside the C wrapper). Some Triton 3.7-3.9+
    builds may bind only post-specialization runtime arguments. We probe once at
    bind time only if needed, defaulting to full args to preserve zero-overhead
    compatibility with Triton 3.4.0.
    """
    runner = compiled[grid_3]
    # Check if Triton exposes an explicit signature arity hint on the runner.
    ver = triton_version_tuple()
    use_runtime_only = False
    if ver >= (3, 7, 0) and hasattr(compiled, "run"):
        # Triton 3.7-3.9+ CompiledKernel.__getitem__(grid) still wraps full args in
        # standard releases; keep full_args default unless caller explicitly fails.
        use_runtime_only = False
    return runner, use_runtime_only


def bind_compiled_kernel(
    jit_fn, grid, full_args, *, num_warps, num_stages, label, out_index, maxnreg=None
):
    """Warm up a Triton JIT kernel once and return a direct CompiledKernel launcher.

    Compiles/warms up once, optionally records IR capture once at bind time, and
    returns a hot-path callable that takes a freshly allocated output tensor and
    dispatches directly through ``compiled[grid_3]`` without re-entering
    ``JITFunction.run``, ``_validate``, ``importlib``, or ``capture``.

    Compatible with both Triton 3.4.0 and Triton 3.7-3.9+ ``CompiledKernel`` ABIs.
    """
    grid_3 = normalize_grid(grid)
    warmup_kwargs = dict(grid=grid_3, num_warps=num_warps, num_stages=num_stages)
    if maxnreg is not None:
        warmup_kwargs["maxnreg"] = int(maxnreg)
    compiled = jit_fn.warmup(*full_args, **warmup_kwargs)
    capture(compiled, label)
    rt_indices = runtime_arg_indices(jit_fn, compiled, len(full_args))
    runner, use_runtime_only = _select_runner_and_mode(compiled, grid_3, full_args, rt_indices)

    if out_index is None:
        args_tuple = (
            tuple(full_args[i] for i in rt_indices) if use_runtime_only else tuple(full_args)
        )
        rt_tuple = tuple(full_args[i] for i in rt_indices)
        state = {"rt_only": use_runtime_only}

        def launch_fixed():
            if state["rt_only"]:
                runner(*rt_tuple)
                return
            try:
                runner(*args_tuple)
            except TypeError:
                state["rt_only"] = True
                runner(*rt_tuple)

        launch_fixed.compiled = compiled
        launch_fixed.grid = grid_3
        launch_fixed.runtime_indices = rt_indices
        launch_fixed.full_args = tuple(full_args)
        launch_fixed.jit_fn = jit_fn
        launch_fixed.out_index = None
        return launch_fixed

    if isinstance(out_index, tuple):
        if not out_index or any(
            type(idx) is not int or not (0 <= idx < len(full_args)) for idx in out_index
        ):
            raise ValueError(
                f"Output argument indices {out_index} out of range for {len(full_args)} arguments"
            )
        base_args = list(full_args)
        expected_n = len(out_index)
        state = {"rt_only": use_runtime_only}

        def launch_multi(*outs):
            if len(outs) != expected_n:
                raise ValueError(f"Expected {expected_n} output tensors, got {len(outs)}")
            call_args = base_args.copy()
            for idx, tensor in zip(out_index, outs, strict=True):
                call_args[idx] = tensor
            if state["rt_only"]:
                runner(*(call_args[i] for i in rt_indices))
                return outs
            try:
                runner(*call_args)
            except TypeError:
                state["rt_only"] = True
                runner(*(call_args[i] for i in rt_indices))
            return outs

        launch_multi.compiled = compiled
        launch_multi.grid = grid_3
        launch_multi.runtime_indices = rt_indices
        launch_multi.full_args = tuple(full_args)
        launch_multi.jit_fn = jit_fn
        launch_multi.out_index = out_index
        return launch_multi

    if not (0 <= out_index < len(full_args)):
        raise ValueError(
            f"Output argument index {out_index} out of range for {len(full_args)} arguments"
        )
    prefix = tuple(full_args[:out_index])
    suffix = tuple(full_args[out_index + 1 :])
    rt_out_pos = rt_indices.index(out_index) if out_index in rt_indices else -1
    rt_prefix = tuple(full_args[i] for i in rt_indices[:rt_out_pos]) if rt_out_pos >= 0 else ()
    rt_suffix = tuple(full_args[i] for i in rt_indices[rt_out_pos + 1 :]) if rt_out_pos >= 0 else ()
    state = {"rt_only": use_runtime_only}

    def launch(out):
        if state["rt_only"] and rt_out_pos >= 0:
            runner(*rt_prefix, out, *rt_suffix)
            return out
        try:
            runner(*prefix, out, *suffix)
        except TypeError:
            if rt_out_pos < 0:
                raise
            state["rt_only"] = True
            runner(*rt_prefix, out, *rt_suffix)
        return out

    launch.compiled = compiled
    launch.grid = grid_3
    launch.runtime_indices = rt_indices
    launch.full_args = tuple(full_args)
    launch.jit_fn = jit_fn
    launch.out_index = out_index
    return launch

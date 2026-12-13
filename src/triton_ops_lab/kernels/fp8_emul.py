"""Ampere sm_80 (and pre-Ada) zero-I2F software FP8 E4M3FN (``float8_e4m3fn``) codec.

Triton prohibits passing ``fp8e4nv`` (``torch.float8_e4m3fn``) pointers directly to kernels
compiled for ``sm_80`` (Ampere A100). Viewing the 1-byte tensor as ``torch.uint8`` and
decoding/encoding in registers with zero ``I2F`` conversions and zero lookup tables enables
full 2x-bandwidth W8A16 FP8 GEMV, W8A16 FP8 MoE, and FP8 KV-Cache GQA/MLA decode on A100
with zero numerical error across all 254 finite ``float8_e4m3fn`` values and zero overhead on
``sm_89+`` (compile-time ``tl.constexpr`` gated).
"""

import triton
import triton.language as tl


FP8_E4M3_PRESCALE: float = 256.0


@triton.jit
def fp8_e4m3fn_u8_to_fp16_prescaled(raw_u8):
    """Decode ``uint8``-viewed ``float8_e4m3fn`` to exact ``FP16 / 256.0`` in 2 bitops.

    Places sign at bit 15 and ``(e4, m3)`` at bits ``[13:7]`` of IEEE-754 FP16:
    - Normals (``e4 >= 1``): FP16 exponent ``e4 - 15`` vs E4M3FN ``e4 - 7`` -> exact ``val / 256``.
    - Subnormals (``e4 == 0, m != 0``): FP16 subnormal ``2^-14 * m/8 = m * 2^-17`` vs
      E4M3FN ``m * 2^-9`` -> exact ``val / 256`` with ZERO subnormal branches!
    - Signed zero (``a == 0``): exact ``±0.0``.
    Fold ``FP8_E4M3_PRESCALE = 256.0`` into per-tensor/softmax scale outside the inner loop.
    """
    u = raw_u8.to(tl.uint16)
    return (((u & 0x80) << 8) | ((u & 0x7F) << 7)).to(tl.float16, bitcast=True)


@triton.jit
def fp8_e4m3fn_u8_to_dtype_prescaled(raw_u8, target_dtype: tl.constexpr):
    """Decode ``uint8``-viewed ``float8_e4m3fn`` to exact ``target_dtype / 256.0`` (zero branches).

    For BF16, FP16 subnormals down to ``2^-17`` convert losslessly into normal BF16 numbers
    while keeping ``Q`` in native BF16 (no FP16 overflow risk) and hiding conversion behind HBM.
    """
    h = fp8_e4m3fn_u8_to_fp16_prescaled(raw_u8)
    if target_dtype == tl.float16:
        return h
    return h.to(target_dtype)


@triton.jit
def fp8_e4m3fn_u8_to_fp16(raw_u8):
    """Decode ``uint8``-viewed ``float8_e4m3fn`` to bit-exact ``tl.float16`` with zero ``I2F``.

    Uses branchless prescaled bit-placement + single ``HMUL2 (* 256.0)`` covering all 254 finite
    codes (normals, subnormals, ``±0.0``) identically, plus canonical NaN masking for ``0x7F/0xFF``.
    """
    u = raw_u8.to(tl.uint16)
    sign = (u & 0x80) << 8
    a = u & 0x7F
    val = (sign | (a << 7)).to(tl.float16, bitcast=True) * tl.cast(256.0, tl.float16)
    return tl.where(a == 0x7F, (sign | 0x7E00).to(tl.float16, bitcast=True), val)


@triton.jit
def fp8_e4m3fn_u8_to_bf16(raw_u8):
    """Decode ``uint8``-viewed ``float8_e4m3fn`` directly to bit-exact ``tl.bfloat16`` (zero I2F/F2F).

    Uses a single FP32 FFMA (``norm * 2.0 - 2^-6``) for all 7 subnormals + zero and bit-shifts
    to BF16 with zero ``I2F``/``F2F`` across all 256 codes (normals, subnormals, ``±0.0``, NaN).
    """
    u = raw_u8.to(tl.uint32)
    sign16 = ((u & 0x80) << 8).to(tl.uint16)
    a = u & 0x7F
    norm_f = ((a << 20) + 0x3C000000).to(tl.float32, bitcast=True)
    sub_f = norm_f * tl.cast(2.0, tl.float32) - tl.cast(0.015625, tl.float32)
    val_f = tl.where(a >= 8, norm_f, sub_f)
    mag16 = (val_f.to(tl.uint32, bitcast=True) >> 16).to(tl.uint16)
    mag16 = tl.where(a == 0x7F, tl.cast(0x7FC0, tl.uint16), mag16)
    return (sign16 | mag16).to(tl.bfloat16, bitcast=True)


@triton.jit
def fp8_e4m3fn_u8_to_dtype(raw_u8, target_dtype: tl.constexpr):
    """Decode ``uint8``-viewed ``float8_e4m3fn`` directly to ``target_dtype`` (BF16 or FP16)."""
    if target_dtype == tl.bfloat16:
        return fp8_e4m3fn_u8_to_bf16(raw_u8)
    return fp8_e4m3fn_u8_to_fp16(raw_u8).to(target_dtype)


@triton.jit
def fp32_to_fp8_e4m3fn_u8(val_f32):
    """Encode clamped FP32 (``[-448.0, 448.0]``) to bit-exact RNE ``float8_e4m3fn`` ``uint8``."""
    bits = val_f32.to(tl.uint32, bitcast=True)
    sign8 = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    abs_x = abs_bits.to(tl.float32, bitcast=True)
    # Subnormal range (abs < 2^-6): scale by 2^9 = 512 and round-to-nearest-even (rint).
    sub = tl.extra.cuda.libdevice.rint(abs_x * tl.cast(512.0, tl.float32)).to(tl.uint32)
    # Normal range (abs >= 2^-6): RNE rounding at bit 20 then rebias (127 - 7 = 120 -> 960).
    lsb = (abs_bits >> 20) & 1
    rounded = abs_bits + 0x7FFFF + lsb
    norm = tl.minimum((rounded >> 20) - 960, tl.cast(0x7E, tl.uint32))
    finite_u32 = sign8 | tl.where(abs_bits >= 0x3C800000, norm, sub)
    out_u32 = tl.where(abs_bits > 0x7F800000, sign8 | tl.cast(0x7F, tl.uint32), finite_u32)
    return out_u32.to(tl.uint8)

import torch
import triton
import triton.language as tl

@triton.jit
def fast_unpack_int4_kernel(
    packed_ptr, scale_ptr, zero_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Wektorowe rozpakowanie 4-bit -> FP16/BF16 (2 wartości na 1 bajt uint8)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (n_elements // 2)

    byte_val = tl.load(packed_ptr + offs, mask=mask, other=0).to(tl.uint8)
    scale = tl.load(scale_ptr + offs, mask=mask, other=1.0)
    zero = tl.load(zero_ptr + offs, mask=mask, other=0.0)

    lo_nibble = (byte_val & 0x0F).to(tl.float16)
    hi_nibble = ((byte_val >> 4) & 0x0F).to(tl.float16)

    out_lo = (lo_nibble - zero) * scale
    out_hi = (hi_nibble - zero) * scale

    tl.store(out_ptr + offs * 2, out_lo, mask=mask)
    tl.store(out_ptr + offs * 2 + 1, out_hi, mask=mask)

def dequantize_int4_vectorized(packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    n_elements = packed.numel() * 2
    out = torch.empty(n_elements, dtype=torch.float16, device=packed.device)
    grid = lambda meta: (triton.cdiv(packed.numel(), meta["BLOCK_SIZE"]),)
    fast_unpack_int4_kernel[grid](packed.view(-1), scale.view(-1), zero.view(-1), out, n_elements, BLOCK_SIZE=1024)
    return out.view(*packed.shape[:-1], packed.shape[-1] * 2)

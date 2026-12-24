import sys

import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def _check_triton_kernel(torch):
    n = 1000
    block = 256
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    _add_kernel[(triton.cdiv(n, block),)](x, y, out, n, BLOCK_SIZE=block)
    torch.cuda.synchronize()
    max_err = (out - (x + y)).abs().max().item()
    if max_err > 1e-5:
        print(f"STOP: Triton add kernel mismatch max_err={max_err}")
        sys.exit(1)
    print(f"ok  Triton kernel (fp32 add): max_err={max_err:.3e}")


def _check_torch_compile(torch):
    def fn(a, b):
        return torch.nn.functional.gelu(a + b)

    compiled = torch.compile(fn)
    a = torch.randn(1024, device="cuda", dtype=torch.float32)
    b = torch.randn(1024, device="cuda", dtype=torch.float32)
    got = compiled(a, b)
    ref = fn(a, b)
    torch.cuda.synchronize()
    max_err = (got - ref).abs().max().item()
    if max_err > 1e-4:
        print(f"STOP: torch.compile mismatch max_err={max_err}")
        sys.exit(1)
    print(f"ok  torch.compile CUDA (Inductor + Triton launcher): max_err={max_err:.3e}")


def main():
    print(f"triton {triton.__version__} from {triton.__file__}")
    try:
        import torch
    except Exception:
        torch = None

    if torch is None:
        print("smoke OK: Triton import works (torch not installed; kernel smoke skipped)")
        return

    if not torch.cuda.is_available():
        print("STOP: torch.cuda.is_available() is False; is the LAPQC71 driver loaded?")
        sys.exit(1)

    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
    _check_triton_kernel(torch)
    _check_torch_compile(torch)
    print("smoke OK: Triton kernel + torch.compile CUDA both live on sm_75")


if __name__ == "__main__":
    main()
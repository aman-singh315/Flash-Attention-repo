import torch, torch.nn.functional as F

print(torch.__version__, torch.cuda.get_device_name(0))
N, D = 8192, 64
torch.manual_seed(1234)
q = torch.rand(1, 1, N, D, device="cuda", dtype=torch.float16)
k = torch.rand(1, 1, N, D, device="cuda", dtype=torch.float16)
v = torch.rand(1, 1, N, D, device="cuda", dtype=torch.float16)

# fp32 reference on the same fp16 inputs
ref = torch.softmax(q.float() @ k.float().transpose(-1, -2) / D**0.5, dim=-1) @ v.float()

try:
    from torch.nn.attention import sdpa_kernel, SDPBackend
    _b = {"efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH,
          "flash": SDPBackend.FLASH_ATTENTION}
    def ctx(name): return sdpa_kernel(_b[name])
except ImportError:  # older torch
    def ctx(name):
        return torch.backends.cuda.sdp_kernel(enable_flash=name == "flash",
                                              enable_math=name == "math",
                                              enable_mem_efficient=name == "efficient")

def bench(fn, warmup=20, iters=50):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]

def run(name):
    f = lambda: F.scaled_dot_product_attention(q, k, v)
    try:
        if name == "default":
            out = f(); ms = bench(f)
        else:
            with ctx(name):
                out = f(); ms = bench(f)
        err = (out.float() - ref).abs().max().item()
        print(f"{name:10s} {ms:8.3f} ms  {4*N*N*D/(ms*1e-3)/1e9:8.0f} GFLOPS  max_err={err:.2e}")
    except Exception as ex:
        print(f"{name:10s} unavailable: {type(ex).__name__}")

for name in ["default", "efficient", "math", "flash"]:
    run(name)
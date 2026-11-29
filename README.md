# FlashAttention in CUDA, from scratch

A FlashAttention forward kernel written in plain CUDA C++. No cuBLAS, no Triton, no PyTorch in the kernel. It went through 16 versions, each profiled with Nsight Compute, and ends on a Turing tensor-core kernel that computes exact softmax attention without ever materializing the N×N score matrix.

**v16 runs at ~17–18 TFLOPS on a T4 (fp16 in, fp32 accumulate), about 2.5x faster than PyTorch SDPA fp16 and about 30x faster than my own fp32 kernel (v15).**

<!-- TODO: replace the v16 range below with median / min / max once the timing harness is re-run with sampling. -->

## Results

Setup: NVIDIA T4 (Colab), sequence length N = 8192, head dim D = 64, single head, non-causal. FLOPs counted as 4·N²·D = 17.18 GFLOP per forward pass.

| Implementation | Precision | Time | Throughput | vs v16 |
|---|---|---|---|---|
| **v16: tensor cores (this repo)** | fp16 in, fp32 acc | **0.94 – 1.02 ms** | **16.8 – 18.3 TFLOPS** | 1.0x |
| PyTorch 2.14.1 SDPA (default / mem-efficient) | fp16 | 2.49 ms | 6.9 TFLOPS | ~2.4 – 2.7x slower |
| cuBLAS, unfused attention (QKᵀ, softmax, PV) | fp32 | 7.40 ms | 2.32 TFLOPS | ~7 – 8x slower |
| v15: CUDA cores (this repo) | fp32 | 29.25 ms | 0.59 TFLOPS | ~29 – 31x slower |
| PyTorch SDPA, math backend | fp16 | 12.8 ms | 1.3 TFLOPS | ~13x slower |

Reference points measured on the same card: achievable fp32 FMA peak is 5.45 TFLOPS, and cuBLAS SGEMM at 4096³ reaches 4.29 TFLOPS.

Notes on reading this table:
- The v16 range covers separate warm runs on a shared Colab GPU. Timings move between runs.
- The PyTorch flash backend is not available here (it needs sm80 or newer), so SDPA falls back to the memory-efficient backend.
- cuBLAS and v15 are fp32 while v16 and SDPA are fp16, so the fp32 rows show the effect of switching to tensor cores as much as the effect of fusion.

### Correctness

| Version | Max abs error | Check |
|---|---|---|
| v16 | 5.8e-5 | 6 rows against an fp64 CPU reference, fp32 inputs, 0 non-finite outputs |
| PyTorch SDPA fp16 | 3e-4 | against an fp32 reference |

The output buffer is filled with NaN before the launch, so any row the grid fails to write shows up. The checked rows include 4103 and 4104, the boundary where v15 stopped writing before its launch config was fixed.

## What is in the v16 kernel

| Technique | Details |
|---|---|
| `mma.sync.m16n8k8` | fp16 inputs, fp32 accumulate, Turing tensor cores via inline PTX |
| 16 query rows per warp | 4 warps per block, 64 query rows per block, grid of N / 64 blocks |
| Q in registers | The 16×64 Q tile is held as 8 k-chunks of A-fragments for the whole kernel |
| P never leaves registers | The accumulator layout of S = QKᵀ is exactly the A-fragment layout needed for P·V, so softmax output feeds the second MMA with no shared-memory round trip |
| Online softmax in the log2 domain | Running max and sum per row, scale 1/√D · log2(e) applied to the fp32 scores (not to Q, so no extra fp16 rounding), `exp2f` for the exponentials |
| Quad-level reductions | A row is spread over the 4 lanes of a quad, so max and sum need only two `__shfl_xor_sync` steps |
| Padded shared memory | K and V tiles of 32 keys use a row stride of D + 8 halves to avoid bank conflicts; 9 KB of shared memory per block |
| 16-byte cooperative loads | `uint4` global-to-shared copies for K and V tiles |
| fp32 output | Accumulation and normalization stay in fp32, the result is written as fp32 |

## The fp32 kernel (v15)

The fp32 version is kept in the repo for comparison.

| Technique | Details |
|---|---|
| Warp-per-row | Each warp handles one query row, each lane owns 2 of the 64 dimensions |
| Shared memory tiling | K and V staged in 32×64 tiles |
| `float4` loads | 128-bit coalesced loads for the cooperative K/V tile fill |
| Register-cached Q | Loaded once, reused across all tiles |
| 4x unrolled inner loop | Four K/V rows per iteration for instruction-level parallelism |
| Packed `uint64` shuffle | Two floats packed into one `uint64_t` so the dot-product reduction needs half as many `__shfl_down_sync` calls |
| Online softmax with `exp2f` | Running (m, l) per row, accumulator rescaled when the max changes |
| `__launch_bounds__` | Tighter register allocation, tail loop for rows that do not fill a group of 4 |

Nsight Compute profiling of the fp32 kernel showed the MIO queue as the main bottleneck, with about 56% of warp stall cycles. The T4 has a single MIO pipeline per SM, so raising occupancy and relieving MIO pressure pulled in opposite directions. Moving the matrix math onto tensor cores in v16 was the way out.

### v15 correction

An earlier version of this README listed v15 at 15.40 ms / 1,115.69 GFLOPS. That launch only covered rows 0–4103; the other 4,088 rows were never computed. With the grid fixed, v15 takes 29.25 ms (587 GFLOPS) and is correct on all rows. All numbers in this README come from the corrected harness.

## The algorithm

Naive attention writes the full N×N score matrix to HBM. At N = 8192 that is 256 MB of fp32 intermediate data, written and read back on every forward pass.

FlashAttention tiles K and V so they stay in on-chip memory, and computes softmax incrementally with a running max and sum. For each tile, the output accumulator is rescaled by exp(m_old − m_new) before the new terms are added. The result matches standard attention up to floating-point rounding, with O(N) memory instead of O(N²).

## Version history

Each version changed one thing and was profiled before moving on.

| Version | Change |
|---|---|
| v3 | Shared-memory tiling, so K/V stop being reloaded from HBM for every query row |
| v8 | Online softmax fixed (earlier versions applied the rescale after the tile instead of per row) |
| v10 | 4x unrolling, the biggest single jump in the fp32 line |
| v12 | Packed `uint64` shuffle |
| v14 | `exp2f` with log2(e) folded into the scale |
| v15 | `__launch_bounds__`, tail loop cleanup |
| v16 | fp16 tensor cores with `mma.sync`, P kept in registers, grid corrected to cover all rows |

Several versions in between were dead ends: wider tiles, different thread layouts, async copies. Some were slower than what they replaced.

## Build and run

```bash
# fp16 tensor-core kernel (needs sm_75 or newer, e.g. T4 / RTX 20xx and later)
nvcc -O3 --use_fast_math -arch=sm_75 flash_16.cu -o flash_attn_v16
./flash_attn_v16

# fp32 kernel
nvcc -O3 --use_fast_math -arch=sm_75 flash_15.cu -o flash_attn_v15
./flash_attn_v15
```

Use your GPU's compute capability for `-arch` (for example `sm_86` on an RTX 30xx). The program checks correctness first and refuses to time a kernel that fails the check. N must be a multiple of 64.

## Limitations

- Forward pass only, single head, no causal mask, no batching.
- D is fixed at 64.
- N must be a multiple of 64.
- Benchmarks are from a shared Colab T4, so absolute numbers vary between sessions.

## What's next

- `cp.async` double-buffered tile loading
- BF16 on Ampere and newer
- FlashAttention-2 style work partitioning across warps
- Persistent thread blocks for long sequences
- Causal masking, multi-head and batched inputs

## References

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024
- NVIDIA, *CUDA C++ Programming Guide* and *PTX ISA* (`mma.sync`)

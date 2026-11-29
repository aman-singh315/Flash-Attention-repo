%%writefile flash_16.cu
#include<iostream>
#include<cstdio>
#include<cstdlib>
#include<cstdint>
#include<cmath>
#include<vector>
#include<cuda_runtime.h>
#include<cuda_fp16.h>
using namespace std;

#define D 64
#define TILE_SIZE 32            // keys per shared-memory tile (multiple of 8)
#define WARPS 4                 // warps per block, 16 query rows per warp
#define BLOCK_M (WARPS * 16)    // query rows per block
#define LDS (D + 8)             // padded smem row stride (halves) -> no bank conflicts
#define NKB (TILE_SIZE / 8)     // 8-key blocks per tile


// D = A*B + D on tensor cores: m16n8k8, fp16 inputs, fp32 accumulate (sm_75)
__device__ __forceinline__ void mma_m16n8k8(float& c0, float& c1, float& c2, float& c3,
                                            uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t pack_floats(float lo, float hi)
{
    union { __half2 h; uint32_t u; } x;
    x.h = __floats2half2_rn(lo, hi);
    return x.u;
}

__device__ __forceinline__ uint32_t pack_halves(half lo, half hi)
{
    union { __half2 h; uint32_t u; } x;
    x.h = __halves2half2(lo, hi);
    return x.u;
}


// One warp = 16 query rows. Lane layout: g = lane/4 (row), t = lane%4 (column pair)
//   A frag (16x8):  reg0 = A[g][2t..2t+1]     reg1 = A[g+8][2t..2t+1]
//   B frag (8x8):   reg0 = B[2t..2t+1][g]
//   C frag (16x8):  c0,c1 = C[g][2t..2t+1]    c2,c3 = C[g+8][2t..2t+1]
// The C layout of S is exactly the A layout needed for P*V, so P stays in registers.
__global__ void __launch_bounds__(WARPS * 32)
flashAttention_v16(const half* __restrict__ Q,
                   const half* __restrict__ K,
                   const half* __restrict__ V,
                   float* __restrict__ O,
                   int N)
{
    // 32 x 72 x 2 bytes = 4.5KB each, 9KB total
    __shared__ __align__(16) half K_tile[TILE_SIZE * LDS];
    __shared__ __align__(16) half V_tile[TILE_SIZE * LDS];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const unsigned FULL = 0xffffffffu;

    const int row0 = blockIdx.x * BLOCK_M + warp * 16;

    // 1/sqrt(64) * log2(e), applied to the fp32 scores (not to Q, so no fp16 rounding)
    const float SL2 = 0.125f * 1.4426950408889634f;

    // Q fragments for 16 rows x 64 dims: 8 k-chunks, kept in registers for the whole kernel
    uint32_t qa[8][2];
    #pragma unroll
    for (int kc = 0; kc < 8; kc++)
    {
        qa[kc][0] = *reinterpret_cast<const uint32_t*>(&Q[(size_t)(row0 + g    ) * D + kc * 8 + 2 * t]);
        qa[kc][1] = *reinterpret_cast<const uint32_t*>(&Q[(size_t)(row0 + g + 8) * D + kc * 8 + 2 * t]);
    }

    float o[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
    {
        o[nb][0] = 0.f; o[nb][1] = 0.f; o[nb][2] = 0.f; o[nb][3] = 0.f;
    }

    // running max (scaled log2 domain) and partial sum for rows g and g+8
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f,       l1 = 0.f;

    for (int tile_start = 0; tile_start < N; tile_start += TILE_SIZE)
    {
        // cooperative 16-byte loads of the K and V tiles
        for (int idx = tid; idx < TILE_SIZE * 8; idx += WARPS * 32)
        {
            const int r = idx >> 3;
            const int c = (idx & 7) << 3;

            *reinterpret_cast<uint4*>(&K_tile[r * LDS + c]) =
                *reinterpret_cast<const uint4*>(&K[(size_t)(tile_start + r) * D + c]);

            *reinterpret_cast<uint4*>(&V_tile[r * LDS + c]) =
                *reinterpret_cast<const uint4*>(&V[(size_t)(tile_start + r) * D + c]);
        }

        __syncthreads();

        // S = Q K^T  (16 rows x TILE_SIZE keys, raw scores)
        float s[NKB][4];
        #pragma unroll
        for (int jb = 0; jb < NKB; jb++)
        {
            s[jb][0] = 0.f; s[jb][1] = 0.f; s[jb][2] = 0.f; s[jb][3] = 0.f;
        }

        #pragma unroll
        for (int kc = 0; kc < 8; kc++)
        {
            #pragma unroll
            for (int jb = 0; jb < NKB; jb++)
            {
                const uint32_t b =
                    *reinterpret_cast<const uint32_t*>(&K_tile[(jb * 8 + g) * LDS + kc * 8 + 2 * t]);

                mma_m16n8k8(s[jb][0], s[jb][1], s[jb][2], s[jb][3],
                            qa[kc][0], qa[kc][1], b);
            }
        }

        // online softmax in registers; a row is spread over the 4 lanes of one quad
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int jb = 0; jb < NKB; jb++)
        {
            mx0 = fmaxf(mx0, fmaxf(s[jb][0], s[jb][1]));
            mx1 = fmaxf(mx1, fmaxf(s[jb][2], s[jb][3]));
        }

        mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));

        const float mn0 = fmaxf(m0, mx0 * SL2);
        const float mn1 = fmaxf(m1, mx1 * SL2);

        const float a0 = exp2f(m0 - mn0);   // 0 on the first tile (m = -inf)
        const float a1 = exp2f(m1 - mn1);

        m0 = mn0;
        m1 = mn1;

        l0 *= a0;
        l1 *= a1;

        #pragma unroll
        for (int nb = 0; nb < 8; nb++)
        {
            o[nb][0] *= a0; o[nb][1] *= a0;
            o[nb][2] *= a1; o[nb][3] *= a1;
        }

        #pragma unroll
        for (int jb = 0; jb < NKB; jb++)
        {
            s[jb][0] = exp2f(fmaf(s[jb][0], SL2, -m0));
            s[jb][1] = exp2f(fmaf(s[jb][1], SL2, -m0));
            s[jb][2] = exp2f(fmaf(s[jb][2], SL2, -m1));
            s[jb][3] = exp2f(fmaf(s[jb][3], SL2, -m1));

            l0 += s[jb][0] + s[jb][1];
            l1 += s[jb][2] + s[jb][3];
        }

        // O += P V, P taken straight from the S fragment
        #pragma unroll
        for (int jb = 0; jb < NKB; jb++)
        {
            const uint32_t pa0 = pack_floats(s[jb][0], s[jb][1]);
            const uint32_t pa1 = pack_floats(s[jb][2], s[jb][3]);

            const half* vp = &V_tile[(jb * 8 + 2 * t) * LDS + g];

            #pragma unroll
            for (int nb = 0; nb < 8; nb++)
            {
                const uint32_t b = pack_halves(vp[nb * 8], vp[nb * 8 + LDS]);

                mma_m16n8k8(o[nb][0], o[nb][1], o[nb][2], o[nb][3],
                            pa0, pa1, b);
            }
        }

        __syncthreads();
    }

    // finish row sums across the quad, normalize, write fp32 output
    l0 += __shfl_xor_sync(FULL, l0, 1);
    l0 += __shfl_xor_sync(FULL, l0, 2);
    l1 += __shfl_xor_sync(FULL, l1, 1);
    l1 += __shfl_xor_sync(FULL, l1, 2);

    const float inv_l0 = 1.f / l0;
    const float inv_l1 = 1.f / l1;

    #pragma unroll
    for (int nb = 0; nb < 8; nb++)
    {
        const int col = nb * 8 + 2 * t;

        *reinterpret_cast<float2*>(&O[(size_t)(row0 + g    ) * D + col]) =
            make_float2(o[nb][0] * inv_l0, o[nb][1] * inv_l0);

        *reinterpret_cast<float2*>(&O[(size_t)(row0 + g + 8) * D + col]) =
            make_float2(o[nb][2] * inv_l1, o[nb][3] * inv_l1);
    }
}



#define CUDA_CHECK(call)                                      \
{                                                             \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        cout << "CUDA error: " << cudaGetErrorString(err)     \
             << " at " << __FILE__ << ":" << __LINE__ << endl;\
        exit(1);                                              \
    }                                                         \
}


int main(){
    int N = 8192;
    int d = D;

    if (N % BLOCK_M != 0 || N % TILE_SIZE != 0) {
        cout << "N must be a multiple of " << BLOCK_M << " and " << TILE_SIZE << endl;
        return 1;
    }

    size_t count  = (size_t)N * d;
    size_t size32 = count * sizeof(float);
    size_t size16 = count * sizeof(half);

    float *h_Q, *h_K, *h_V, *h_O;
    half  *h_Q16, *h_K16, *h_V16;
    half  *d_Q, *d_K, *d_V;
    float *d_O;

    h_Q = (float*)malloc(size32);
    h_K = (float*)malloc(size32);
    h_V = (float*)malloc(size32);
    h_O = (float*)malloc(size32);

    h_Q16 = (half*)malloc(size16);
    h_K16 = (half*)malloc(size16);
    h_V16 = (half*)malloc(size16);

    srand(1234);
    for(size_t i = 0; i < count; i++){
        h_Q[i] = static_cast<float>(rand()) / RAND_MAX;
        h_K[i] = static_cast<float>(rand()) / RAND_MAX;
        h_V[i] = static_cast<float>(rand()) / RAND_MAX;

        h_Q16[i] = __float2half(h_Q[i]);
        h_K16[i] = __float2half(h_K[i]);
        h_V16[i] = __float2half(h_V[i]);
    }

    CUDA_CHECK(cudaMalloc((void**)&d_Q, size16));
    CUDA_CHECK(cudaMalloc((void**)&d_K, size16));
    CUDA_CHECK(cudaMalloc((void**)&d_V, size16));
    CUDA_CHECK(cudaMalloc((void**)&d_O, size32));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q16, size16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K16, size16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V16, size16, cudaMemcpyHostToDevice));

    // ── kernel config ──────────────────────────────────────────
    // one warp = 16 query rows, so the grid covers every row exactly once
    int threads = WARPS * 32;
    int blocks  = N / BLOCK_M;

    // ── correctness (do this before trusting any timing) ───────
    CUDA_CHECK(cudaMemset(d_O, 0xFF, size32));   // NaN fill: unwritten rows show up
    flashAttention_v16<<<blocks, threads>>>(d_Q, d_K, d_V, d_O, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O, d_O, size32, cudaMemcpyDeviceToHost));

    size_t nonfinite = 0;
    for(size_t i = 0; i < count; i++)
        if(!isfinite(h_O[i])) nonfinite++;

    // fp64 CPU reference on a few rows (fp32 inputs, so this also measures fp16 rounding error)
    int check_rows[6] = {0, 1, 1234, 4103, 4104, 8191};
    double max_err = 0.0;
    vector<double> sc(N);

    for(int k = 0; k < 6; k++){
        int r = check_rows[k];
        double mx = -1e300;
        for(int j = 0; j < N; j++){
            double dot = 0.0;
            for(int c = 0; c < d; c++)
                dot += (double)h_Q[(size_t)r * d + c] * (double)h_K[(size_t)j * d + c];
            sc[j] = dot / sqrt((double)d);
            if(sc[j] > mx) mx = sc[j];
        }
        double sum = 0.0;
        for(int j = 0; j < N; j++){ sc[j] = exp(sc[j] - mx); sum += sc[j]; }
        for(int c = 0; c < d; c++){
            double acc = 0.0;
            for(int j = 0; j < N; j++)
                acc += sc[j] * (double)h_V[(size_t)j * d + c];
            acc /= sum;
            double e = fabs(acc - (double)h_O[(size_t)r * d + c]);
            if(!(e <= max_err)) max_err = e;     // also propagates NaN
        }
    }

    cout << "Non-finite outputs: " << nonfinite << " / " << count << "\n";
    cout << "Max abs error on checked rows: " << max_err << " (tol 2e-3)\n";

    if(nonfinite != 0 || !(max_err <= 2e-3)){
        cout << "CORRECTNESS FAILED - not timing\n";
        return 1;
    }

    // warmup
    for(int i = 0; i < 100; i++)
        flashAttention_v16<<<blocks, threads>>>(d_Q, d_K, d_V, d_O, N);
    cudaDeviceSynchronize();

    // timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    const int TIMED_RUNS = 100;
    for(int i = 0; i < TIMED_RUNS; i++)
        flashAttention_v16<<<blocks, threads>>>(d_Q, d_K, d_V, d_O, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= TIMED_RUNS;

    double flops  = 4.0 * N * N * d;     // all N rows are computed now
    double gflops = (flops / (ms / 1000.0)) / 1e9;

    cout << "Time: "   << ms     << " ms\n";
    cout << "GFLOPS: " << gflops << "\n";

    printf("METRIC,time_ms,%.4f\n", ms);
    printf("METRIC,gflops,%.2f\n",  gflops);

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q);   free(h_K);   free(h_V);   free(h_O);
    free(h_Q16); free(h_K16); free(h_V16);

    return 0;
}
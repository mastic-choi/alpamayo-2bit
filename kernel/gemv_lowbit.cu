// y += W x, W 는 [out, in] 의 low-bit weight 를 풀어서 저장하지 않고 읽으면서 곱한다 (batch 1 = decode).
// codes[(g*W + w)*out + r] : row r, group g 의 w 번째 64-bit word. 이웃 row 가 이웃 주소라 읽기가 모인다.
// scale, zero [g*out + r] (fp16). x, sx(group 별 x 의 합, 모든 row 가 같이 쓴다), y 는 fp32.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

template <int BITS>
__global__ void gemv_kernel(const uint64_t* codes, const __half* scale, const __half* zero,
                            const float* x, const float* sx, float* y, int out, int ng, int words, int slices) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= out * slices) return;
    const int r = tid % out, s = tid / out;
    constexpr int PER = 64 / BITS;
    constexpr unsigned MASK = (1u << BITS) - 1;
    float total = 0.f;
    for (int g = s; g < ng; g += slices) {
        float acc = 0.f;
        for (int w = 0; w < words; ++w) {
            const uint64_t word = codes[(size_t)(g * words + w) * out + r];
            const float* xs = x + (g * words + w) * PER;
#pragma unroll
            for (int i = 0; i < PER; ++i) acc += (float)((unsigned)(word >> (BITS * i)) & MASK) * xs[i];
        }
        total += __half2float(scale[(size_t)g * out + r]) * acc + __half2float(zero[(size_t)g * out + r]) * sx[g];
    }
    atomicAdd(y + r, total);
}

extern "C" void gemv_lowbit(int bits, const uint64_t* codes, const void* scale, const void* zero, const float* x,
                            const float* sx, float* y, int out, int ng, int words, int slices) {
    const int blocks = (out * slices + 255) / 256;
    const __half* s = static_cast<const __half*>(scale);
    const __half* z = static_cast<const __half*>(zero);
    if (bits == 2) gemv_kernel<2><<<blocks, 256>>>(codes, s, z, x, sx, y, out, ng, words, slices);
    else gemv_kernel<4><<<blocks, 256>>>(codes, s, z, x, sx, y, out, ng, words, slices);
}

// prefill (여러 토큰) 은 곱셈이 병목이라 W 를 BF16 으로 빠르게 풀기만 하고 곱셈은 cuBLAS 에 맡긴다.
// dst [out, in]. thread 하나가 code word 하나를 푼다.
template <int BITS>
__global__ void unpack_kernel(const uint64_t* codes, const __half* scale, const __half* zero,
                              __nv_bfloat16* dst, int out, int ng, int words) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)ng * words * out) return;
    constexpr int PER = 64 / BITS;
    constexpr unsigned MASK = (1u << BITS) - 1;
    const int r = tid % out, gw = tid / out, g = gw / words;
    const float s = __half2float(scale[(size_t)g * out + r]), z = __half2float(zero[(size_t)g * out + r]);
    const uint64_t word = codes[tid];
    __nv_bfloat16* row = dst + (size_t)r * ng * words * PER + (size_t)gw * PER;
    uint4* vec = reinterpret_cast<uint4*>(row);  // bf16 8개씩 한 번에 쓴다 (PER 는 16 또는 32)
#pragma unroll
    for (int v = 0; v < PER / 8; ++v) {
        union { __nv_bfloat16 h[8]; uint4 u; } buf;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            buf.h[i] = __float2bfloat16((float)((unsigned)(word >> (BITS * (v * 8 + i))) & MASK) * s + z);
        vec[v] = buf.u;
    }
}

extern "C" void unpack_lowbit(int bits, const uint64_t* codes, const void* scale, const void* zero, void* dst,
                              int out, int ng, int words) {
    const int blocks = ((size_t)ng * words * out + 255) / 256;
    const __half* s = static_cast<const __half*>(scale);
    const __half* z = static_cast<const __half*>(zero);
    __nv_bfloat16* d = static_cast<__nv_bfloat16*>(dst);
    if (bits == 2) unpack_kernel<2><<<blocks, 256>>>(codes, s, z, d, out, ng, words);
    else unpack_kernel<4><<<blocks, 256>>>(codes, s, z, d, out, ng, words);
}

// ---- 정수 계산: low-bit code x INT8 입력. 토큰마다 scale 하나 (가장 큰 |x| = 127) ----

// x (BF16) [T, in] -> q (INT8), sc [T] (scale), sx (group 별 q 의 합, 토큰 1개일 때만). block 하나가 토큰 하나.
__global__ void quant_x_kernel(const __nv_bfloat16* x, int8_t* q, int* sx, float* sc, int in, int ng) {
    __shared__ float m[256];
    const int t = threadIdx.x;
    x += (size_t)blockIdx.x * in;
    q += (size_t)blockIdx.x * in;
    float v = 0.f;
    for (int i = t; i < in; i += 256) v = fmaxf(v, fabsf(__bfloat162float(x[i])));
    m[t] = v;
    __syncthreads();
    for (int h = 128; h; h >>= 1) {
        if (t < h) m[t] = fmaxf(m[t], m[t + h]);
        __syncthreads();
    }
    const float s = fmaxf(m[0], 1e-8f) / 127.f;
    if (t == 0) sc[blockIdx.x] = s;
    for (int i = t; i < in; i += 256) q[i] = (int8_t)rintf(__bfloat162float(x[i]) / s);
    if (!sx) return;
    const int group = in / ng;
    for (int g = t; g < ng; g += 256) {
        int a = 0;
        for (int i = g * group; i < (g + 1) * group; ++i) a += (int)rintf(__bfloat162float(x[i]) / s);
        sx[g] = a;
    }
}

__device__ __forceinline__ int dp4a(unsigned a, int b, int c) {  // 네 쌍의 (u8 x s8) 합 + c
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

template <int BITS>
__global__ void gemv_int8_kernel(const uint64_t* codes, const __half* scale, const __half* zero, const int* q,
                                 const int* sx, const float* sc, float* y, int out, int ng, int words, int slices) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= out * slices) return;
    const int r = tid % out, s = tid / out;
    constexpr int QUADS = 16 / BITS;  // word 하나 = code 4개짜리 묶음 QUADS 개
    float total = 0.f;
    for (int g = s; g < ng; g += slices) {
        int acc = 0;
        for (int w = 0; w < words; ++w) {
            const uint64_t word = codes[(size_t)(g * words + w) * out + r];
            const int* qs = q + (g * words + w) * QUADS;
#pragma unroll
            for (int i = 0; i < QUADS; ++i) {
                unsigned c = (unsigned)(word >> (4 * BITS * i)) & ((1u << (4 * BITS)) - 1);
                if (BITS == 2) {  // code 하나씩 byte 로 벌린다
                    c = (c | (c << 12)) & 0x000F000Fu;
                    c = (c | (c << 6)) & 0x03030303u;
                } else {
                    c = (c | (c << 8)) & 0x00FF00FFu;
                    c = (c | (c << 4)) & 0x0F0F0F0Fu;
                }
                acc = dp4a(c, qs[i], acc);
            }
        }
        total += __half2float(scale[(size_t)g * out + r]) * acc + __half2float(zero[(size_t)g * out + r]) * sx[g];
    }
    atomicAdd(y + r, total * *sc);
}

// LoRA 앞쪽: h [rank] = A x. block 하나가 rank 하나. x 는 INT8 로 바꾸기 전의 BF16
__global__ void lora_a_kernel(const __nv_bfloat16* la, const __nv_bfloat16* x, float* h, int in) {
    float a = 0.f;
    for (int i = threadIdx.x; i < in; i += 256)
        a += __bfloat162float(la[(size_t)blockIdx.x * in + i]) * __bfloat162float(x[i]);
    atomicAdd(h + blockIdx.x, a);
}

// dst = y + scaling * B h
__global__ void to_bf16_kernel(const float* y, const __nv_bfloat16* lb, const float* h, int rank, float scaling,
                               __nv_bfloat16* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int k = 0; k < rank; ++k) a += __bfloat162float(lb[(size_t)i * rank + k]) * h[k];
    dst[i] = __float2bfloat16(y[i] + scaling * a);
}

// tmp: 임시 공간 4 * (in/4 + ng + 1 + out + rank) byte. dst 는 BF16 [out]. la [rank, in], lb [out, rank]: LoRA (rank 0 이면 없음)
extern "C" void gemv_int8(int bits, const uint64_t* codes, const void* scale, const void* zero, const void* x, int* tmp,
                          void* dst, const void* la, const void* lb, int rank, float scaling,
                          int in, int out, int ng, int words, int slices) {
    int *q = tmp, *sx = q + in / 4;
    float *sc = reinterpret_cast<float*>(sx + ng), *y = sc + 1, *h = y + out;
    cudaMemsetAsync(y, 0, sizeof(float) * (out + rank));
    quant_x_kernel<<<1, 256>>>(static_cast<const __nv_bfloat16*>(x), reinterpret_cast<int8_t*>(q), sx, sc, in, ng);
    const int blocks = (out * slices + 255) / 256;
    const __half* s = static_cast<const __half*>(scale);
    const __half* z = static_cast<const __half*>(zero);
    if (bits == 2) gemv_int8_kernel<2><<<blocks, 256>>>(codes, s, z, q, sx, sc, y, out, ng, words, slices);
    else gemv_int8_kernel<4><<<blocks, 256>>>(codes, s, z, q, sx, sc, y, out, ng, words, slices);
    if (rank) lora_a_kernel<<<rank, 256>>>(static_cast<const __nv_bfloat16*>(la), static_cast<const __nv_bfloat16*>(x), h, in);
    to_bf16_kernel<<<(out + 255) / 256, 256>>>(y, static_cast<const __nv_bfloat16*>(lb), h, rank, scaling,
                                                  static_cast<__nv_bfloat16*>(dst), out);
}

// 여러 토큰: W 를 row 마다 scale 하나인 INT8 로 풀고 (INT8 x INT8 -> INT32) 곱셈은 cuBLAS 에 맡긴다.
template <int BITS>
__global__ void unpack_int8_kernel(const uint64_t* codes, const __half* scale, const __half* zero, const float* rs,
                                   int8_t* dst, int out, int ng, int words) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)ng * words * out) return;
    constexpr int PER = 64 / BITS;
    constexpr unsigned MASK = (1u << BITS) - 1;
    const int r = tid % out, gw = tid / out, g = gw / words;
    const float s = __half2float(scale[(size_t)g * out + r]) / rs[r], z = __half2float(zero[(size_t)g * out + r]) / rs[r];
    const uint64_t word = codes[tid];
    uint4* vec = reinterpret_cast<uint4*>(dst + (size_t)r * ng * words * PER + (size_t)gw * PER);
#pragma unroll
    for (int v = 0; v < PER / 16; ++v) {
        union { int8_t b[16]; uint4 u; } buf;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            buf.b[i] = (int8_t)rintf(fminf(fmaxf((float)((unsigned)(word >> (BITS * (v * 16 + i))) & MASK) * s + z, -127.f), 127.f));
        vec[v] = buf.u;
    }
}

extern "C" void unpack_int8(int bits, const uint64_t* codes, const void* scale, const void* zero, const float* rs,
                            void* dst, int out, int ng, int words) {
    const int blocks = ((size_t)ng * words * out + 255) / 256;
    const __half* s = static_cast<const __half*>(scale);
    const __half* z = static_cast<const __half*>(zero);
    int8_t* d = static_cast<int8_t*>(dst);
    if (bits == 2) unpack_int8_kernel<2><<<blocks, 256>>>(codes, s, z, rs, d, out, ng, words);
    else unpack_int8_kernel<4><<<blocks, 256>>>(codes, s, z, rs, d, out, ng, words);
}

extern "C" void quant_tokens(const void* x, void* q, float* sc, int T, int in) {
    quant_x_kernel<<<T, 256>>>(static_cast<const __nv_bfloat16*>(x), static_cast<int8_t*>(q), nullptr, sc, in, 1);
}

__global__ void finish_kernel(const int* y, const float* sc, const float* rs, __nv_bfloat16* dst, int T, int out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)T * out) dst[i] = __float2bfloat16((float)y[i] * sc[i / out] * rs[i % out]);
}

// INT32 [T, out] x 토큰 scale x row scale -> BF16
extern "C" void finish_int8(const int* y, const float* sc, const float* rs, void* dst, int T, int out) {
    finish_kernel<<<((size_t)T * out + 255) / 256, 256>>>(y, sc, rs, static_cast<__nv_bfloat16*>(dst), T, out);
}

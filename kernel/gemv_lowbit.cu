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

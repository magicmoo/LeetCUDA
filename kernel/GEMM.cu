#include "GEMM.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <torch/extension.h>
#include <torch/types.h>

__global__ void gemm_naive_f16_kernel(half *a, half *b, half *c, int M, int N,
                                      int K) {

  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;

  if (n < N && m < M) {
    half sum = 0;
    for (int k = 0; k < K; k++) {
      sum += a[m * K + k] * b[k * N + n];
    }
    c[m * N + n] = sum;
  }
}

void gemm_naive_f16(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
  const int M = a.size(0);
  const int N = b.size(1);
  const int K = a.size(1);

  constexpr int BM = 32;
  constexpr int BN = 32;

  dim3 block(BN, BM);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

  gemm_naive_f16_kernel<<<grid, block>>>(reinterpret_cast<half *>(a.data_ptr()),
                                         reinterpret_cast<half *>(b.data_ptr()),
                                         reinterpret_cast<half *>(c.data_ptr()),
                                         M, N, K);
}

template <const int BM = 32, const int BN = 32, const int BK = 32>
__global__ void gemm_sliced_k_f16_kernel(half *a, half *b, half *c, int M,
                                         int N, int K) {
  __shared__ half s_a[BM][BK], s_b[BK][BN];
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;

  int bn = threadIdx.x;
  int bm = threadIdx.y;

  half sum = 0;
  for (int bk = 0; bk <= K; bk += BK) {
    for (int j = 0; j < BK; j += BN) {
      if (j + bn < BK)
        s_a[bm][j + bn] = a[bm * K + (bk + j + bn)];
    }
    for (int i = 0; i < BK; i += BM) {
      if (i + bm < BK)
        s_b[i + bm][bn] = b[(bk + i + bm) * N + bn];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; k++) {
      sum += s_a[bm][k] * s_b[k][bn];
    }
    __syncthreads();
  }

  c[m * N + n] = sum;
}

void gemm_sliced_k_f16(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
  const int M = a.size(0);
  const int N = b.size(1);
  const int K = a.size(1);

  constexpr int BM = 32;
  constexpr int BN = 32;
  constexpr int BK = 32;

  dim3 block(BN, BM);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

  gemm_sliced_k_f16_kernel<BM, BN, BK>
      <<<grid, block>>>(reinterpret_cast<half *>(a.data_ptr()),
                        reinterpret_cast<half *>(b.data_ptr()),
                        reinterpret_cast<half *>(c.data_ptr()), M, N, K);
}

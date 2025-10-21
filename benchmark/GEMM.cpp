#include "GEMM.h"
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <iostream>
#include <torch/torch.h>

void check(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
  torch::Tensor true_c = torch::matmul(a, b);
  if (torch::allclose(c, true_c)) {
    std::cout << "the output is true" << std::endl;
  } else {
    std::cout << "the output is false" << std::endl;
  }
}
int main() {
  torch::Device gpu_device(torch::kCUDA, 0);
  at::Tensor a = at::randn({10240, 10240}).to(gpu_device);
  at::Tensor b = at::randn({10240, 10240}).to(gpu_device);
  at::Tensor c = at::randn({10240, 10240}).to(gpu_device);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  float milliseconds = 0;

  cudaEventRecord(start, 0);

  gemm_naive_f16(a, b, c);

  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&milliseconds, start, stop);

  std::cout << "elapsed time: " << milliseconds << " ms" << std::endl;
  std::cout << "done" << "\n";
  check(a, b, c);

  cudaEventRecord(start, 0);

  gemm_sliced_k_f16(a, b, c);

  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&milliseconds, start, stop);
  std::cout << "elapsed time: " << milliseconds << " ms" << std::endl;
  std::cout << "done" << "\n";
  check(a, b, c);

  return 0;
}

#pragma once

#include<torch/types.h>

void gemm_naive_f16(torch::Tensor a, torch::Tensor b, torch::Tensor c);
void gemm_sliced_k_f16(torch::Tensor a, torch::Tensor b, torch::Tensor c);

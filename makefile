INCLUDE_DIRS=-I/home/liujun/miniconda3/envs/LeetCUDA/include/python3.11 -I/home/liujun/miniconda3/envs/LeetCUDA/lib/python3.11/site-packages/pybind11/include -I/home/liujun/miniconda3/envs/LeetCUDA/lib/python3.11/site-packages/torch/include

ARCHS_86=-gencode arch=compute_86,code=sm_86
DEFAULT_FLAGS_86=-O2 $(ARCH_86) --std=c++17 $(INCLUDE_DIRS) --expt-relaxed-constexpr -lcublas


nvcc GEMM.cu -o output/gemm $(DEFAULT_FLAGS_86)



import subprocess
import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
    CUDA_HOME,
)
from tools.utils import (get_build_sources, get_build_cuda_cflags)

PACKAGE_NAME = "toy-gemm"
ext_modules = []
generator_flag = []
cc_flag = []
cc_flag.append("-gencode")
cc_flag.append("arch=compute_86,code=sm_86")

this_dir = os.path.dirname(os.path.abspath(__file__))
ext_modules.append(
    CUDAExtension(
        name=PACKAGE_NAME,
        sources=get_build_sources(),
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"] + generator_flag,
            "nvcc": get_build_cuda_cflags(build_pkg=True) + generator_flag + cc_flag,
        },
        include_dirs=[
            Path(this_dir)/"pybind"
        ],
    )
)

setup(
    name=PACKAGE_NAME,
    version="0.1.0",
    packages=find_packages(),

)

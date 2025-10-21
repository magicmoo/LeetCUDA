cmake_minimum_required(VERSION 3.10)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project("toy_gemm" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
message(STATUS "Python: ${Python3_INCLUDE_DIRS}")

add_library(gemm_lib STATIC ${CMAKE_CURRENT_SOURCE_DIR}/kernel/GEMM.cu)
target_include_directories(gemm_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/kernel)
target_link_libraries(gemm_lib PRIVATE "${TORCH_LIBRARIES}")
target_link_libraries(gemm_lib PRIVATE ${Python3_LIBRARIES})
target_include_directories(gemm_lib PRIVATE ${Python3_INCLUDE_DIRS})

add_executable(benchmark benchmark/GEMM.cpp)
target_link_libraries(benchmark PRIVATE gemm_lib)
target_link_libraries(benchmark PRIVATE "${TORCH_LIBRARIES}")
target_link_libraries(benchmark PRIVATE ${Python3_LIBRARIES})
target_include_directories(benchmark PRIVATE ${Python3_INCLUDE_DIRS})

set(EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/bin)

message(STATUS "Found Torch: ${TORCH_DIR}")
message(STATUS "Torch libraries: ${TORCH_LIBRARIES}")

target_include_directories(benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/kernel")

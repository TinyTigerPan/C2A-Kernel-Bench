cmake_minimum_required(VERSION 3.16)
project(c2a_l3_sparge_block_sparse_video_attn LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

set(RUN_MODE "npu" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION "Ascend910B3" CACHE STRING "Ascend SOC version")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
endif()

execute_process(
  COMMAND python3 -c "import os; os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'; import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND python3 -c "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND python3 -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('torch_npu').origin))"
  OUTPUT_VARIABLE TORCH_NPU_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}" "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 REQUIRED)
find_package(Torch REQUIRED)

set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
if(NOT ASCEND_HOME_PATH)
  set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
include(${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(c2a_kernels SHARED
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/qk_cube_kernel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/vec_kernel.cpp
)

ascendc_library(c2a_pv_kernels SHARED
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/pv_cube_kernel.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/pv_dummy.cpp
)

pybind11_add_module(c2a_ext
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc/binding.cpp
)

target_include_directories(c2a_ext PRIVATE
  ${pybind11_INCLUDE_DIRS}
  ${TORCH_INCLUDE_DIRS}
  ${TORCH_NPU_PATH}/include
  ${TORCH_NPU_PATH}/include/third_party/acl/inc
  ${ASCEND_HOME_PATH}/include
  ${ASCEND_HOME_PATH}/aarch64-linux/include
  ${ASCEND_HOME_PATH}/include/ascendc/host_api
)

target_link_directories(c2a_ext PRIVATE
  ${TORCH_NPU_PATH}/lib
  ${ASCEND_HOME_PATH}/lib64
  ${ASCEND_HOME_PATH}/aarch64-linux/lib64
)

target_link_libraries(c2a_ext PRIVATE
  c2a_kernels
  c2a_pv_kernels
  ${TORCH_LIBRARIES}
  torch_npu
  ascendcl
  platform
  tiling_api
)

set_target_properties(c2a_ext PROPERTIES
  BUILD_RPATH "$ORIGIN:${TORCH_NPU_PATH}/lib:${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/aarch64-linux/lib64"
  INSTALL_RPATH "$ORIGIN:${TORCH_NPU_PATH}/lib:${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/aarch64-linux/lib64"
)

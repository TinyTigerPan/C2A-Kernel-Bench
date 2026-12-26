#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_cryoem_fourier_slice_insert(
    uint32_t blockDim, void* stream,
    void* vol_re, void* vol_im, void* rot_mats, void* ctf,
    void* slice_re, void* slice_im,
    int32_t B, int32_t D, int32_t S, float kb_alpha);

std::tuple<torch::Tensor, torch::Tensor> cryoem_fourier_slice_insert_op(
    torch::Tensor vol_re,
    torch::Tensor vol_im,
    torch::Tensor rot_mats,
    torch::Tensor ctf,
    double kb_alpha) {
    int32_t B = static_cast<int32_t>(rot_mats.size(0));
    int32_t D = static_cast<int32_t>(vol_re.size(0));
    int32_t S = static_cast<int32_t>(ctf.size(1));
    auto slice_re = torch::empty({B, S, S}, vol_re.options());
    auto slice_im = torch::empty({B, S, S}, vol_re.options());
    if (B == 0 || S == 0) return {slice_re, slice_im};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tilesPerImg = ((S + 7) / 8) * ((S + 7) / 8);
    int32_t totalTiles = B * tilesPerImg;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(totalTiles, 40));
    launch_cryoem_fourier_slice_insert(
        blockDim, stream,
        vol_re.data_ptr(), vol_im.data_ptr(), rot_mats.data_ptr(), ctf.data_ptr(),
        slice_re.data_ptr(), slice_im.data_ptr(),
        B, D, S, static_cast<float>(kb_alpha));
    return {slice_re, slice_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("cryoem_fourier_slice_insert", &cryoem_fourier_slice_insert_op, "Cryo-EM 3D Fourier Slice Extraction Ascend C");
}

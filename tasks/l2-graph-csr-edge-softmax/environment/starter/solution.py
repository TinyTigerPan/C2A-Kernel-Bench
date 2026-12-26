"""Implement your Ascend C CSR Edge Softmax operator wrapper here."""
import torch
import torch_npu  # noqa: F401


def csr_edge_softmax(row_ptr: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError(
        "Implement csrc/kernel.cpp and csrc/binding.cpp, build with build.sh, and call c2a_ext here."
    )

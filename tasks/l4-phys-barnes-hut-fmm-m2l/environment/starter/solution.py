import torch

def fmm_m2l_translation(
    M_re: torch.Tensor,
    M_im: torch.Tensor,
    interact_src: torch.Tensor,
    interact_type: torch.Tensor,
    T_re: torch.Tensor,
    T_im: torch.Tensor,
):
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")

import torch

def boltz_pairformer_block(
    z: torch.Tensor,
    out_a_proj: torch.Tensor, out_a_gate: torch.Tensor,
    out_b_proj: torch.Tensor, out_b_gate: torch.Tensor, out_gate: torch.Tensor,
    in_a_proj: torch.Tensor,  in_a_gate: torch.Tensor,
    in_b_proj: torch.Tensor,  in_b_gate: torch.Tensor,  in_gate: torch.Tensor,
    ln_out_w: torch.Tensor, ln_out_b: torch.Tensor,
    ln_in_w: torch.Tensor,  ln_in_b: torch.Tensor,
    ln_tr_w: torch.Tensor,  ln_tr_b: torch.Tensor,
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")

import torch

def viterbi_log_crf_decode(
    trans_scores: torch.Tensor,
    init_scores: torch.Tensor,
):
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")

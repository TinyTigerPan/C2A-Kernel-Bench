import torch


def tp4_vocab_parallel_cross_entropy(
    vocab_logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    group=None,
) -> torch.Tensor:
    raise NotImplementedError(
        "Build your Ascend C + HCCL extension (bash build.sh) and wire it here."
    )

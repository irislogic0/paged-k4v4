import torch
from .combine import paged_k4v4_forward


@torch.library.custom_op("k4v4::paged_attention", mutates_args=())
def paged_k4v4_op(
    q: torch.Tensor,
    Kp: torch.Tensor,
    Ksc: torch.Tensor,
    Kzr: torch.Tensor,
    Vp: torch.Tensor,
    Vsc: torch.Tensor,
    Vzr: torch.Tensor,
    BT: torch.Tensor,
    Lens: torch.Tensor,
    num_splits: int = 16,
) -> torch.Tensor:
    return paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, num_splits=num_splits)


@paged_k4v4_op.register_fake
def _(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, num_splits=16):
    return torch.empty_like(q)

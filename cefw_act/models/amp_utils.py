"""Shared T4 FP16 AMP and multiple-of-8 alignment helpers for CEFW.

Strictly targets NVIDIA Turing (sm_75) FP16 Tensor Cores using torch.float16.
Never enables torch.bfloat16. On CPU or when use_amp=False, autocast and
GradScaler are bypassed completely so baseline FP32 paths remain bit-compatible.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

AMP_DTYPE: torch.dtype = torch.float16


def _device_type(device: Optional[Union[torch.device, str]]) -> str:
    if device is None:
        return "cpu"
    return torch.device(device).type


def is_amp_enabled(
    device: Optional[Union[torch.device, str]],
    use_amp: bool = True,
) -> bool:
    """Return True iff FP16 AMP should be active (CUDA device + use_amp=True)."""
    return bool(use_amp) and _device_type(device) == "cuda" and torch.cuda.is_available()


def amp_autocast(
    device: Optional[Union[torch.device, str]],
    use_amp: bool = True,
) -> contextlib.AbstractContextManager:
    """Return a CUDA FP16 autocast context when active, or nullcontext otherwise."""
    if is_amp_enabled(device, use_amp=use_amp):
        return torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=True)
    return contextlib.nullcontext()


@contextlib.contextmanager
def fp32_autocast(
    device: Optional[Union[torch.device, str]] = None,
) -> Iterator[None]:
    """Force FP32 execution inside active autocast contexts without invoking autocast when inactive."""
    cuda_active = torch.is_autocast_enabled("cuda")
    cpu_active = torch.is_autocast_enabled("cpu")
    if not cuda_active and not cpu_active:
        yield
        return
    with contextlib.ExitStack() as stack:
        if cuda_active:
            stack.enter_context(torch.amp.autocast("cuda", enabled=False))
        if cpu_active:
            stack.enter_context(torch.amp.autocast("cpu", enabled=False))
        yield


def create_grad_scaler(
    device: Optional[Union[torch.device, str]],
    use_amp: bool = True,
) -> Optional[torch.amp.GradScaler]:
    """Return a CUDA GradScaler when FP16 AMP is active, or None when disabled."""
    if is_amp_enabled(device, use_amp=use_amp):
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def align_dim_8(dim: int) -> int:
    """Round a positive dimension up to the nearest multiple of 8 for T4 Tensor Cores."""
    d = int(dim)
    return ((d + 7) // 8) * 8


def pad_to_multiple_of_8(
    x: torch.Tensor,
    target_dim: Optional[int] = None,
) -> torch.Tensor:
    """Deterministically zero-pad the last dimension of x to target_dim (or next multiple of 8)."""
    cur_dim = x.shape[-1]
    tgt = align_dim_8(cur_dim) if target_dim is None else int(target_dim)
    if cur_dim >= tgt:
        return x
    return F.pad(x, (0, tgt - cur_dim), mode="constant", value=0.0)


class PaddedSequential(nn.Sequential):
    """nn.Sequential that deterministically zero-pads its input to a multiple of 8.

    Preserves standard nn.Sequential state_dict keys and copy.deepcopy semantics
    while aligning unaligned nn.Linear input dimensions for T4 FP16 Tensor Cores.
    """

    def __init__(self, expected_in_dim: int, *args: nn.Module, pad_at_index: int = 0):
        super().__init__(*args)
        self.expected_in_dim = int(expected_in_dim)
        self.padded_in_dim = align_dim_8(expected_in_dim)
        self.pad_at_index = int(pad_at_index)

    def _pad_input(self, input: torch.Tensor) -> torch.Tensor:
        if input.shape[-1] < self.padded_in_dim:
            return F.pad(
                input,
                (0, self.padded_in_dim - input.shape[-1]),
                mode="constant",
                value=0.0,
            )
        return input

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.pad_at_index == 0:
            return super().forward(self._pad_input(input))
        for idx, module in enumerate(self):
            if idx == self.pad_at_index:
                input = self._pad_input(input)
            input = module(input)
        return input

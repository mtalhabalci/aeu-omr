"""Low-rank adaptation (LoRA; Hu et al., ICLR 2022) of the linear layers of the network.

The weight W (out x in) a linear layer was trained with stays frozen. Beside it two small matrices are trained,
B (out x r) and A (r x in), and the layer computes W x + (alpha / r) B A x. A starts random and B at zero, so the
network starts as exactly the one that was loaded.

    add_lora(model, rank, alpha)    wraps the linear layers of the encoder's used stages, of its projection and of
                                    the decoder's attention stack; embeddings and output heads are left as they are
    merge_lora(model)               adds (alpha / r) B A to each W and puts the plain layers back

A merged model has the keys and shapes of a network trained whole, so nothing that reads a checkpoint knows of LoRA
and reading costs what it cost before.
"""

import math
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional

from training.architecture.transformer.tromr_arch import TrOMR

# The encoder reads its features at the end of stage 2 (stride 16); stage 3 is never run.
ENCODER_STAGES = 3


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be at least 1")
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        weight = base.weight
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=weight.device, dtype=weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=weight.device, dtype=weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        for param in base.parameters():
            param.requires_grad = False

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low_rank = functional.linear(functional.linear(x, self.lora_a), self.lora_b)
        return self.base(x) + low_rank * self.scaling

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """The plain layer with the trained product added to its weight."""
        delta = (self.lora_b.double() @ self.lora_a.double()) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


def _roots(model: TrOMR) -> list[tuple[str, nn.Module]]:
    """The parts of the network whose linear layers are adapted, with the names they are reported by."""
    backbone = model.encoder.model
    roots: list[tuple[str, nn.Module]] = [
        (f"encoder.stage{i}", stage) for i, stage in enumerate(backbone.stages[:ENCODER_STAGES])
    ]
    roots.append(("decoder.layers", model.decoder.net.attn_layers))
    return roots


def _replace(root: nn.Module, make: Callable[[nn.Module], nn.Module | None]) -> int:
    """Replaces the children `make` answers for, at any depth; the number replaced."""
    count = 0
    for parent in list(root.modules()):
        for name, child in list(parent.named_children()):
            new = make(child)
            if new is not None:
                setattr(parent, name, new)
                count += 1
    return count


def add_lora(model: TrOMR, rank: int, alpha: float) -> dict[str, int]:
    """Wraps the linear layers; the number of layers wrapped in each part.

    The caller freezes the network first: only the two matrices of each wrapped layer are left to train here.
    """

    def wrap(module: nn.Module) -> nn.Module | None:
        return LoRALinear(module, rank, alpha) if isinstance(module, nn.Linear) else None

    counts = {name: _replace(root, wrap) for name, root in _roots(model)}
    if isinstance(model.encoder.proj, nn.Linear):
        model.encoder.proj = LoRALinear(model.encoder.proj, rank, alpha)
        counts["encoder.proj"] = 1
    return counts


def merge_lora(model: TrOMR) -> int:
    """Puts the plain layers back with the trained product added; the number of layers merged."""

    def unwrap(module: nn.Module) -> nn.Module | None:
        return module.merged() if isinstance(module, LoRALinear) else None

    return _replace(model, unwrap)


def lora_parameters(model: nn.Module) -> int:
    return sum(
        m.lora_a.numel() + m.lora_b.numel() for m in model.modules() if isinstance(m, LoRALinear)
    )

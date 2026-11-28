"""MLP architecture with optional NeRF-style sinusoidal positional encoding and skip connections.

Adapted from Idiap RDF / CDF (MIT License).
"""

from __future__ import annotations

from typing import Sequence, Type

import torch
from torch import nn


def _build_mlp_block(
    channels: Sequence[int],
    act_fn: Type[nn.Module] = nn.ReLU,
    is_last: bool = False,
) -> nn.Sequential:
    layers = []
    if not is_last:
        for i in range(1, len(channels)):
            layers.append(nn.Sequential(nn.Linear(channels[i - 1], channels[i]), act_fn()))
    else:
        for i in range(1, len(channels) - 1):
            layers.append(nn.Sequential(nn.Linear(channels[i - 1], channels[i]), act_fn()))
        layers.append(nn.Sequential(nn.Linear(channels[-2], channels[-1])))
    return nn.Sequential(*layers)


class MLPRegression(nn.Module):
    """Multi-layer perceptron used for neural 2D and 7D Configuration Space Distance Fields."""

    def __init__(
        self,
        input_dims: int = 10,
        output_dims: int = 1,
        mlp_layers: Sequence[int] = (128, 128, 128, 128, 128),
        skips: Sequence[int] = (2,),
        act_fn: Type[nn.Module] = nn.ReLU,
        nerf: bool = True,
    ) -> None:
        super().__init__()
        self.nerf = nerf
        mlp_layers_list = list(mlp_layers)
        skips_list = list(skips)

        effective_in = 3 * input_dims if nerf else input_dims
        mlp_arr = []
        if len(skips_list) > 0:
            mlp_arr.append(list(mlp_layers_list[0 : skips_list[0]]))
            mlp_arr[0][-1] -= effective_in
            for s in range(1, len(skips_list)):
                mlp_arr.append(list(mlp_layers_list[skips_list[s - 1] : skips_list[s]]))
                mlp_arr[-1][-1] -= effective_in
            mlp_arr.append(list(mlp_layers_list[skips_list[-1] :]))
        else:
            mlp_arr.append(list(mlp_layers_list))

        mlp_arr[-1].append(output_dims)
        mlp_arr[0].insert(0, effective_in)

        self.layers = nn.ModuleList()
        for arr in mlp_arr[:-1]:
            self.layers.append(_build_mlp_block(arr, act_fn=act_fn, is_last=False))
        self.layers.append(_build_mlp_block(mlp_arr[-1], act_fn=act_fn, is_last=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.nerf:
            x_in = torch.cat((x, torch.sin(x), torch.cos(x)), dim=-1)
        else:
            x_in = x
        y = self.layers[0](x_in)
        for layer in self.layers[1:]:
            y = layer(torch.cat((y, x_in), dim=1))
        return y

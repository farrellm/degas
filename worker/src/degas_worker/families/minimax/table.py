"""MiniMax-H3-Image's transformer with its AdaLN projections replaced by lookup tables.

Each of the 50 blocks projects the timestep embedding to its modulation with a 2688 → 96768
linear: 13B of the transformer's 33B parameters. The checkpoint only ever runs at seven
timesteps (its six fixed sampling steps, and the 0.999 an edit's references are held at), so
`convert.py` evaluates each projection at those seven and keeps the outputs: exact, and 68 MB
instead of 26 GB. The rest of the transformer is then quantized to int8.
"""

from typing import Any

import torch
from diffusers import MiniMaxH3ImageTransformer2DModel
from diffusers.configuration_utils import register_to_config
from torch import nn

# The timesteps the checkpoint runs at: `1 - sigma` for its sampling grid (diffusers'
# `sample_sigmas`, without the final 0), rounded through float32 as the pipeline does, and the
# references' `reference_noise_aug`.
SAMPLE_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
)
REFERENCE_T = 0.999
TABLE_ROWS = len(SAMPLE_SIGMAS) + 1
# How close an input must be to a key, as a share of the smallest distance between two keys.
MATCH_SHARE = 0.1


def table_timesteps() -> torch.Tensor:
    """The table's timesteps, computed as the pipeline computes them."""
    steps = torch.tensor([1.0 - s for s in SAMPLE_SIGMAS], dtype=torch.float32)
    return torch.cat([steps, torch.tensor([REFERENCE_T], dtype=torch.float32)])


class ModulationTable(nn.Module):  # type: ignore[misc]
    """A linear known only at a few inputs: `keys` and the linear's `values` there.

    An input row is matched to its nearest key, and one that isn't close to any (a timestep
    the table wasn't built for) is an error rather than a wrong modulation.
    """

    def __init__(self, in_features: int, out_features: int, rows: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Parameters, not buffers, so diffusers casts them with the model's dtype and
        # `get_parameter_dtype` (which the block casts its input with) finds a float.
        self.keys = nn.Parameter(torch.zeros(rows, in_features), requires_grad=False)
        self.values = nn.Parameter(torch.zeros(rows, out_features), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.keys.float()
        dist = torch.cdist(x.float(), keys)
        nearest, index = dist.min(dim=1)
        # A row must be far closer to its key than the keys are to each other: rounding (another
        # device's float32, then bf16) moves a row a little, but another timestep moves it a lot.
        if bool((nearest > self.tolerance()).any()):
            raise ValueError(
                "MiniMax-H3-Image's modulation table has no entry for this timestep: it holds "
                "only the checkpoint's six sampling steps and the references' 0.999"
            )
        return self.values.index_select(0, index)

    def tolerance(self) -> torch.Tensor:
        keys = self.keys.float()
        gaps = torch.cdist(keys, keys)
        gaps.fill_diagonal_(float("inf"))
        return MATCH_SHARE * gaps.min()


class MiniMaxH3ImageTabledTransformer(MiniMaxH3ImageTransformer2DModel):  # type: ignore[misc]
    """The transformer with a `ModulationTable` in place of every block's `adaln_proj.linear`."""

    @register_to_config  # type: ignore[untyped-decorator]
    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        num_pdd_heads: int = 6,
        modulation_rows: int = TABLE_ROWS,
    ) -> None:
        super().__init__(
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_refiner_layers=num_refiner_layers,
            ffn_dim=ffn_dim,
            in_channels=in_channels,
            patch_size=patch_size,
            text_dim=text_dim,
            freq_dim=freq_dim,
            time_embed_hidden_dim=time_embed_hidden_dim,
            time_embed_dim=time_embed_dim,
            rope_freq_dim=rope_freq_dim,
            rope_theta=rope_theta,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
            num_pdd_heads=num_pdd_heads,
        )
        for block in self.transformer_blocks:
            linear = block.adaln_proj.linear
            block.adaln_proj.linear = ModulationTable(
                linear.in_features, linear.out_features, modulation_rows
            )


def tabulate(transformer: Any) -> None:
    """Replace a stock transformer's AdaLN projections by their tables, in place.

    The keys are what the block feeds its projection: `silu(temb)` in the projection's dtype,
    with `temb` from the float32 timestep embedder, as in the transformer's `forward`.
    """
    timesteps = table_timesteps()
    embedder = transformer.time_embedder
    device = next(embedder.parameters()).device
    with torch.no_grad():
        proj = transformer.time_proj(timesteps.to(device))
        temb = embedder(proj.to(next(embedder.parameters()).dtype))
        for block in transformer.transformer_blocks:
            linear = block.adaln_proj.linear
            keys = nn.functional.silu(temb).to(linear.weight.dtype)
            values = linear(keys.to(linear.weight.device))
            table = ModulationTable(linear.in_features, linear.out_features, len(timesteps))
            table.keys.data = keys.to(linear.weight.device)
            table.values.data = values
            block.adaln_proj.linear = table

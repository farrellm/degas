"""PAN 2's per-block timestep modulation, kept on the CPU and tabulated for each job.

Each of the 44 joint blocks projects the timestep embedding to its AdaLN modulation with a
4096 → 24576 linear (`norm1.linear`), which PAN 2 keeps in float32: 4.4B parameters, 17.6 GB,
more than half of what the int8 transformer would otherwise put on the GPU. The input depends
only on the timestep, and a job runs at a few known ones (its sampling steps), so before each
job `prepare` evaluates every projection at them on the CPU and keeps the outputs, about 5 MB
a block. The weights never go to the GPU: they're plain tensors, not parameters, so `.to()`
and the offload hooks pass them by. An input that matches no tabulated timestep (it shouldn't
happen) is projected exactly on the CPU, with a warning.

MiniMax tabulates its projections once, at its fixed steps (`minimax/table.py`); PAN 2's steps
and shift are settings, so its tables are made per job instead.
"""

import logging
from typing import Any

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)

# How close an input must be to a key, as a share of the smallest distance between two keys.
MATCH_SHARE = 0.1
# With a single key: how close, relative to the key's norm.
MATCH_ALONE = 1e-3


class ModulationLinear(nn.Module):  # type: ignore[misc]
    """A linear whose weights stay on the CPU, answered from a table of its outputs at the
    current job's inputs."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        w = weight.detach().to("cpu")
        # Stored in bf16 when that loses nothing (a bf16 model saved in float32).
        low = w.to(torch.bfloat16)
        self.weight_cpu = low if torch.equal(low.float(), w.float()) else w.float()
        self.bias_cpu = None if bias is None else bias.detach().to("cpu", torch.float32)
        self.out_features, self.in_features = w.shape
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.tolerance = 0.0
        self.warned = False

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """The exact output for rows `x`, on the CPU in float32."""
        out = x.detach().to("cpu", torch.float32) @ self.weight_cpu.float().T
        return out if self.bias_cpu is None else out + self.bias_cpu

    def tabulate(self, keys: torch.Tensor) -> None:
        """Keep the outputs at `keys` (float32 rows on the CPU)."""
        self.keys = keys
        self.values = self.project(keys)
        if len(keys) > 1:
            self.tolerance = MATCH_SHARE * float(torch.pdist(keys).min())
        else:
            self.tolerance = MATCH_ALONE * float(keys.norm())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.keys is None or self.values is None:
            return self.project(x).to(x.device, x.dtype)
        if self.keys.device != x.device:
            self.keys = self.keys.to(x.device)
            self.values = self.values.to(x.device)
        # Exact distances: the matmul form loses too much in 4096 dimensions.
        dist = torch.cdist(x.float(), self.keys, compute_mode="donot_use_mm_for_euclid_dist")
        nearest, index = dist.min(dim=1)
        out = self.values[index]
        missed = nearest > self.tolerance
        if bool(missed.any()):
            if not self.warned:
                log.warning("PAN 2 modulation: a timestep outside the table, projected exactly")
                self.warned = True
            out = out.clone()
            out[missed] = self.project(x[missed]).to(x.device)
        return out.to(x.dtype)


def install(transformer: Any) -> None:
    """Replace each joint block's `norm1.linear` with a `ModulationLinear`. Call on the CPU,
    before the transformer is moved."""
    for block in transformer.transformer_blocks:
        linear = block.norm1.linear
        if isinstance(linear, ModulationLinear):
            continue
        block.norm1.linear = ModulationLinear(linear.weight, linear.bias)


def job_timesteps(scheduler: Any, steps: int) -> torch.Tensor:
    """The timesteps a job runs at, as PAN2SetTimestepsStep sets them: `steps` uniform sigmas
    from 1 down to (excluding) 0, shifted by the scheduler."""
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 0.0, steps + 1)[:-1], device="cpu")
    timesteps: torch.Tensor = scheduler.timesteps
    return timesteps


def prepare(transformer: Any, timesteps: torch.Tensor) -> None:
    """Tabulate every block's modulation at `timesteps`, through the transformer's own
    timestep embedding (wherever it is), as its forward computes the linear's input."""
    embedder = transformer.time_embedder
    weight = embedder.linear_1.weight
    rows = []
    # Not inference_mode: the tables are read, and a missed row written, outside it.
    with torch.no_grad():
        for t in timesteps:
            # One at a time, at batch 1, as the pipeline calls it.
            proj = transformer.time_proj(t.reshape(1).to(weight.device)).to(weight.dtype)
            rows.append(nn.functional.silu(embedder(proj)).float().cpu())
        keys = torch.cat(rows)
        for block in transformer.transformer_blocks:
            block.norm1.linear.tabulate(keys)

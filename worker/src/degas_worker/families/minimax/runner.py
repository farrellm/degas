"""MiniMax-H3-Image runner: text-to-image, and editing from up to 16 images (design §4.3).

diffusers runs MiniMax-H3-Image as a modular pipeline. Its components load from the Drive
folder's subfolders: the int8 text encoder (Qwen3-VL cut to 51 layers), the int8 transformer
with its AdaLN projections tabulated (`table.py`), and the float32 VAE. Together they are about
51 GB, so on a 40 GB card they're chained through offload hooks and come to the GPU one at a
time; on an 80 GB card they stay resident. The checkpoint samples on its own six steps with no
CFG, so the only settings are the prompt, size and seed.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from accelerate import cpu_offload_with_hook
from accelerate.hooks import remove_hook_from_module
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3Scheduler
from diffusers.modular_pipelines import MiniMaxH3ImageBlocks
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from degas_worker.families.base import Output, RunContext
from degas_worker.families.klein import _open
from degas_worker.families.minimax.table import MiniMaxH3ImageTabledTransformer
from degas_worker.families.offload import OFFLOAD_ABOVE, module_bytes
from degas_worker.families.runtime import (
    free_gpu_memory,
    png_output,
    scheduler_progress,
    seeded,
)
from degas_worker.spec import Spec

# Keep in sync with the server descriptor (degas/families/minimax.py).
REF_MAX_PIXELS = 2048 * 2048
# The checkpoint's fixed sampling grid.
STEPS = 6
# The order the models run in, for offloading one at a time.
MODELS = ("text_encoder", "transformer", "vae")


class MiniMaxRunner:
    def __init__(self) -> None:
        self.pipe: Any = None
        self.model_path: Path | None = None
        # Whether the models don't all fit on the GPU, and so are chained through offload hooks.
        self.offloaded = False
        self.hooks: list[Any] = []

    def run(self, spec: Spec, seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        mode = spec.get("mode")
        if mode not in ("t2i", "edit"):
            raise ValueError(f"MiniMax-H3-Image can't do {mode!r}")
        model = spec["model"]
        path = ctx.fetch_asset(model["path"], model.get("size"))
        inputs = spec.get("inputs") or {}
        images: list[Image.Image] = []
        if mode == "edit":
            refs = [inputs["source"], *inputs.get("refs", [])]
            images = [_shrink(_open(ctx.blob(ref))) for ref in refs]
        ctx.check_cancelled()
        ctx.progress(0, "load", 0, 1)
        self._load(path)
        # A job that stopped mid-pipeline (cancelled, or out of memory) left its model on the
        # GPU, and the text encoder's hook, first in the chain, wouldn't send it back.
        for hook in self.hooks:
            hook.offload()
        ctx.progress(0, "load", 1, 1)

        params = spec["params"]
        kwargs: dict[str, Any] = {
            "prompt": params["prompt"],
            "width": int(params["width"]),
            "height": int(params["height"]),
        }
        if images:
            kwargs["image"] = images
        for item, seed in enumerate(seeds):
            ctx.check_cancelled()
            ctx.progress(item, "denoise", 0, STEPS)
            with scheduler_progress(self.pipe.scheduler, ctx, item, STEPS):
                image = self.pipe(**kwargs, generator=seeded(seed), output="images")[0]
            ctx.progress(item, "encode", STEPS, STEPS)
            yield png_output(item, seed, image)

    def _load(self, path: Path) -> None:
        if self.pipe is not None and self.model_path == path:
            return
        self.unload()
        pipe = MiniMaxH3ImageBlocks().init_pipeline()
        pipe.update_components(
            text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(
                path / "text_encoder", dtype=torch.bfloat16, local_files_only=True
            ),
            transformer=MiniMaxH3ImageTabledTransformer.from_pretrained(
                path / "transformer", torch_dtype=torch.bfloat16, local_files_only=True
            ),
            # Float32, as MiniMax ships and runs it.
            vae=AutoencoderKLMiniMaxH3Image.from_pretrained(
                path / "vae", torch_dtype=torch.float32, local_files_only=True
            ),
            tokenizer=Qwen2TokenizerFast.from_pretrained(path / "tokenizer"),
            processor=Qwen3VLProcessor.from_pretrained(path / "processor"),
            scheduler=MiniMaxH3Scheduler.from_pretrained(path / "scheduler"),
        )
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.model_path = path
        self._place()

    def _models(self) -> list[torch.nn.Module]:
        return [getattr(self.pipe, name) for name in MODELS]

    def _place(self) -> None:
        """Put every model on the GPU if they fit (an 80 GB card), or else chain offload hooks
        through them, so each comes in when it runs and sends the one before it back."""
        _free, total = torch.cuda.mem_get_info()
        models = self._models()
        self.offloaded = sum(module_bytes(m) for m in models) > total * OFFLOAD_ABOVE
        for m in models:
            m.to("cpu" if self.offloaded else "cuda")
        free_gpu_memory()
        if self.offloaded:
            hook = None
            for m in models:
                _, hook = cpu_offload_with_hook(m, "cuda", prev_module_hook=hook)
                self.hooks.append(hook)

    def unload(self) -> None:
        if self.pipe is None:
            return
        for hook in self.hooks:
            hook.offload()
        for m in self._models():
            remove_hook_from_module(m, recurse=True)
        self.hooks = []
        self.pipe = None
        self.model_path = None
        self.offloaded = False
        free_gpu_memory()


def _shrink(image: Image.Image) -> Image.Image:
    """An image scaled down to at most REF_MAX_PIXELS (the pipeline then fits its short edge
    into 1024 to 2048 px, keeping its aspect)."""
    w, h = image.size
    if w * h <= REF_MAX_PIXELS:
        return image
    scale = (REF_MAX_PIXELS / (w * h)) ** 0.5
    return image.resize(
        (max(32, round(w * scale)), max(32, round(h * scale))), Image.Resampling.LANCZOS
    )

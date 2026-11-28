"""PAN 2 runner: text- and image-to-video (design §4.3).

diffusers runs PAN 2 as a modular pipeline (`PAN2Blocks`). Its components load from the Drive
folder's subfolders: the int8 Qwen3.5 text encoder, the int8 transformer and the bf16 Wan 2.2
VAE. The prompt is first written into PAN 2's structured caption by Qwen3.5-9B (the spec's
`upsampler`, int8 with its vision tower in bf16) with IFM's instructions (`pan2_prompt.py`),
once per job with its first seed; it sees the first frame in `i2v`. The caption is returned
with each clip.

PAN 2's guardrail (Qwen3Guard on the prompt, a frame classifier on the video) is a separate
package that is never installed: no `safety_checker` component is loaded, and the pipeline's
checks are switched off with `disable_safety_checker()`.

The transformer's float32 timestep modulation (17.6 GB) stays on the CPU and is tabulated at
each job's timesteps (`modulation.py`), so the int8 transformer takes about 25 GB of the GPU.
The models are then about 48 GB with the rewriter. Video activations are large (a 20 s clip is
about 100k tokens), so unless the models leave a third of the card free (an 80 GB card) they're
chained through offload hooks and come to the GPU one at a time, the rewriter first.
"""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import cpu_offload_with_hook
from accelerate.hooks import remove_hook_from_module
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, PAN2Transformer3DModel
from diffusers.modular_pipelines import PAN2Blocks
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2Tokenizer,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextModel,
)

from degas_worker.families import pan2_prompt
from degas_worker.families.base import Output, RunContext
from degas_worker.families.klein import _open
from degas_worker.families.offload import module_bytes
from degas_worker.families.pan2 import modulation
from degas_worker.families.runtime import free_gpu_memory, scheduler_progress, seeded
from degas_worker.spec import Spec
from degas_worker.video import encode_mp4

log = logging.getLogger(__name__)

# The order the pipeline's models run in, for offloading one at a time.
MODELS = ("text_encoder", "transformer", "vae")
# Keep every model on the GPU only when together they take at most this share of it.
RESIDENT_SHARE = 0.65
# The caption's soft limit is 1,480 tokens, and escaping it inside `refined_prompt` adds some.
REWRITER_MAX_TOKENS = 3072
# The longest side of the first frame the rewriter sees.
REWRITER_IMAGE_SIDE = 1024


class Pan2Runner:
    def __init__(self) -> None:
        self.pipe: Any = None
        self.model_path: Path | None = None
        self.scheduler_config: Any = None
        self.rewriter: Any = None
        self.processor: Any = None
        self.rewriter_path: Path | None = None
        # Whether the models don't all fit on the GPU, and so are chained through offload hooks.
        self.offloaded = False
        self.hooks: list[Any] = []

    def run(self, spec: Spec, seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        mode = spec.get("mode")
        if mode not in ("t2v", "i2v"):
            raise ValueError(f"PAN 2 can't do {mode!r}")
        model = spec["model"]
        path = ctx.fetch_asset(model["path"], model.get("size"))
        upsampler = spec.get("upsampler")
        rewriter_path = (
            ctx.fetch_asset(upsampler["path"], upsampler.get("size")) if upsampler else None
        )
        inputs = spec.get("inputs") or {}
        image = _open(ctx.blob(inputs["source"])) if mode == "i2v" else None
        ctx.check_cancelled()
        ctx.progress(0, "load", 0, 1)
        self._load(path, rewriter_path)
        # A job that stopped mid-pipeline (cancelled, or out of memory) left its model on the
        # GPU, and the first hook in the chain wouldn't send it back.
        self._offload_all()
        ctx.progress(0, "load", 1, 1)

        params = spec["params"]
        num_frames = int(params["num_frames"])
        fps = float(params["fps"])
        steps = int(params["steps"])
        prompt: str = params["prompt"]
        caption: str | None = None
        if rewriter_path is not None:
            ctx.progress(0, "upsample", 0, 1)
            caption = self._rewrite(
                prompt, pan2_prompt.duration_sec(num_frames, fps), image, seeds[0]
            )
            ctx.progress(0, "upsample", 1, 1)
            ctx.check_cancelled()

        pipe = self.pipe
        shift = float(params["shift"])
        pipe.update_components(
            guider=pipe.guider.new(guidance_scale=float(params["cfg"])),
            scheduler=FlowMatchEulerDiscreteScheduler.from_config(
                self.scheduler_config, shift=shift
            ),
        )
        schedule = FlowMatchEulerDiscreteScheduler.from_config(self.scheduler_config, shift=shift)
        modulation.prepare(pipe.transformer, modulation.job_timesteps(schedule, steps))
        kwargs: dict[str, Any] = {
            "prompt": prompt if caption is None else caption,
            "width": int(params["width"]),
            "height": int(params["height"]),
            "num_frames": num_frames,
            "fps": fps,
            "num_inference_steps": steps,
            "output_type": "np",
        }
        if image is not None:
            kwargs["image"] = image
        try:
            for item, seed in enumerate(seeds):
                ctx.check_cancelled()
                ctx.progress(item, "denoise", 0, steps)
                with scheduler_progress(pipe.scheduler, ctx, item, steps):
                    video = pipe(**kwargs, generator=seeded(seed), output="videos")[0]
                ctx.progress(item, "encode", steps, steps)
                pixels = (np.clip(np.asarray(video), 0, 1) * 255).round().astype(np.uint8)
                data = encode_mp4(
                    (frame.tobytes() for frame in pixels), pixels.shape[2], pixels.shape[1], fps
                )
                yield Output(
                    item=item,
                    seed=seed,
                    data=data,
                    media_type="video/mp4",
                    ext="mp4",
                    caption=caption,
                )
        except Exception:
            # An out of memory would leave the model that was running on the GPU.
            self._offload_all()
            raise

    def _rewrite(self, prompt: str, duration: float, image: Image.Image | None, seed: int) -> str:
        """PAN 2's caption of the request. Raises if the rewriter's answer isn't one: PAN 2
        draws noise from the prompt as written."""
        if self.offloaded:
            # Make room: the pipeline's models go back to the CPU. The rewriter goes back when
            # the text encoder, next in the hook chain, runs.
            self._offload_all()
            self.rewriter.to("cuda")
        if image is not None:
            image = image.copy()
            image.thumbnail((REWRITER_IMAGE_SIDE, REWRITER_IMAGE_SIDE))
        text = self.processor.apply_chat_template(
            pan2_prompt.messages(prompt, duration, image),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        batch = self.processor(
            text=[text],
            images=[image] if image is not None else None,
            return_tensors="pt",
        ).to(self.rewriter.device)
        tokenizer = self.processor.tokenizer
        torch.manual_seed(seed)
        with torch.inference_mode():
            ids = self.rewriter.generate(
                **batch,
                max_new_tokens=REWRITER_MAX_TOKENS,
                do_sample=True,
                temperature=pan2_prompt.TEMPERATURE,
                top_p=pan2_prompt.TOP_P,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        answer: str = tokenizer.decode(
            ids[0, batch["input_ids"].shape[-1] :], skip_special_tokens=True
        )
        try:
            return pan2_prompt.parse_caption(answer)
        except ValueError as e:
            log.warning(
                "No caption from %s (%s): %r…%r", self.rewriter_path, e, answer[:200], answer[-200:]
            )
            raise RuntimeError(f"The prompt rewriter wrote no PAN 2 caption: {e}") from e

    def _load(self, path: Path, rewriter_path: Path | None) -> None:
        if self.pipe is not None and self.model_path != path:
            self.unload()
        changed = False
        if self.pipe is None:
            transformer = PAN2Transformer3DModel.from_pretrained(
                path / "transformer", torch_dtype=torch.bfloat16, local_files_only=True
            )
            # Its float32 timestep modulation stays on the CPU, tabulated per job.
            modulation.install(transformer)
            pipe = PAN2Blocks().init_pipeline()
            pipe.update_components(
                text_encoder=Qwen3_5TextModel.from_pretrained(
                    path / "text_encoder", dtype=torch.bfloat16, local_files_only=True
                ),
                transformer=transformer,
                vae=AutoencoderKLWan.from_pretrained(
                    path / "vae", torch_dtype=torch.bfloat16, local_files_only=True
                ),
                tokenizer=Qwen2Tokenizer.from_pretrained(path / "tokenizer"),
                scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(path / "scheduler"),
            )
            # No guardrail: PAN2SafetyChecker is never created, and its checks are off.
            pipe.disable_safety_checker()
            if pipe.requires_safety_checker:
                raise RuntimeError("PAN 2's safety checker is still enabled")
            # Long clips' decodes otherwise peak well above the denoiser.
            pipe.vae.enable_tiling()
            pipe.set_progress_bar_config(disable=True)
            self.pipe = pipe
            self.model_path = path
            self.scheduler_config = pipe.scheduler.config
            changed = True
        if rewriter_path is not None and self.rewriter_path != rewriter_path:
            self._unhook()
            self.rewriter = None
            free_gpu_memory()
            self.rewriter = Qwen3_5ForConditionalGeneration.from_pretrained(
                rewriter_path, dtype=torch.bfloat16, local_files_only=True
            ).eval()
            self.processor = AutoProcessor.from_pretrained(rewriter_path, local_files_only=True)
            self.rewriter_path = rewriter_path
            changed = True
        if changed:
            self._place()

    def _models(self) -> list[torch.nn.Module]:
        """The loaded models in the order they run: the rewriter first, if loaded."""
        models = [getattr(self.pipe, name) for name in MODELS]
        return [self.rewriter, *models] if self.rewriter is not None else models

    def _place(self) -> None:
        """Put every model on the GPU if they fit with room for a long clip's activations, or
        else chain offload hooks through them, so each comes in when it runs and sends the one
        before it back to the CPU."""
        self._unhook()
        _free, total = torch.cuda.mem_get_info()
        models = self._models()
        self.offloaded = sum(module_bytes(m) for m in models) > total * RESIDENT_SHARE
        for m in models:
            m.to("cpu" if self.offloaded else "cuda")
        free_gpu_memory()
        if not self.offloaded:
            return
        hook = None
        for m in models:
            _, hook = cpu_offload_with_hook(m, "cuda", prev_module_hook=hook)
            self.hooks.append(hook)
        _offload_after_encode(self.pipe.vae)

    def _offload_all(self) -> None:
        for hook in self.hooks:
            hook.offload()

    def _unhook(self) -> None:
        """Take the offload hooks off, with every model on the CPU, until `_place`."""
        if not self.hooks:
            return
        self._offload_all()
        for m in self._models():
            remove_hook_from_module(m, recurse=True)
        vae = self.pipe.vae
        if "encode" in vars(vae):
            del vae.encode  # back to the class's method
        self.hooks = []

    def unload(self) -> None:
        if self.pipe is None:
            return
        self._unhook()
        self.pipe = None
        self.model_path = None
        self.scheduler_config = None
        self.rewriter = None
        self.processor = None
        self.rewriter_path = None
        self.offloaded = False
        free_gpu_memory()


def _offload_after_encode(vae: Any) -> None:
    """Move an offloaded VAE back to the CPU after each encode.

    `i2v` encodes its first frame after the text encoder, but the hook chain puts the VAE after
    the transformer, so nothing would move it off before the denoise.
    """
    encode = vae.encode

    def offloading(*args: Any, **kwargs: Any) -> Any:
        try:
            return encode(*args, **kwargs)
        finally:
            vae.to("cpu")

    vae.encode = offloading

"""PAN 2 descriptor: text- and image-to-video (design §4.3).

IFM's PAN 2 world model: a 29B MMDiT that reads a Qwen3.5-9B encoding of a structured JSON
"world-state caption" and draws up to 20 s of video through the Wan 2.2 VAE (10 s here, which
fits on a 40 GB card). The bf16 release is 86 GB, so Degas runs its own int8 folder
(`models/pan2/PAN2-int8/`, 52 GB), made once by `degas_worker.families.pan2.convert`. By default
the prompt is first written into PAN 2's caption by Qwen3.5-9B with IFM's rewriter instructions
(`upsamplers/pan2/`), seeing the first frame in `i2v`; the caption is kept with the result. PAN
2's guardrail (its prompt and video checks) is never loaded and is switched off in the pipeline.
"""

from typing import Any

from degas.families.base import (
    JsonSchema,
    LoraFormat,
    MediaKind,
    SizeConstraints,
    SpecError,
    Variant,
    find_variant,
)
from degas.families.schema import params_schema, seed_prop, size_props, steps_prop
from degas.families.validation import snap_size, validate_inputs, validate_model, validate_params
from degas_worker.families.pan2_prompt import parse_caption
from degas_worker.spec import Spec

VARIANT = "int8"
# Qwen3.5-9B in int8, with its vision tower in bf16: IFM's rewriter model.
UPSAMPLER = "upsamplers/pan2/Qwen3.5-9B-int8"

# The VAE shrinks 16x and the transformer packs 2x2 patches, so sizes are multiples of 32.
# PAN 2 was trained at 1248x704; the smaller sizes are for quicker drafts.
SIZE = SizeConstraints(
    multiple_of=32,
    min_pixels=512 * 512,
    max_pixels=1248 * 704,
    presets=((1248, 704), (704, 1248), (960, 544), (544, 960)),
)
PROMPT_HINT = (
    "Describe the scene and what happens in it. With Upsample prompt off, paste a PAN 2 JSON "
    "caption instead."
)


class Pan2:
    id = "pan2"
    label = "PAN 2"
    media: MediaKind = "video"
    lora_format: LoraFormat = "single"
    supports_control = False
    supports_image_prompts = False
    image_prompt_options = None
    # About 42 GB in int8, run one model at a time on a 40 GB card: an L4 has too little RAM.
    variants: tuple[Variant, ...] = (
        Variant(id=VARIANT, label="PAN 2", min_gpu="A100", modes=("t2v", "i2v")),
    )

    def size_constraints(self, variant: str) -> SizeConstraints:
        return SIZE

    def param_schema(self, variant: str, mode: str) -> JsonSchema:
        find_variant(self, variant, mode)
        props: dict[str, JsonSchema] = {
            "prompt": {
                "type": "string",
                "title": "Prompt",
                "description": PROMPT_HINT,
                "minLength": 1,
                "x-widget": "prompt",
            },
            **size_props((1248, 704), minimum=512, maximum=1248, multiple_of=32),
            "num_frames": {
                "type": "integer",
                "title": "Frames",
                "default": 121,
                "minimum": 17,
                "maximum": 241,  # 10 s at 24 fps peaked at 37 GB on an A100 40 GB
                "x-step": 4,  # the VAE packs 4 frames per latent: counts are 4k + 1
                "x-widget": "slider",
            },
            "fps": {
                "type": "integer",
                "title": "Frame rate",
                "default": 24,
                "minimum": 8,
                "maximum": 30,
                "x-widget": "slider",
            },
            "steps": steps_prop(50, 80),
            "cfg": {
                "type": "number",
                "title": "CFG",
                "default": 2.5,
                "minimum": 1,
                "maximum": 8,
                "multipleOf": 0.5,
                "x-widget": "slider",
            },
            "shift": {
                "type": "number",
                "title": "Shift",
                "description": "Higher spends more of the steps on the overall layout and motion.",
                "default": 9.0,
                "minimum": 1,
                "maximum": 16,
                "multipleOf": 0.5,
                "x-widget": "slider",
                "x-advanced": True,
            },
            "upsample": {
                "type": "boolean",
                "title": "Upsample prompt",
                "description": "Qwen3.5 writes the structured caption PAN 2 was trained on first, "
                "seeing the first frame in image-to-video. Off takes a PAN 2 JSON caption as "
                "written: PAN 2 draws noise from plain text.",
                "default": True,
            },
            "seed": seed_prop(),
        }
        return params_schema(props)

    def extend_variant(self, variant: str) -> str | None:
        return VARIANT  # continued from the last frame in i2v

    def validate(self, spec: dict[str, Any]) -> Spec:
        variant = spec.get("variant", VARIANT)
        mode = spec.get("mode", "t2v")
        v = find_variant(self, variant, mode)
        model = validate_model(spec.get("model"), v)
        params = validate_params(self.param_schema(variant, mode), spec.get("params") or {})
        snap_size(params, SIZE, self.label)
        params["num_frames"] = (params["num_frames"] - 1) // 4 * 4 + 1
        if spec.get("control"):
            raise SpecError(f"{self.label} doesn't take control units")
        if spec.get("loras"):
            raise SpecError(f"{self.label} doesn't take LoRAs")
        out: Spec = {
            "family": self.id,
            "variant": variant,
            "mode": mode,
            "model": model,
            "loras": [],
            "params": params,
            "inputs": validate_inputs(spec.get("inputs"), mode),
            "control": [],
        }
        if params["upsample"]:
            out["upsampler"] = {"path": UPSAMPLER, "size": None}
        else:
            # PAN 2 only knows its structured captions: from a plain sentence it draws noise.
            try:
                params["prompt"] = parse_caption(params["prompt"])
            except ValueError as e:
                # Say what's wrong with something caption-like; plain text just needs the switch.
                why = f": {e}" if "{" in params["prompt"] else ""
                raise SpecError(
                    f"With Upsample prompt off, {self.label} needs a JSON caption "
                    f"(turn Upsample prompt on for plain text){why}"
                ) from e
        return out

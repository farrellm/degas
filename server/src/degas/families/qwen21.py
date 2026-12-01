"""Qwen-Image 2.1 descriptor: text-to-image and editing from up to 10 images (design §4.3).

A model is the official diffusers folder, or a single-file transformer (a fine-tune such as
ChatR Labs' Uncensored Omni) beside it in `models/qwen21/`, whose text encoder, VAE and configs
come from the official folder, named as the job's `config`.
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
from degas.families.schema import (
    choice_prop,
    flow_sampler_prop,
    negative_prompt_prop,
    params_schema,
    prompt_prop,
    seed_prop,
    size_props,
    steps_prop,
)
from degas.families.validation import (
    snap_size,
    validate_inputs,
    validate_model,
    validate_params,
    validate_refs,
    validate_single_loras,
)
from degas_worker.spec import Spec

MODELS = "models/qwen21"
# The official folder: the rest of a single-file transformer's pipeline.
BASE = f"{MODELS}/Qwen-Image-2.1"
SINGLE_FILE = ".safetensors"
MAX_LORAS = 8
# The model takes up to 10 condition images: the source and 9 references.
MAX_REFS = 9

# Keep in sync with the worker runner (degas_worker/families/qwen21.py).
# Turbo is Default without the terminal shift (the last sigma stays near 0, not 0.02), which
# few-step LoRAs such as ChatR Labs' Omni Turbo are trained for.
SCHEDULES = {"default": "Default", "beta": "Beta", "turbo": "Turbo"}
# The system prompts the text encoder rewrites the prompt with (degas_worker/.../qwen21_prompt.py).
UPSAMPLE_STYLES = {"kokon": "Kokon", "degas": "Degas"}
# Qwen3-VL 8B Heretic (DreamFast/Qwen3-VL-8B-Heretic-1.3.0, a transformers folder): the text
# encoder's base model with its refusals ablated, which *Uncensored upsampler* writes with.
# Fibo 2.0's AusBoss style uses it too.
HERETIC_UPSAMPLER = "upsamplers/qwen21/Qwen3-VL-8B-Heretic"

# Qwen's 2K table, then the same shapes at about 1 megapixel. The VAE shrinks 16x and the
# transformer doesn't patch, but the pipeline rounds sizes down to 32.
PRESETS = (
    (2048, 2048),
    (1792, 2400),
    (2400, 1792),
    (1696, 2528),
    (2528, 1696),
    (1536, 2752),
    (2752, 1536),
    (1024, 1024),
    (864, 1152),
    (1152, 864),
    (832, 1248),
    (1248, 832),
    (768, 1376),
    (1376, 768),
)
SIZE = SizeConstraints(
    multiple_of=32, min_pixels=512 * 512, max_pixels=2400 * 1792, presets=PRESETS
)


class Qwen21:
    id = "qwen21"
    label = "Qwen-Image 2.1"
    media: MediaKind = "image"
    lora_format: LoraFormat = "single"
    supports_control = False
    supports_image_prompts = False
    image_prompt_options = None
    variants: tuple[Variant, ...] = (
        Variant(
            id="base",
            label="Qwen-Image 2.1",
            min_gpu="L4",
            modes=("t2i", "edit", "inpaint"),
            max_refs=MAX_REFS,
        ),
    )

    def size_constraints(self, variant: str) -> SizeConstraints:
        return SIZE

    def param_schema(self, variant: str, mode: str) -> JsonSchema:
        find_variant(self, variant, mode)
        props: dict[str, JsonSchema] = {
            "prompt": prompt_prop(),
            "negative_prompt": negative_prompt_prop("Used when CFG is above 1."),
            **size_props((2048, 2048), minimum=512, maximum=2752, multiple_of=32),
            "steps": steps_prop(40, 80),
            "cfg": {
                "type": "number",
                "title": "CFG",
                "description": "Above 1 uses the negative prompt and takes twice as long.",
                "default": 1.0,
                "minimum": 1,
                # Fine-tunes such as Uncensored Omni ask for 5.
                "maximum": 6,
                "multipleOf": 0.5,
                "x-widget": "slider",
            },
            "upsample": {
                "type": "boolean",
                "title": "Upsample prompt",
                "description": "Qwen's text encoder first expands the prompt into a full "
                "description (for an edit, a precise instruction, from what it sees in the "
                "images). Off sends the prompt as written.",
                "default": False,
            },
            "upsample_style": choice_prop(
                "Upsample style",
                UPSAMPLE_STYLES,
                "kokon",
                description="Whose instructions the encoder rewrites the prompt by.",
                advanced=True,
            ),
            "uncensored": {
                "type": "boolean",
                "title": "Uncensored upsampler",
                "description": "Qwen3-VL 8B Heretic, with its refusals taken out, rewrites the "
                "prompt instead of the text encoder. It's loaded beside the model.",
                "default": False,
                "x-advanced": True,
            },
            "seed": seed_prop(),
            "sampler": flow_sampler_prop(),
            "schedule": choice_prop(
                "Schedule",
                SCHEDULES,
                "default",
                description="Turbo is for few-step LoRAs (Omni Turbo: 4 steps, CFG 1).",
                advanced=True,
            ),
            "degrid": {
                "type": "boolean",
                "title": "Remove VAE grid",
                "description": "Filters out the faint 2 px lattice the VAE leaves.",
                "default": True,
                "x-advanced": True,
            },
        }
        if mode == "inpaint":
            # The encoder wouldn't see the mask.
            del props["upsample"], props["upsample_style"], props["uncensored"]
            props["mask_blur"] = {
                "type": "integer",
                "title": "Mask blur",
                "default": 8,
                "minimum": 0,
                "maximum": 64,
                "x-widget": "slider",
                "x-advanced": True,
            }
        return params_schema(props)

    def extend_variant(self, variant: str) -> str | None:
        return None  # images

    def validate(self, spec: dict[str, Any]) -> Spec:
        variant = spec.get("variant", "base")
        mode = spec.get("mode", "t2i")
        v = find_variant(self, variant, mode)
        model = validate_model(spec.get("model"), v)
        params = validate_params(self.param_schema(variant, mode), spec.get("params") or {})
        snap_size(params, SIZE, self.label)
        if spec.get("control"):
            raise SpecError(f"{self.label} doesn't take control units")
        raw = spec.get("inputs")
        inputs = validate_inputs(raw, mode)
        if mode != "t2i":
            refs = validate_refs((raw or {}).get("refs"), MAX_REFS)
            if refs:
                inputs["refs"] = refs
        out: Spec = {
            "family": self.id,
            "variant": variant,
            "mode": mode,
            "model": model,
            "loras": validate_single_loras(spec.get("loras"), MAX_LORAS),
            "params": params,
            "inputs": inputs,
            "control": [],
        }
        if model["path"].lower().endswith(SINGLE_FILE):
            out["config"] = {"path": BASE, "size": None}
        if params.get("upsample") and params.get("uncensored"):
            out["upsampler"] = {"path": HERETIC_UPSAMPLER, "size": None}
        return out

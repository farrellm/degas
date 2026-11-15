"""MiniMax-H3-Image descriptor: text-to-image, and editing from up to 16 images (design §4.3).

MiniMax's 33B single-stream DiT on a Qwen3-VL 32B conditioner, distilled to 6 fixed steps with
no CFG, generating at 4 to 16 megapixels. The bf16 release is 131 GB, so Degas runs its own
int8 folder (`models/minimax/MiniMax-H3-Image-int8/`, 51 GB), made once by
`degas_worker.families.minimax.convert`. The prompt names the images in order as
`<Picture 1>`, `<Picture 2>` and so on: the source first, then the references.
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
from degas.families.schema import params_schema, seed_prop, size_props
from degas.families.validation import (
    snap_size,
    validate_inputs,
    validate_model,
    validate_params,
    validate_refs,
)
from degas_worker.spec import Spec

# The model reads up to 16 images: the source and 15 references.
MAX_REFS = 15
# The pipeline keeps each image at its own size, scaled only when its short edge is outside
# 1024 to 2048 px; the runner first scales anything bigger than this down to it.
REF_MAX_PIXELS = 2048 * 2048

# The VAE shrinks 16x and the transformer packs 2x2 patches, so sizes are multiples of 32.
# Anything under 4 megapixels is generated at 4 and scaled back, so it costs as much as 2048².
# 2K at the usual aspects, then MiniMax's recommended 16-megapixel sizes.
PRESETS = (
    (2048, 2048),
    (2368, 1760),
    (1760, 2368),
    (2496, 1664),
    (1664, 2496),
    (2720, 1536),
    (1536, 2720),
    (4096, 4096),
    (4736, 3552),
    (3552, 4736),
    (5024, 3360),
    (3360, 5024),
    (5472, 3072),
    (3072, 5472),
    (6272, 2688),
)
MAX_SIDE = 6272
SIZE = SizeConstraints(
    multiple_of=32, min_pixels=1024 * 1024, max_pixels=5024 * 3360, presets=PRESETS
)
PROMPT_HINT = (
    "Describe the whole picture in detail. In an edit, name the images as <Picture 1> (the "
    "source), <Picture 2> and so on, say what to keep, then what to change."
)


class MiniMax:
    id = "minimax"
    label = "MiniMax H3 Image"
    media: MediaKind = "image"
    lora_format: LoraFormat = "single"
    supports_control = False
    supports_image_prompts = False
    image_prompt_options = None
    # 51 GB in int8, run one model at a time: an L4 has too little RAM and GPU for it.
    variants: tuple[Variant, ...] = (
        Variant(
            id="int8",
            label="MiniMax-H3-Image",
            min_gpu="A100",
            modes=("t2i", "edit"),
            max_refs=MAX_REFS,
            ref_max_pixels=REF_MAX_PIXELS,
        ),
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
            **size_props((2048, 2048), minimum=1024, maximum=MAX_SIDE, multiple_of=32),
            "seed": seed_prop(),
        }
        return params_schema(props)

    def extend_variant(self, variant: str) -> str | None:
        return None  # images

    def validate(self, spec: dict[str, Any]) -> Spec:
        variant = spec.get("variant", "int8")
        mode = spec.get("mode", "t2i")
        v = find_variant(self, variant, mode)
        model = validate_model(spec.get("model"), v)
        params = validate_params(self.param_schema(variant, mode), spec.get("params") or {})
        snap_size(params, SIZE, self.label)
        if spec.get("control"):
            raise SpecError(f"{self.label} doesn't take control units")
        if spec.get("loras"):
            raise SpecError(f"{self.label} doesn't take LoRAs")
        raw = spec.get("inputs")
        inputs = validate_inputs(raw, mode)
        if mode != "t2i":
            refs = validate_refs((raw or {}).get("refs"), MAX_REFS)
            if refs:
                inputs["refs"] = refs
        return {
            "family": self.id,
            "variant": variant,
            "mode": mode,
            "model": model,
            "loras": [],
            "params": params,
            "inputs": inputs,
            "control": [],
        }

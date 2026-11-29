"""LoRA bookkeeping shared by runners: which adapters to load, drop and weight.

Kept free of torch and diffusers so it can be tested without a GPU.
"""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

from degas_worker.spec import Lora, PairedLora, Spec


def single_loras(spec: Spec) -> list[Lora]:
    """A spec's LoRAs, for a family whose LoRAs are single files."""
    return cast("list[Lora]", spec.get("loras") or [])


def expert_loras(spec: Spec) -> list[tuple[Lora, str]]:
    """Wan 2.2: each LoRA file with the component it goes into.

    An A14B pair has a file for each expert (`transformer` denoises at high noise,
    `transformer_2` at low); a single file goes into `transformer`.
    """
    files: list[tuple[Lora, str]] = []
    for lora in spec.get("loras") or []:
        if "high" in lora or "low" in lora:
            pair = cast("PairedLora", lora)
            halves = ((pair.get("high"), "transformer"), (pair.get("low"), "transformer_2"))
            files += [(part, component) for part, component in halves if part]
        else:
            files.append((cast("Lora", lora), "transformer"))
    return files


def adapter_name(path: str) -> str:
    """A stable PEFT adapter name for a LoRA file (no dots, which PEFT treats as nesting)."""
    return "lora_" + hashlib.sha1(path.encode(), usedforsecurity=False).hexdigest()[:12]


@dataclass(frozen=True)
class LoraPlan:
    remove: list[str]  # adapter names to delete
    add: list[tuple[str, str]]  # (asset path, adapter name) to load
    names: list[str]  # adapters to activate, in request order
    weights: list[float]


def plan_loras(applied: dict[str, str], requested: list[tuple[str, float]]) -> LoraPlan:
    """Diff the adapters currently loaded (path → name) against the requested (path, weight)."""
    wanted = {path for path, _ in requested}
    remove = [name for path, name in applied.items() if path not in wanted]
    add = [(path, adapter_name(path)) for path, _ in requested if path not in applied]
    names = [applied.get(path) or adapter_name(path) for path, _ in requested]
    return LoraPlan(remove, add, names, [weight for _, weight in requested])


def strip_text_model(keys: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Map `<prefix>.text_model.X` LoRA keys to `<prefix>.X`.

    transformers 5 flattened `CLIPTextModel` (its layers are `encoder.…`, no `text_model.`
    wrapper), but diffusers still converts kohya `lora_te1_*` keys to `text_encoder.text_model.…`,
    so no key matches and PEFT fails with "list index out of range".
    `CLIPTextModelWithProjection` kept the wrapper, so this is only for encoders that lack it.
    """
    old = f"{prefix}.text_model."
    return {
        f"{prefix}.{k.removeprefix(old)}" if k.startswith(old) else k: v for k, v in keys.items()
    }


def fold_alphas(state: dict[str, Any]) -> dict[str, Any]:
    """Fold each `<module>.alpha` into its `<module>.lora_A.weight` (scaled by alpha / rank)
    and drop it.

    Kohya-style files carry an alpha per module. Some diffusers loaders (LTX-2's) only rename
    keys, so the alphas fail their "every key contains `lora`" check and nothing loads.
    """
    out = dict(state)
    for key in [k for k in out if k.endswith(".alpha")]:
        down = key.removesuffix("alpha") + "lora_A.weight"
        if down in out:
            out[down] = out[down] * (float(out.pop(key)) / out[down].shape[0])
    return out


def diffs_as_loras(state: dict[str, Any], eye: Callable[[int, Any], Any]) -> dict[str, Any]:
    """Turn each `<module>.diff` (a weight difference, ComfyUI's format) into an exact LoRA.

    A difference D (out x in) is `lora_B @ lora_A` with D on one side and the identity on the
    other, at rank min(out, in), so it loads as an ordinary adapter and its weight scales D.
    `eye(n, like)` makes an n x n identity like the tensor `like`. Other diffs (biases, 1-d) are
    left for the loader to refuse.
    """
    out = dict(state)
    for key in [k for k in out if k.endswith(".diff") and len(out[k].shape) == 2]:
        diff = out.pop(key)
        rows, cols = diff.shape
        stem = key.removesuffix("diff")
        if rows <= cols:
            out[stem + "lora_A.weight"], out[stem + "lora_B.weight"] = diff, eye(rows, diff)
        else:
            out[stem + "lora_A.weight"], out[stem + "lora_B.weight"] = eye(cols, diff), diff
    return out


def peft_lora_names(state: dict[str, Any]) -> dict[str, Any]:
    """Rename kohya's `lora_down`/`lora_up` matrices to PEFT's `lora_A`/`lora_B`.

    Some diffusers loaders (LTX-2's) leave them as they are, and PEFT then matches no module.
    """
    return {
        key.replace(".lora_down.", ".lora_A.").replace(".lora_up.", ".lora_B."): value
        for key, value in state.items()
    }


def qwen21_lora_state(state: dict[str, Any]) -> dict[str, Any]:
    """A Qwen-Image 2.1 LoRA's tensors under names diffusers' loader takes, all of them under
    `diffusion_model.`.

    Two kinds of file load wrongly as they are:

    - Keys under `transformer.` with `.alpha` tensors: the alphas send the file through the
      loader's conversion, which puts a second `transformer.` on and then matches no module.
      It also drops the alphas of `lora_A`/`lora_B` keys, so they are folded in here.
    - The original checkpoint's fused `img_mlp.gate_up`, which the diffusers model has as
      `gate_layer` (its first half of the output rows) and `proj` (the second half): the loader
      skips those keys. Both get the LoRA's down matrix and their half of its up matrix.
    """
    out: dict[str, Any] = {}
    for name, value in state.items():
        prefix = next((p for p in ("transformer.", "diffusion_model.") if name.startswith(p)), "")
        out[name.removeprefix(prefix)] = value
    out = fold_alphas(out)
    for key in [k for k in out if ".gate_up." in k]:
        module, rest = key.split(".gate_up.", 1)
        value = out.pop(key)
        halves = (value, value)
        if rest in ("lora_B.weight", "lora_up.weight"):
            half = value.shape[0] // 2
            halves = (value[:half], value[half:])
        out[f"{module}.gate_layer.{rest}"], out[f"{module}.proj.{rest}"] = halves
    return {f"diffusion_model.{key}": value for key, value in out.items()}


# Fibo 2.0's FFN width in diffusers (`(dim * 8 // 3) // 64 * 64` for dim 3584). ComfyUI's
# layout pads it to 9728 with zeros.
FIBO2_FFN_HIDDEN = 9536

# Fibo 2.0 modules that ComfyUI's layout fuses: each fused module's diffusers parts, in the
# order its output rows hold them.
_FIBO2_FUSED = {
    "attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v"),
    "cross_attention.to_kv": ("cross_attention.to_k", "cross_attention.to_v"),
    "self_attention.to_kv": ("self_attention.to_k", "self_attention.to_v"),
}
_FIBO2_RENAMED = {
    "attention.out": "attention.to_out.0",
    "cross_attention.to_out": "cross_attention.to_out.0",
    "self_attention.to_out": "self_attention.to_out.0",
}


def fibo2_lora_state(state: dict[str, Any], hidden: int = FIBO2_FFN_HIDDEN) -> dict[str, Any]:
    """A Fibo 2.0 LoRA's tensors under the diffusers transformer's module names, unprefixed
    (for `load_lora_adapter(..., prefix=None)`).

    Files trained on ComfyUI's layout (Comfy-Org/Fibo-2.0; AcademiaSD's LoRAlab) fuse some of
    the diffusers model's linears and differ in other ways:

    - `attention.qkv` is `to_q`, `to_k`, `to_v`, and `to_kv` is `to_k`, `to_v`, stacked by
      output rows. Each part gets the LoRA's whole down matrix and its block of up rows, which
      is exact whatever the up matrix's structure.
    - `w13` is `w1` then `w3`, each padded from `hidden` to half the fused rows with zero
      weights. The padded rows are dropped, and so are the matching input columns of `w2`'s
      down matrix: their units have zero weights in the base model.
    - `attention.out` and `to_out` are `to_out.0`.

    Files already in diffusers' names pass through. Alphas are folded in, and kohya's
    `lora_down`/`lora_up` are renamed.
    """
    out: dict[str, Any] = {}
    for name, value in state.items():
        prefix = next((p for p in ("transformer.", "diffusion_model.") if name.startswith(p)), "")
        out[name.removeprefix(prefix)] = value
    out = fold_alphas(peft_lora_names(out))
    for key in list(out):
        module, sep, rest = key.rpartition(".lora_")
        if not sep:
            continue
        rest = "lora_" + rest
        is_up = rest.startswith("lora_B.")
        fused = next((f for f in _FIBO2_FUSED if module.endswith("." + f)), None)
        renamed = next((r for r in _FIBO2_RENAMED if module.endswith("." + r)), None)
        if fused is not None:
            stem = module.removesuffix(fused)
            parts = _FIBO2_FUSED[fused]
            value = out.pop(key)
            size = value.shape[0] // len(parts)
            for i, part in enumerate(parts):
                out[f"{stem}{part}.{rest}"] = value[i * size : (i + 1) * size] if is_up else value
        elif renamed is not None:
            out[f"{module.removesuffix(renamed)}{_FIBO2_RENAMED[renamed]}.{rest}"] = out.pop(key)
        elif module.endswith(".w13"):
            stem = module.removesuffix("w13")
            value = out.pop(key)
            padded = value.shape[0] // 2
            w1, w3 = (value[:hidden], value[padded : padded + hidden]) if is_up else (value, value)
            out[f"{stem}w1.{rest}"], out[f"{stem}w3.{rest}"] = w1, w3
        elif module.endswith(".w2") and not is_up and _width(out[key]) > hidden:
            out[key] = out[key][:, :hidden]
    return out


def _width(value: Any) -> int:
    """A matrix's number of columns (0 for anything else)."""
    return int(value.shape[1]) if len(value.shape) == 2 else 0


def kohya_modules(
    keys: Iterable[str], prefix: str = "diffusion_model."
) -> dict[str, tuple[str, str, str | None]]:
    """Each module a kohya-style file adapts, with its down, up and (if any) alpha keys.

    For runners that apply a LoRA themselves, as forward hooks (MOSS-Image: its custom pipeline
    has no LoRA loader). Module names drop `prefix`.
    """
    names = set(keys)
    down_suffix = ".lora_down.weight"
    modules: dict[str, tuple[str, str, str | None]] = {}
    for down in sorted(k for k in names if k.endswith(down_suffix)):
        stem = down.removesuffix(down_suffix)
        up = f"{stem}.lora_up.weight"
        if up not in names:
            raise ValueError(f"{down} has no {up}")
        alpha = f"{stem}.alpha"
        modules[stem.removeprefix(prefix)] = (down, up, alpha if alpha in names else None)
    if not modules:
        raise ValueError("No kohya lora_down/lora_up weights")
    return modules

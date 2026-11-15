"""Build Degas's int8 MiniMax-H3-Image folder from the official bf16 repo (design §4.3, Phase 21).

Run once, on a Colab A100 (high-RAM) with the worker source on `PYTHONPATH`:

    python3 -m degas_worker.families.minimax.convert <step> [--work /content/mm]

Steps, in order (each is a fresh process, so a reload is always from disk):

- `download`: the diffusers-format parts of `MiniMaxAI/MiniMax-H3-Image` (131 GB) to `src/`.
- `reference`: bf16 images at fixed seeds, for comparison (needs an 80 GB card).
- `text-encoder`: Qwen3-VL cut to its first 51 decoder layers (the transformer reads
  `hidden_states[50]`, and diffusers wants more than 50), int8 weight-only, with the vision
  tower kept in bf16. Checks the cut, quantized encoder's `hidden_states[50]` against bf16.
- `transformer`: AdaLN projections tabulated (`table.py`), then int8 weight-only, with
  `context_embedder`, `token_refiner` and the output norm and heads kept unquantized.
- `assemble`: the VAE, tokenizer, processor and scheduler beside them in `out/`.
- `check`: the int8 folder's images at the reference's seeds, after a cpu → cuda → cpu round
  trip, and how far each is from its reference.

The result (`out/MiniMax-H3-Image-int8`, 51 GB) goes to Drive as
`models/minimax/MiniMax-H3-Image-int8/`.
"""

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch

REPO = "MiniMaxAI/MiniMax-H3-Image"
FOLDER = "MiniMax-H3-Image-int8"
TE_LAYERS = 51
# Unsloth measured quantizing these two as most of the int8 transformer's error.
TRANSFORMER_KEEP = ["context_embedder", "token_refiner", "norm_out", "proj_in", "pdd_proj_out"]
CASES: list[dict[str, Any]] = [
    {
        "name": "t2i",
        "prompt": (
            "An overhead photograph of a rustic farm-to-table spread on a weathered wooden table: "
            "a round loaf of sourdough on burlap, wedges of cheese on a dark board, a copper bowl "
            "of vegetables, vine tomatoes, olives and walnuts."
        ),
        "size": (2048, 2048),
        "seed": 42,
    },
    {
        "name": "edit",
        "prompt": (
            "Keep everything in <Picture 1> as it is, but remove the headphones and have the two "
            "hosts fist bump."
        ),
        "image": "examples/reference1.png",
        "size": (2048, 2048),
        "seed": 1234,
    },
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(work: Path) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot_download(
        REPO,
        local_dir=work / "src",
        allow_patterns=[
            "text_encoder/*",
            "transformer_diffusers/*",
            "vae_diffusers/*",
            "tokenizer/*",
            "processor/*",
            "scheduler/*",
            "modular_model_index.json",
            "LICENSE",
            "examples/reference1.png",
        ],
    )


def pipeline(text_encoder: Any, transformer: Any, root: Path, vae: str) -> Any:
    """The modular pipeline from loaded models and `root`'s small parts."""
    from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3Scheduler  # noqa: PLC0415
    from diffusers.modular_pipelines import MiniMaxH3ImageBlocks  # noqa: PLC0415
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor  # noqa: PLC0415

    pipe = MiniMaxH3ImageBlocks().init_pipeline()
    pipe.update_components(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=AutoencoderKLMiniMaxH3Image.from_pretrained(root / vae, torch_dtype=torch.float32),
        tokenizer=Qwen2TokenizerFast.from_pretrained(root / "tokenizer"),
        processor=Qwen3VLProcessor.from_pretrained(root / "processor"),
        scheduler=MiniMaxH3Scheduler.from_pretrained(root / "scheduler"),
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def render(pipe: Any, work: Path, tag: str) -> None:
    from PIL import Image  # noqa: PLC0415

    out = work / "images"
    out.mkdir(exist_ok=True)
    for case in CASES:
        kwargs: dict[str, Any] = {"prompt": case["prompt"]}
        if "image" in case:
            kwargs["image"] = Image.open(work / "src" / case["image"]).convert("RGB")
        w, h = case["size"]
        start = time.monotonic()
        image = pipe(
            **kwargs,
            width=w,
            height=h,
            generator=torch.Generator().manual_seed(case["seed"]),
            output="images",
        )[0]
        log(f"{tag} {case['name']}: {time.monotonic() - start:.0f} s")
        image.save(out / f"{case['name']}-{tag}.png")


def chain(pipe: Any) -> None:
    """Offload hooks through the models in the order they run, as the runner does on a card
    they don't all fit: each comes to the GPU when it runs and sends the one before it back."""
    from accelerate import cpu_offload_with_hook  # noqa: PLC0415

    hook = None
    for model in (pipe.text_encoder, pipe.transformer, pipe.vae):
        _, hook = cpu_offload_with_hook(model, "cuda", prev_module_hook=hook)


def reference(work: Path) -> None:
    """bf16 images. Each model (about 62 GB) fits an 80 GB card alone, not both together."""
    from diffusers import MiniMaxH3ImageTransformer2DModel  # noqa: PLC0415
    from transformers import Qwen3VLForConditionalGeneration  # noqa: PLC0415

    src = work / "src"
    te = Qwen3VLForConditionalGeneration.from_pretrained(src / "text_encoder", dtype=torch.bfloat16)
    tr = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        src / "transformer_diffusers", torch_dtype=torch.bfloat16
    )
    pipe = pipeline(te, tr, src, "vae_diffusers")
    chain(pipe)
    render(pipe, work, "bf16")
    log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def _hidden50(te: Any, processor: Any, text: str, device: str) -> torch.Tensor:
    ids = processor.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        out = te.model(input_ids=ids.to(device), output_hidden_states=True)
    return out.hidden_states[50].float().cpu()


def text_encoder(work: Path) -> None:
    from torchao.quantization import Int8WeightOnlyConfig  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        TorchAoConfig,
    )

    src = work / "src" / "text_encoder"
    dst = work / "out" / FOLDER / "text_encoder"
    processor = Qwen3VLProcessor.from_pretrained(work / "src" / "processor")
    probe = CASES[0]["prompt"]

    log("bf16 reference hidden state (CPU)")
    full = Qwen3VLForConditionalGeneration.from_pretrained(src, dtype=torch.bfloat16)
    want = _hidden50(full, processor, probe, "cpu")
    del full
    gc.collect()

    log("quantizing")
    config = AutoConfig.from_pretrained(src)
    config.text_config.num_hidden_layers = TE_LAYERS
    quant = TorchAoConfig(quant_type=Int8WeightOnlyConfig(), modules_to_not_convert=["visual"])
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        src, config=config, dtype=torch.bfloat16, quantization_config=quant, device_map="cuda"
    )
    got = _hidden50(te, processor, probe, "cuda")
    cos = torch.nn.functional.cosine_similarity(want.flatten(), got.flatten(), dim=0).item()
    rel = ((want - got).norm() / want.norm()).item()
    log(f"hidden_states[50]: cosine {cos:.5f}, relative error {rel:.4f}")
    te.save_pretrained(dst, safe_serialization=True)
    configs = ("chat_template.json", "preprocessor_config.json", "video_preprocessor_config.json")
    for name in configs:
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    log(f"saved {dst}")


def transformer(work: Path) -> None:
    from diffusers import MiniMaxH3ImageTransformer2DModel, TorchAoConfig  # noqa: PLC0415
    from torchao.quantization import Int8WeightOnlyConfig  # noqa: PLC0415

    from degas_worker.families.minimax.table import (  # noqa: PLC0415
        TABLE_ROWS,
        MiniMaxH3ImageTabledTransformer,
        tabulate,
    )

    src = work / "src" / "transformer_diffusers"
    tabled = work / "tabled"
    dst = work / "out" / FOLDER / "transformer"
    if not (tabled / "config.json").exists():
        log("tabulating (CPU)")
        stock = MiniMaxH3ImageTransformer2DModel.from_pretrained(src, torch_dtype=torch.bfloat16)
        tabulate(stock)
        stock.save_pretrained(tabled, safe_serialization=True, max_shard_size="5GB")
        del stock
        gc.collect()
        config = json.loads((tabled / "config.json").read_text())
        config["_class_name"] = MiniMaxH3ImageTabledTransformer.__name__
        config["modulation_rows"] = TABLE_ROWS
        (tabled / "config.json").write_text(json.dumps(config, indent=2))

    log("quantizing")
    quant = TorchAoConfig(Int8WeightOnlyConfig(), modules_to_not_convert=TRANSFORMER_KEEP)
    model = MiniMaxH3ImageTabledTransformer.from_pretrained(
        tabled, torch_dtype=torch.bfloat16, quantization_config=quant, device_map="cuda"
    )
    model.save_pretrained(dst, safe_serialization=True, max_shard_size="5GB")
    log(f"saved {dst}")


def assemble(work: Path) -> None:
    src = work / "src"
    dst = work / "out" / FOLDER
    for name, to in (
        ("vae_diffusers", "vae"),
        ("tokenizer", "tokenizer"),
        ("processor", "processor"),
        ("scheduler", "scheduler"),
    ):
        shutil.copytree(src / name, dst / to, dirs_exist_ok=True)
    shutil.copy(src / "LICENSE", dst / "LICENSE")
    # Degas's Drive index takes a folder with this file for a model. The runner loads each
    # part from its subfolder, so the Hub paths become this folder's own.
    index = json.loads((src / "modular_model_index.json").read_text())
    renamed = {"transformer_diffusers": "transformer", "vae_diffusers": "vae"}
    for value in index.values():
        if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict):
            value[2]["pretrained_model_name_or_path"] = None
            sub = str(value[2].get("subfolder"))
            value[2]["subfolder"] = renamed.get(sub, sub)
    index["transformer"][1] = "MiniMaxH3ImageTabledTransformer"
    index["_degas"] = {
        "source": REPO,
        "converted_by": "degas_worker.families.minimax.convert",
        "text_encoder": f"first {TE_LAYERS} decoder layers, int8 weight-only (vision in bf16)",
        "transformer": "AdaLN projections tabulated, int8 weight-only",
    }
    (dst / "modular_model_index.json").write_text(json.dumps(index, indent=2))


def load_int8(folder: Path) -> tuple[Any, Any]:
    from transformers import Qwen3VLForConditionalGeneration  # noqa: PLC0415

    from degas_worker.families.minimax.table import (  # noqa: PLC0415
        MiniMaxH3ImageTabledTransformer,
    )

    te = Qwen3VLForConditionalGeneration.from_pretrained(
        folder / "text_encoder", dtype=torch.bfloat16
    )
    tr = MiniMaxH3ImageTabledTransformer.from_pretrained(
        folder / "transformer", torch_dtype=torch.bfloat16
    )
    return te, tr


def check(work: Path) -> None:
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    folder = work / "out" / FOLDER
    te, tr = load_int8(folder)
    log(f"loaded: text encoder on {te.device}, transformer on {tr.device}")
    # The runner offloads with hooks on a 40 GB card: prove the int8 weights survive the moves.
    te.to("cuda")
    te.to("cpu")
    pipe = pipeline(te, tr, folder, "vae")
    chain(pipe)
    render(pipe, work, "int8")
    log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    for case in CASES:
        a = np.asarray(Image.open(work / "images" / f"{case['name']}-bf16.png"), dtype=np.float64)
        b = np.asarray(Image.open(work / "images" / f"{case['name']}-int8.png"), dtype=np.float64)
        mse = ((a - b) ** 2).mean()
        log(f"{case['name']}: PSNR {10 * np.log10(255**2 / mse):.1f} dB against bf16")


STEPS = {
    "download": download,
    "reference": reference,
    "text-encoder": text_encoder,
    "transformer": transformer,
    "assemble": assemble,
    "check": check,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--work", type=Path, default=Path("/content/mm"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    STEPS[args.step](args.work)


if __name__ == "__main__":
    main()

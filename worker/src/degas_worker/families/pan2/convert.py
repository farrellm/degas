"""Build Degas's int8 PAN 2 folder and rewriter from IFM's bf16 release (design §4.3, Phase 22).

Run once, on a Colab A100 80 GB (high-RAM) with the worker source on `PYTHONPATH`:

    python3 -m degas_worker.families.pan2.convert <step> [--work /content/pan2]

Steps, in order (each is a fresh process, so a reload is always from disk):

- `download`: `IFM/PAN2` without its guardrail config (86 GB) to `src/`, `Qwen/Qwen3.5-9B`
  (19 GB) to `qwen/`, and IFM's two example captions and first frame to `examples/`.
- `reference`: bf16 clips of the examples at a fixed seed, for comparison.
- `text-encoder`: Qwen3.5 int8 weight-only. Checks `hidden_states[-3]` (what PAN 2 reads)
  against bf16, and logs whether PAN 2's encoder is Qwen3.5-9B's language model unchanged.
- `transformer`: int8 weight-only, with the embedders, the text refiner, the output norm and
  projection unquantized, and the float32 parts diffusers keeps (`_keep_in_fp32_modules`,
  among them the blocks' timestep modulation, which the runner keeps on the CPU).
- `rewriter`: Qwen3.5-9B int8 weight-only, with its vision tower and LM head in bf16. Writes
  a caption for the first example's prompt and checks that it parses.
- `assemble`: the VAE, tokenizer, scheduler and licenses beside them in `out/`, and Degas's
  `modular_model_index.json`, without the safety checker.
- `check`: the int8 folder's clips at the reference's seed, after a cpu → cuda → cpu round
  trip, offloaded through hooks with the modulation tabulated as the runner does, and how far
  each is from its reference.

The results go to Drive: `out/PAN2-int8` as `models/pan2/PAN2-int8/`, and
`out/Qwen3.5-9B-int8` as `upsamplers/pan2/Qwen3.5-9B-int8/`.
"""

import argparse
import gc
import json
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = "IFM/PAN2"
REWRITER_REPO = "Qwen/Qwen3.5-9B"
FOLDER = "PAN2-int8"
REWRITER = "Qwen3.5-9B-int8"
EXAMPLES = "https://raw.githubusercontent.com/ifm-ai/PAN2/main/inference/prompts/"
# Unquantized beside what diffusers keeps in float32: the patch and text embedders, the text
# refiner (MiniMax's int8 error was mostly in its counterpart), the output norm and projection.
TRANSFORMER_KEEP = ["x_embedder", "context_embedder", "context_refiner", "norm_out", "proj_out"]
REWRITER_KEEP = ["visual", "lm_head"]
# Short clips, so bf16 runs quickly: 2 s at PAN 2's own size and frame rate.
SIZE = (1248, 704)
FRAMES = 49
FPS = 24.0
STEPS = 30
SEED = 42


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(work: Path) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot_download(
        REPO,
        local_dir=work / "src",
        allow_patterns=[
            "transformer/*",
            "text_encoder/*",
            "vae/*",
            "tokenizer/*",
            "scheduler/*",
            "modular_model_index.json",
            "LICENSE",
            "NOTICE",
            "THIRD_PARTY_LICENSES",
        ],
    )
    snapshot_download(REWRITER_REPO, local_dir=work / "qwen")
    examples = work / "examples"
    examples.mkdir(exist_ok=True)
    for name in ("examples.json", "i2v_house_tour.jpg"):
        urllib.request.urlretrieve(EXAMPLES + name, examples / name)  # noqa: S310 - fixed https URL


def cases(work: Path) -> list[dict[str, Any]]:
    """IFM's two examples: a t2v and an i2v, with their captions and the i2v's first frame."""
    records = json.loads((work / "examples" / "examples.json").read_text())
    out = []
    for record in records[:2]:
        case: dict[str, Any] = {
            "name": record["type"],
            "original": record["original_prompt"],
            "caption": record["refined_prompt"],
        }
        if record.get("image_path"):
            case["image"] = work / "examples" / Path(record["image_path"]).name
        out.append(case)
    return out


def pipeline(text_encoder: Any, transformer: Any, root: Path) -> Any:
    """The modular pipeline from loaded models and `root`'s small parts, with no guardrail."""
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler  # noqa: PLC0415
    from diffusers.modular_pipelines import PAN2Blocks  # noqa: PLC0415
    from transformers import Qwen2Tokenizer  # noqa: PLC0415

    pipe = PAN2Blocks().init_pipeline()
    pipe.update_components(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=AutoencoderKLWan.from_pretrained(root / "vae", torch_dtype=torch.bfloat16),
        tokenizer=Qwen2Tokenizer.from_pretrained(root / "tokenizer"),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler"),
    )
    pipe.disable_safety_checker()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def chain(pipe: Any) -> None:
    """Offload hooks through the models in the order they run, as the runner does on a card
    they don't all fit: each comes to the GPU when it runs and sends the one before it back."""
    from accelerate import cpu_offload_with_hook  # noqa: PLC0415

    hook = None
    for model in (pipe.text_encoder, pipe.transformer, pipe.vae):
        _, hook = cpu_offload_with_hook(model, "cuda", prev_module_hook=hook)


def render(pipe: Any, work: Path, tag: str, *, tabled: bool = False) -> None:
    from PIL import Image  # noqa: PLC0415

    from degas_worker.families.pan2 import modulation  # noqa: PLC0415
    from degas_worker.video import encode_mp4  # noqa: PLC0415

    out = work / "clips"
    out.mkdir(exist_ok=True)
    if tabled:
        modulation.prepare(pipe.transformer, modulation.job_timesteps(pipe.scheduler, STEPS))
    for case in cases(work):
        kwargs: dict[str, Any] = {"prompt": case["caption"]}
        if "image" in case:
            kwargs["image"] = Image.open(case["image"]).convert("RGB")
        w, h = SIZE
        start = time.monotonic()
        video = pipe(
            **kwargs,
            width=w,
            height=h,
            num_frames=FRAMES,
            fps=FPS,
            num_inference_steps=STEPS,
            output_type="np",
            generator=torch.Generator().manual_seed(SEED),
            output="videos",
        )[0]
        log(f"{tag} {case['name']}: {time.monotonic() - start:.0f} s")
        pixels = (np.clip(np.asarray(video), 0, 1) * 255).round().astype(np.uint8)
        np.save(out / f"{case['name']}-{tag}.npy", pixels)
        data = encode_mp4((f.tobytes() for f in pixels), pixels.shape[2], pixels.shape[1], FPS)
        (out / f"{case['name']}-{tag}.mp4").write_bytes(data)


def reference(work: Path) -> None:
    """bf16 clips. The transformer (67 GB with its float32 modulation) fits an 80 GB card with
    a short clip's activations, the text encoder beside it doesn't."""
    from diffusers import PAN2Transformer3DModel  # noqa: PLC0415
    from transformers import Qwen3_5TextModel  # noqa: PLC0415

    src = work / "src"
    te = Qwen3_5TextModel.from_pretrained(src / "text_encoder", dtype=torch.bfloat16)
    tr = PAN2Transformer3DModel.from_pretrained(src / "transformer", torch_dtype=torch.bfloat16)
    pipe = pipeline(te, tr, src)
    chain(pipe)
    render(pipe, work, "bf16")
    log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def _hidden(te: Any, tokenizer: Any, text: str, device: str) -> torch.Tensor:
    """What PAN 2 reads: `hidden_states[-3]`."""
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        out = te(input_ids=ids.to(device), output_hidden_states=True)
    return out.hidden_states[-3].float().cpu()


def _same_as_qwen(work: Path) -> None:
    """Log how many of PAN 2's text encoder tensors equal Qwen3.5-9B's language model's."""
    from safetensors import safe_open  # noqa: PLC0415

    def tensors(folder: Path, strip: str) -> dict[str, tuple[Path, str]]:
        found = {}
        for file in sorted(folder.glob("*.safetensors")):
            with safe_open(file, "pt") as f:
                for key in f.keys():  # noqa: SIM118 - safe_open has no __iter__
                    found[key.removeprefix(strip)] = (file, key)
        return found

    pan = tensors(work / "src" / "text_encoder", "")
    qwen = tensors(work / "qwen", "model.language_model.")
    same = differ = 0
    for name, (file, key) in pan.items():
        match = qwen.get(name.removeprefix("model."))
        if match is None:
            continue
        with safe_open(file, "pt") as f, safe_open(match[0], "pt") as g:
            if torch.equal(f.get_tensor(key), g.get_tensor(match[1])):
                same += 1
            else:
                differ += 1
    log(f"text encoder vs Qwen3.5-9B: {same} tensors equal, {differ} differ, of {len(pan)}")


def text_encoder(work: Path) -> None:
    from torchao.quantization import Int8WeightOnlyConfig  # noqa: PLC0415
    from transformers import Qwen2Tokenizer, Qwen3_5TextModel, TorchAoConfig  # noqa: PLC0415

    src = work / "src" / "text_encoder"
    dst = work / "out" / FOLDER / "text_encoder"
    tokenizer = Qwen2Tokenizer.from_pretrained(work / "src" / "tokenizer")
    probe = cases(work)[0]["caption"]
    _same_as_qwen(work)

    log("bf16 reference hidden state (CPU)")
    full = Qwen3_5TextModel.from_pretrained(src, dtype=torch.bfloat16)
    want = _hidden(full, tokenizer, probe, "cpu")
    del full
    gc.collect()

    log("quantizing")
    quant = TorchAoConfig(quant_type=Int8WeightOnlyConfig())
    te = Qwen3_5TextModel.from_pretrained(
        src, dtype=torch.bfloat16, quantization_config=quant, device_map="cuda"
    )
    got = _hidden(te, tokenizer, probe, "cuda")
    cos = torch.nn.functional.cosine_similarity(want.flatten(), got.flatten(), dim=0).item()
    rel = ((want - got).norm() / want.norm()).item()
    log(f"hidden_states[-3]: cosine {cos:.5f}, relative error {rel:.4f}")
    te.save_pretrained(dst, safe_serialization=True)
    log(f"saved {dst}")


def transformer(work: Path) -> None:
    from diffusers import PAN2Transformer3DModel, TorchAoConfig  # noqa: PLC0415
    from torchao.quantization import Int8WeightOnlyConfig  # noqa: PLC0415

    src = work / "src" / "transformer"
    dst = work / "out" / FOLDER / "transformer"
    log("quantizing")
    quant = TorchAoConfig(Int8WeightOnlyConfig(), modules_to_not_convert=TRANSFORMER_KEEP)
    model = PAN2Transformer3DModel.from_pretrained(
        src, torch_dtype=torch.bfloat16, quantization_config=quant, device_map="cuda"
    )
    model.save_pretrained(dst, safe_serialization=True, max_shard_size="5GB")
    log(f"saved {dst}")


def rewriter(work: Path) -> None:
    from torchao.quantization import Int8WeightOnlyConfig  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoProcessor,
        Qwen3_5ForConditionalGeneration,
        TorchAoConfig,
    )

    from degas_worker.families import pan2_prompt  # noqa: PLC0415

    src = work / "qwen"
    dst = work / "out" / REWRITER
    log("quantizing")
    quant = TorchAoConfig(quant_type=Int8WeightOnlyConfig(), modules_to_not_convert=REWRITER_KEEP)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        src, dtype=torch.bfloat16, quantization_config=quant, device_map="cuda"
    ).eval()
    processor = AutoProcessor.from_pretrained(src)
    model.save_pretrained(dst, safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(dst)
    for name in ("chat_template.jinja", "LICENSE"):
        if (src / name).exists() and not (dst / name).exists():
            shutil.copy(src / name, dst / name)
    log(f"saved {dst}")

    case = cases(work)[0]
    text = processor.apply_chat_template(
        pan2_prompt.messages(case["original"], pan2_prompt.duration_sec(FRAMES, FPS)),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(text=[text], return_tensors="pt").to("cuda")
    torch.manual_seed(SEED)
    start = time.monotonic()
    with torch.inference_mode():
        ids = model.generate(
            **batch,
            max_new_tokens=3072,
            do_sample=True,
            temperature=pan2_prompt.TEMPERATURE,
            top_p=pan2_prompt.TOP_P,
        )
    new = ids[0, batch["input_ids"].shape[-1] :]
    answer = processor.tokenizer.decode(new, skip_special_tokens=True)
    elapsed = time.monotonic() - start
    log(f"rewrote in {elapsed:.0f} s, {len(new)} tokens ({len(new) / elapsed:.1f} a second)")
    (work / "clips").mkdir(exist_ok=True)
    (work / "clips" / "rewritten.txt").write_text(answer)
    caption = pan2_prompt.parse_caption(answer)
    log(f"caption parses: {len(caption)} characters")


def assemble(work: Path) -> None:
    src = work / "src"
    dst = work / "out" / FOLDER
    for name in ("vae", "tokenizer", "scheduler"):
        shutil.copytree(src / name, dst / name, dirs_exist_ok=True)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES"):
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    # Degas's Drive index takes a folder with this file for a model. The runner loads each
    # part from its subfolder, so the Hub paths become this folder's own.
    index = json.loads((src / "modular_model_index.json").read_text())
    index.pop("safety_checker", None)
    for value in index.values():
        if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict):
            value[2]["pretrained_model_name_or_path"] = None
    index["_degas"] = {
        "source": REPO,
        "converted_by": "degas_worker.families.pan2.convert",
        "text_encoder": "int8 weight-only",
        "transformer": f"int8 weight-only, except {', '.join(TRANSFORMER_KEEP)} and the "
        "float32 modules diffusers keeps",
        "safety_checker": "left out: Degas runs PAN 2 without its guardrail",
    }
    (dst / "modular_model_index.json").write_text(json.dumps(index, indent=2))


def check(work: Path) -> None:
    from diffusers import PAN2Transformer3DModel  # noqa: PLC0415
    from transformers import Qwen3_5TextModel  # noqa: PLC0415

    from degas_worker.families.pan2 import modulation  # noqa: PLC0415

    folder = work / "out" / FOLDER
    te = Qwen3_5TextModel.from_pretrained(folder / "text_encoder", dtype=torch.bfloat16)
    tr = PAN2Transformer3DModel.from_pretrained(folder / "transformer", torch_dtype=torch.bfloat16)
    log(f"loaded: text encoder on {te.device}, transformer on {tr.device}")
    modulation.install(tr)
    # The runner offloads with hooks on a 40 GB card: prove the int8 weights survive the moves.
    te.to("cuda")
    te.to("cpu")
    pipe = pipeline(te, tr, folder)
    chain(pipe)
    render(pipe, work, "int8", tabled=True)
    log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    for case in cases(work):
        a = np.load(work / "clips" / f"{case['name']}-bf16.npy").astype(np.float64)
        b = np.load(work / "clips" / f"{case['name']}-int8.npy").astype(np.float64)
        mse = ((a - b) ** 2).mean(axis=(1, 2, 3))
        psnr = 10 * np.log10(255**2 / np.maximum(mse, 1e-10))
        log(
            f"{case['name']}: PSNR against bf16 {psnr.mean():.1f} dB mean, first frame "
            f"{psnr[0]:.1f}, last {psnr[-1]:.1f}"
        )


STEPS_BY_NAME = {
    "download": download,
    "reference": reference,
    "text-encoder": text_encoder,
    "transformer": transformer,
    "rewriter": rewriter,
    "assemble": assemble,
    "check": check,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("step", choices=list(STEPS_BY_NAME))
    parser.add_argument("--work", type=Path, default=Path("/content/pan2"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    STEPS_BY_NAME[args.step](args.work)


if __name__ == "__main__":
    main()

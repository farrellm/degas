"""Fakes for the Colab CLI and SSH tunnel; the worker is the real app over ASGI."""

import io
import json
import stat
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from colabkit import Tunnel
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from degas.app import create_app
from degas.colab.cli import ColabError, Usage
from degas.colab.session import STARTED_MARKER, Intervals
from degas.colab.worker_client import WorkerClient
from degas.config import Config
from degas.services import Services, build_services
from degas_worker import masks
from degas_worker.app import create_app as create_worker_app
from degas_worker.families.base import FamilyRunner, Output, RunContext
from degas_worker.paths import Paths
from degas_worker.preprocess.base import trace
from degas_worker.video import Audio, encode_mp4


class FakeColab:
    session = "degas"

    def __init__(self) -> None:
        self.alive = False
        self.calls: list[str] = []
        self.exec_output = f"{STARTED_MARKER} 123\n"
        # The account's other VMs, and what ours adds once allocated.
        self.balance = 100.0
        self.other_rate = 0.0
        self.other_vms = 0
        self.vm_rate = 1.71
        self.usage_fails = False

    async def new(self, gpu: str | None, high_mem: bool) -> None:
        self.calls.append(f"new {gpu} {high_mem}")
        self.alive = True

    async def stop(self) -> None:
        self.calls.append("stop")
        self.alive = False

    async def is_alive(self) -> bool:
        return self.alive

    async def exec(self, code: str, timeout: float = 120) -> str:
        self.calls.append("exec")
        return self.exec_output

    async def usage(self) -> Usage:
        if self.usage_fails:
            raise ColabError("`colab usage` failed (exit 1): no credentials")
        rate = self.other_rate + (self.vm_rate if self.alive else 0)
        return Usage(self.balance, rate, self.other_vms + self.alive)

    def proxy_command(self, identity: str) -> str:
        return "true"


class FakeTunnel:
    def __init__(self) -> None:
        self.commands: list[str] = []
        self.uploads: list[str] = []
        self.opened = False
        self.dropped = False  # the SSH connection died: requests through it fail

    @property
    def local_port(self) -> int:
        return 1

    async def open(self) -> None:
        self.opened = True

    async def close(self) -> None:
        self.opened = False

    async def is_open(self) -> bool:
        return self.opened

    async def run(self, command: str, timeout: float = 120) -> str:
        self.commands.append(command)
        return ""

    async def upload(self, local: Path, remote: str) -> None:
        self.uploads.append(remote)


class TunnelTransport(httpx2.AsyncBaseTransport):
    """The worker app reached through a FakeTunnel: once it drops, requests fail to connect
    and open streams break at their next chunk."""

    def __init__(self, inner: httpx2.AsyncBaseTransport, tunnel: FakeTunnel) -> None:
        self.inner = inner
        self.tunnel = tunnel

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if self.tunnel.dropped:
            raise httpx2.ConnectError("All connection attempts failed", request=request)
        resp = await self.inner.handle_async_request(request)
        return httpx2.Response(
            resp.status_code,
            headers=resp.headers,
            stream=_BreakingStream(resp.stream, self.tunnel),  # type: ignore[arg-type]
            extensions=resp.extensions,
        )


class _BreakingStream(httpx2.AsyncByteStream):
    def __init__(self, inner: httpx2.AsyncByteStream, tunnel: FakeTunnel) -> None:
        self.inner = inner
        self.tunnel = tunnel

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self.inner:
            if self.tunnel.dropped:
                raise httpx2.RemoteProtocolError("peer closed connection")
            yield chunk

    async def aclose(self) -> None:
        await self.inner.aclose()


def png(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (seed % 256, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


# Stand-in for rclone: `copyto SRC DEST ...` writes 10 bytes to DEST.
FAKE_RCLONE = """#!/bin/sh
mkdir -p "$(dirname "$3")"
printf '0123456789' > "$3"
echo '{"level":"notice","msg":"stats","stats":{"bytes":10,"totalBytes":10}}' >&2
"""


class FakeSdxl:
    fail: str | None = None
    fetch = False  # copy the spec's model and LoRAs into the VM cache, like the real runner
    # When set, each job pauses after its first step until the test sets it.
    gate: threading.Event | None = None

    def __init__(self) -> None:
        self.inputs: list[dict[str, Any]] = []  # sizes of the staged inputs

    def run(self, spec: dict[str, Any], seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        staged = {}
        for key in ("source", "mask"):
            ref = (spec.get("inputs") or {}).get(key)
            if ref:
                with Image.open(ctx.blob(ref)) as im:
                    staged[key] = im.size
        for unit in spec.get("control") or []:
            with Image.open(ctx.blob(unit["image"])) as im:
                size = im.size
            if unit.get("mask"):
                with Image.open(ctx.blob(unit["mask"])) as im:
                    staged.setdefault("areas", []).append(im.size)
            staged.setdefault("control", []).append(size)
        for unit in spec.get("image_prompts") or []:
            pictures = []
            for ref in unit["images"]:
                with Image.open(ctx.blob(ref)) as im:
                    pictures.append(im.size)
            staged.setdefault("prompts", []).append(pictures)
            if unit.get("mask"):
                with Image.open(ctx.blob(unit["mask"])) as im:
                    staged.setdefault("prompt_areas", []).append(im.size)
        if staged:
            self.inputs.append(staged)
        if self.fetch:
            nets = [u["controlnet"] for u in spec.get("control") or []]
            nets += [u["adapter"] for u in spec.get("image_prompts") or []]
            extra = [spec[k] for k in ("vae", "image_encoder") if spec.get(k)]
            for asset in [spec["model"], spec["config"], *extra, *spec.get("loras", []), *nets]:
                ctx.fetch_asset(asset["path"], asset.get("size"))
            ctx.progress(0, "load", 1, 1)
        for item, seed in enumerate(seeds):
            for step in range(2):
                ctx.check_cancelled()
                ctx.progress(item, "denoise", step + 1, 2)
                if self.gate is not None and item == step == 0:
                    self.gate.wait(5)
            if self.fail:
                raise RuntimeError(self.fail)
            yield Output(item, seed, png(seed), "image/png", "png")

    def unload(self) -> None:
        pass


class FakeWan:
    """Encodes a few solid frames at the spec's size; i2v and flf2v check their images were
    staged."""

    frames = 5
    sources: list[tuple[int, int]]
    ends: list[tuple[int, int]]

    def __init__(self) -> None:
        self.sources = []
        self.ends = []

    def run(self, spec: dict[str, Any], seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        params = spec["params"]
        w, h = params["width"], params["height"]
        if spec["mode"] in ("i2v", "flf2v"):
            with Image.open(ctx.blob(spec["inputs"]["source"])) as im:
                self.sources.append(im.size)
        if spec["mode"] == "flf2v":
            with Image.open(ctx.blob(spec["inputs"]["end"])) as im:
                self.ends.append(im.size)
        for item, seed in enumerate(seeds):
            ctx.progress(item, "denoise", 1, 1)
            frame = bytes([seed % 256, 80, 120]) * (w * h)
            data = encode_mp4([frame] * self.frames, w, h, params["fps"])
            yield Output(item, seed, data, "video/mp4", "mp4")

    def unload(self) -> None:
        pass


class FakePan2(FakeWan):
    """FakeWan that records the upsampler each job names, and returns a caption with each clip
    when it has one."""

    def __init__(self) -> None:
        super().__init__()
        self.upsamplers: list[str | None] = []

    def run(self, spec: dict[str, Any], seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        upsampler = spec.get("upsampler")
        self.upsamplers.append(upsampler["path"] if upsampler else None)
        caption = json.dumps({"video_style": spec["params"]["prompt"]}) if upsampler else None
        for out in super().run(spec, seeds, ctx):
            yield replace(out, caption=caption)


class FakeLtx:
    """Encodes a few solid frames with a second of silence; records each mode's images."""

    frames = 5
    rate = 24000

    def __init__(self) -> None:
        self.images: list[dict[str, tuple[int, int]]] = []

    def run(self, spec: dict[str, Any], seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        params = spec["params"]
        w, h = params["width"], params["height"]
        sizes = {}
        for key in ("source", "end"):
            if key in (spec.get("inputs") or {}):
                with Image.open(ctx.blob(spec["inputs"][key])) as im:
                    sizes[key] = im.size
        self.images.append(sizes)
        silence = Audio(bytes(4 * self.rate), self.rate)
        for item, seed in enumerate(seeds):
            ctx.progress(item, "denoise", 1, 1)
            frame = bytes([seed % 256, 80, 120]) * (w * h)
            data = encode_mp4([frame] * self.frames, w, h, params["fps"], audio=silence)
            yield Output(item, seed, data, "video/mp4", "mp4")

    def unload(self) -> None:
        pass


class FakeQwen:
    """Records the sizes of the condition images (source first, then references) and mask.

    Also stands in for FLUX.1, FLUX.2 [klein], Krea 2, MOSS-Image, BluePixel and MiniMax,
    recording the assets each job names."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, spec: dict[str, Any], seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        inputs = spec.get("inputs") or {}
        staged: dict[str, Any] = {"mode": spec["mode"], "images": []}
        for extra in ("config", "upsampler", "text_encoder", "edit_lora"):
            if spec.get(extra):
                staged[extra] = spec[extra]["path"]
        for ref in [inputs.get("source"), *(inputs.get("refs") or [])]:
            if ref:
                with Image.open(ctx.blob(ref)) as im:
                    staged["images"].append(im.size)
        if inputs.get("mask"):
            with Image.open(ctx.blob(inputs["mask"])) as im:
                staged["mask"] = im.size
        self.calls.append(staged)
        for item, seed in enumerate(seeds):
            ctx.progress(item, "denoise", 1, 1)
            yield Output(item, seed, png(seed), "image/png", "png")

    def unload(self) -> None:
        pass


class FakeFlux3(FakeQwen):
    """FakeQwen that also records the upsampler a job names, and returns a caption with each
    image when it has one."""

    def run(self, spec: dict[str, Any], seeds: list[int], ctx: RunContext) -> Iterator[Output]:
        upsampler = spec.get("upsampler")
        caption = f"A full scene caption of {spec['params']['prompt']}" if upsampler else None
        for output in super().run(spec, seeds, ctx):
            yield Output(output.item, output.seed, output.data, "image/png", "png", caption)
        self.calls[-1]["upsampler"] = upsampler["path"] if upsampler else None


class FakeSam:
    """Selects a rectangle around each included point; a description selects the left half."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, model: Path | None, image: Path, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"model": model, **params})
        with Image.open(image) as im:
            w, h = im.size
        found: list[Image.Image] = []
        if params.get("text"):
            mask = Image.new("L", (w, h), 0)
            mask.paste(255, (0, 0, w // 2, h))
            found.append(mask)
        else:
            for r in (2, 6, 12):
                mask = Image.new("L", (w, h), 0)
                for p in params["points"]:
                    if p["include"]:
                        x, y = int(p["x"]), int(p["y"])
                        mask.paste(255, (max(0, x - r), max(0, y - r), x + r, y + r))
                found.append(mask)
        return masks.candidates(found, [0.5, 0.9, 0.7][: len(found)])

    def unload(self) -> None:
        pass


class FakeTrace:
    """A depth, pose or edges trace: the image's own size, grey."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, model: Path | None, image: Path, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"model": model, **params})
        with Image.open(image) as im:
            return trace(Image.new("RGB", im.size, (128, 128, 128)))

    def unload(self) -> None:
        pass


class FakeFace:
    """Finds a face in any picture wider than 100 px: a 224 px crop, and one face."""

    def run(self, model: Path | None, image: Path, params: dict[str, Any]) -> dict[str, Any]:
        with Image.open(image) as im:
            if im.width <= 100:
                raise ValueError("No face found in this picture")
        return {**trace(Image.new("RGB", (224, 224), (200, 160, 140))), "faces": 1}

    def unload(self) -> None:
        pass


class FastIntervals(Intervals):
    tick = 0.02
    health = 0.05
    colab_status = 0.1
    exec_heartbeat = 3600
    drive_token = 3600
    health_wait = 5


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.colab = FakeColab()
        self.tunnels: list[FakeTunnel] = []
        self.runner = FakeSdxl()
        self.wan = FakeWan()
        self.ltx = FakeLtx()
        self.pan2 = FakePan2()
        self.qwen = FakeQwen()
        self.flux = FakeQwen()
        self.klein = FakeQwen()
        self.flux3 = FakeFlux3()
        self.krea2 = FakeQwen()
        self.moss = FakeQwen()
        self.fibo2 = FakeFlux3()
        self.bluepixel = FakeQwen()
        self.minimax = FakeQwen()
        self.sam = FakeSam()
        self.trace = FakeTrace()
        self.worker_paths = Paths(home=tmp_path / "vm", models=tmp_path / "vm-models")
        self.worker_paths.ensure()

        def runner_factory() -> FamilyRunner:
            return self.runner

        self.worker_exits = 0

        def exit_process() -> None:
            self.worker_exits += 1

        rclone = tmp_path / "rclone"
        rclone.write_text(FAKE_RCLONE)
        rclone.chmod(rclone.stat().st_mode | stat.S_IEXEC)
        self.worker_app = create_worker_app(
            self.worker_paths,
            {
                "sdxl": runner_factory,
                "wan22": lambda: self.wan,
                "ltx2": lambda: self.ltx,
                "pan2": lambda: self.pan2,
                "qwen21": lambda: self.qwen,
                "flux1": lambda: self.flux,
                "klein": lambda: self.klein,
                "flux3": lambda: self.flux3,
                "krea2": lambda: self.krea2,
                "moss": lambda: self.moss,
                "fibo2": lambda: self.fibo2,
                "bluepixel": lambda: self.bluepixel,
                "minimax": lambda: self.minimax,
            },
            rclone=str(rclone),
            exit_process=exit_process,
            preprocessors={
                "sam": lambda: self.sam,
                **{kind: (lambda: self.trace) for kind in ("depth", "pose", "canny")},
                "face": FakeFace,
            },
        )
        self.config = Config(data_dir=tmp_path / "data", web_dist=tmp_path / "no-web")
        key = self.config.ssh_key
        key.parent.mkdir(parents=True)
        key.write_text("fake key")
        self.model = dict(MODEL)
        # Web Push deliveries: (endpoint, payload); `push_status` is the push service's reply.
        self.pushed: list[tuple[str, dict[str, Any]]] = []
        self.push_status = 201

    async def send_push(self, subscription: dict[str, Any], payload: str) -> int | None:
        self.pushed.append((subscription["endpoint"], json.loads(payload)))
        return self.push_status

    def tunnel_factory(self) -> Tunnel:
        tunnel = FakeTunnel()
        self.tunnels.append(tunnel)
        return tunnel

    def worker_factory(self, tunnel: Tunnel) -> WorkerClient:
        inner = httpx2.ASGITransport(app=self.worker_app)
        assert isinstance(tunnel, FakeTunnel)
        return WorkerClient("http://worker", transport=TunnelTransport(inner, tunnel))

    def build(self, config: Config | None = None) -> Services:
        svc = build_services(
            config or self.config,
            colab=self.colab,
            tunnel_factory=self.tunnel_factory,
            worker_factory=self.worker_factory,
            push_sender=self.send_push,
        )
        svc.sessions.iv = FastIntervals()
        return svc

    def services_factory(self) -> Callable[[Config], Services]:
        return self.build


def services(client: TestClient) -> Services:
    """The services of the app `client` drives."""
    svc: Services = cast("FastAPI", client.app).state.services
    return svc


def some[T](value: T | None) -> T:
    """`value`, which the test expects to be there."""
    assert value is not None
    return value


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker's cache keeps `DISK_RESERVE` free on the real disk; tmp_path may have less (a
    small /tmp tmpfs), which would evict every asset the fake VM holds."""
    monkeypatch.setattr("degas_worker.cache._disk_free", lambda _path: 1 << 50)


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


MODEL = {
    "path": "models/sdxl/studio.safetensors",
    "family": "sdxl",
    "kind": "model",
    "drive_file_id": "f1",
    "size": 1234,
}
LORA = {
    "path": "loras/sdxl/film.safetensors",
    "family": "sdxl",
    "kind": "lora",
    "drive_file_id": "l1",
    "size": 10,
    "sidecar": {"label": "Film Grain v3", "trigger_words": ["filmgrain"]},
}
VAE = {
    "path": "vae/sdxl/sdxl-vae-fp16-fix",
    "family": "sdxl",
    "kind": "vae",
    "drive_file_id": "v1",
    "size": 10,
}
CONFIGS = [
    {
        "path": "configs/sdxl/stable-diffusion-xl-base-1.0",
        "family": "sdxl",
        "kind": "config",
        "drive_file_id": "c1",
        "size": 10,
    },
    {
        "path": "configs/sdxl/stable-diffusion-xl-1.0-inpainting-0.1",
        "family": "sdxl",
        "kind": "config",
        "drive_file_id": "c2",
        "size": 10,
    },
]


SAM = {
    "path": "preprocessors/sam3",
    "family": None,
    "kind": "preprocessor",
    "drive_file_id": "s3",
    "size": 10,  # what the fake rclone writes
}
DEPTH = {
    "path": "preprocessors/depth-anything-v2",
    "family": None,
    "kind": "preprocessor",
    "drive_file_id": "da2",
    "size": 10,
}
CONTROLNET = {
    "path": "controlnets/sdxl/depth-xl",
    "family": "sdxl",
    "kind": "controlnet",
    "drive_file_id": "cn1",
    "size": 25,
    "sidecar": {"label": "Depth XL", "control": "depth"},
}
IP_ADAPTER = {
    "path": "ip_adapters/sdxl/ip-adapter-plus_sdxl_vit-h.safetensors",
    "family": "sdxl",
    "kind": "ip_adapter",
    "drive_file_id": "ip1",
    "size": 26,
}
IMAGE_ENCODER = {
    "path": "image_encoders/sdxl/clip-vit-h-14",
    "family": "sdxl",
    "kind": "image_encoder",
    "drive_file_id": "ie1",
    "size": 27,
}
FACEID = {
    "path": "ip_adapters/sdxl/ip-adapter-faceid-plusv2_sdxl.bin",
    "family": "sdxl",
    "kind": "ip_adapter",
    "drive_file_id": "ip2",
    "size": 28,
}
INSIGHTFACE = {
    "path": "preprocessors/insightface",
    "family": None,
    "kind": "preprocessor",
    "drive_file_id": "if1",
    "size": 10,
}
REDUX = {
    "path": "ip_adapters/flux1/FLUX.1-Redux-dev",
    "family": "flux1",
    "kind": "ip_adapter",
    "drive_file_id": "rx1",
    "size": 9,
}
INPAINT_MODEL = {
    "path": "models/sdxl/inpaint/sdxl-inpaint.safetensors",
    "family": "sdxl",
    "kind": "model",
    "drive_file_id": "f9",
    "size": 1234,
}


WAN_5B = {
    "path": "models/wan22/ti2v-5b",
    "family": "wan22",
    "kind": "model",
    "drive_file_id": "w5",
    "size": 20,
}
QWEN = {
    "path": "models/qwen21/Qwen-Image-2.1",
    "family": "qwen21",
    "kind": "model",
    "drive_file_id": "q21",
    "size": 10,
}
QWEN_OMNI = {
    "path": "models/qwen21/Qwen-Image-2.1-Uncensored-Omni.safetensors",
    "family": "qwen21",
    "kind": "model",
    "drive_file_id": "q21o",
    "size": 14,
}
QWEN_LORA = {
    "path": "loras/qwen21/realism.safetensors",
    "family": "qwen21",
    "kind": "lora",
    "drive_file_id": "q21l",
    "size": 5,
}
FLUX1 = {
    "path": "models/flux1/flux1-dev-fp8.safetensors",
    "family": "flux1",
    "kind": "model",
    "drive_file_id": "fx1",
    "size": 12,
}
FLUX1_BASE = {
    "path": "configs/flux1/FLUX.1-dev",
    "family": "flux1",
    "kind": "config",
    "drive_file_id": "fx1c",
    "size": 11,
}
KLEIN = {
    "path": "models/klein/FLUX.2-klein-9B",
    "family": "klein",
    "kind": "model",
    "drive_file_id": "k9",
    "size": 35,
}
FLUX3 = {
    "path": "models/flux3/flux-3-image-klein-base",
    "family": "flux3",
    "kind": "model",
    "drive_file_id": "f3",
    "size": 20,
}
FLUX3_PUP = {
    "path": "upsamplers/flux3/flux-3-image-klein-pup",
    "family": "flux3",
    "kind": "upsampler",
    "drive_file_id": "f3p",
    "size": 19,
}
FIBO2 = {
    "path": "models/fibo2/Fibo-2.0-dev",
    "family": "fibo2",
    "kind": "model",
    "drive_file_id": "fb2",
    "size": 25,
}
FIBO2_VLM = {
    "path": "upsamplers/fibo2/FIBO-vlm",
    "family": "fibo2",
    "kind": "upsampler",
    "drive_file_id": "fb2v",
    "size": 9,
}
FIBO2_EDIT_VLM = {
    "path": "upsamplers/fibo2/FIBO-edit-vlm",
    "family": "fibo2",
    "kind": "upsampler",
    "drive_file_id": "fb2e",
    "size": 8,
}
FIBO2_HERETIC = {
    "path": "text_encoders/fibo2/Qwen3-VL-4B-Heretic",
    "family": "fibo2",
    "kind": "text_encoder",
    "drive_file_id": "fb2h",
    "size": 9,
}
QWEN_HERETIC = {
    "path": "upsamplers/qwen21/Qwen3-VL-8B-Heretic",
    "family": "qwen21",
    "kind": "upsampler",
    "drive_file_id": "q21h",
    "size": 17,
}
MOSS_BASE = {
    "path": "models/moss/MOSS-Image-Base",
    "family": "moss",
    "kind": "model",
    "drive_file_id": "mb",
    "size": 27,
}
MOSS_SFT = {
    "path": "models/moss/MOSS-Image-SFT",
    "family": "moss",
    "kind": "model",
    "drive_file_id": "ms",
    "size": 27,
}
MOSS_KROMOSS = {
    "path": "models/moss/Kromoss",
    "family": "moss",
    "kind": "model",
    "drive_file_id": "mk",
    "size": 27,
}
MOSS_TURBO = {
    "path": "loras/moss/8-steps-dmd-lora.safetensors",
    "family": "moss",
    "kind": "lora",
    "drive_file_id": "mt",
    "size": 12,
}
KREA2_RAW = {
    "path": "models/krea2/Krea-2-Raw",
    "family": "krea2",
    "kind": "model",
    "drive_file_id": "k2r",
    "size": 36,
}
KREA2_TURBO = {
    "path": "models/krea2/Krea-2-Turbo",
    "family": "krea2",
    "kind": "model",
    "drive_file_id": "k2t",
    "size": 36,
}
KROMA = {
    "path": "models/krea2/Kroma/kroma-v0.3.1-turbo-opd.safetensors",
    "family": "krea2",
    "kind": "model",
    "drive_file_id": "kroma",
    "size": 26,
}
KROMA_BASE = {
    "path": "configs/krea2/Krea-2-Turbo",
    "family": "krea2",
    "kind": "config",
    "drive_file_id": "k2c",
    "size": 9,
}
KREA2_GENERAL = {
    "path": "loras/krea2/krea2_general_edit_v2.safetensors",
    "family": "krea2",
    "kind": "lora",
    "drive_file_id": "k2g",
    "size": 2,
}
KREA2_IDENTITY = {
    "path": "loras/krea2/krea2_identity_edit_v2.safetensors",
    "family": "krea2",
    "kind": "lora",
    "drive_file_id": "k2i",
    "size": 3,
}
BLUEPIXEL = {
    "path": "models/bluepixel/BluePixel-Turbo",
    "family": "bluepixel",
    "kind": "model",
    "drive_file_id": "bpt",
    "size": 55,
}
MINIMAX = {
    "path": "models/minimax/MiniMax-H3-Image-int8",
    "family": "minimax",
    "kind": "model",
    "drive_file_id": "mmx",
    "size": 51,
}
PAN2 = {
    "path": "models/pan2/PAN2-int8",
    "family": "pan2",
    "kind": "model",
    "drive_file_id": "pan",
    "size": 42,
}
PAN2_REWRITER = {
    "path": "upsamplers/pan2/Qwen3.5-9B-int8",
    "family": "pan2",
    "kind": "upsampler",
    "drive_file_id": "pnr",
    "size": 11,
}
LTX25 = {
    "path": "models/ltx2/ltx25/LTX-2.5-Diffusers",
    "family": "ltx2",
    "kind": "model",
    "drive_file_id": "l25",
    "size": 72,
}
WAN_I2V = {
    "path": "models/wan22/i2v-a14b/Wan2.2-I2V-A14B-Diffusers",
    "family": "wan22",
    "kind": "model",
    "drive_file_id": "w14",
    "size": 30,
}


@pytest.fixture
def client(harness: Harness) -> Iterator[TestClient]:
    app = create_app(harness.config, harness.services_factory())
    with TestClient(app) as c:
        services(c).db.replace_assets(
            [
                harness.model,
                LORA,
                VAE,
                *CONFIGS,
                WAN_5B,
                WAN_I2V,
                LTX25,
                QWEN,
                QWEN_OMNI,
                QWEN_LORA,
                FLUX1,
                FLUX1_BASE,
                KLEIN,
                FLUX3,
                FLUX3_PUP,
                FIBO2,
                FIBO2_VLM,
                FIBO2_EDIT_VLM,
                FIBO2_HERETIC,
                QWEN_HERETIC,
                MOSS_BASE,
                MOSS_SFT,
                MOSS_KROMOSS,
                MOSS_TURBO,
                KREA2_RAW,
                KREA2_TURBO,
                KROMA,
                KROMA_BASE,
                KREA2_GENERAL,
                KREA2_IDENTITY,
                BLUEPIXEL,
                MINIMAX,
                PAN2,
                PAN2_REWRITER,
                INPAINT_MODEL,
                SAM,
                DEPTH,
                CONTROLNET,
                IP_ADAPTER,
                IMAGE_ENCODER,
                FACEID,
                INSIGHTFACE,
                REDUX,
            ]
        )
        yield c

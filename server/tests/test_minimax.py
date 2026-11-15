"""Phase 21: MiniMax-H3-Image (text-to-image, and edits from up to 16 images)."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from degas.families.base import SpecError, describe, spec_assets
from degas.families.minimax import MiniMax

from .conftest import MINIMAX, Harness
from .test_video import image, run, upload

SHA = "sha256:" + "a" * 64
T2I: dict[str, Any] = {
    "family": "minimax",
    "variant": "int8",
    "mode": "t2i",
    "model": {"path": MINIMAX["path"]},
    "params": {"prompt": "a lighthouse knitted from wool"},
}


def test_defaults_to_2k_with_no_sampler_settings() -> None:
    spec = MiniMax().validate(T2I)
    params = spec["params"]
    assert (params["width"], params["height"]) == (2048, 2048)
    assert set(params) == {"prompt", "width", "height", "seed"}
    assert (spec["loras"], spec["control"]) == ([], [])
    assert [(a["path"], a["kind"]) for a in spec_assets(spec)] == [(MINIMAX["path"], "model")]


def test_reads_the_source_and_15_references() -> None:
    (variant,) = describe(MiniMax())["variants"]
    assert (variant["modes"], variant["max_refs"], variant["min_gpu"]) == (
        ["t2i", "edit"],
        15,
        "A100",
    )
    size = variant["size_constraints"]
    assert size["multiple_of"] == 32
    assert all(
        w % 32 == 0 and h % 32 == 0 and w * h <= size["max_pixels"] for w, h in size["presets"]
    )
    spec = MiniMax().validate(
        {**T2I, "mode": "edit", "inputs": {"source": SHA, "refs": [SHA] * 15}}
    )
    assert len(spec["inputs"]["refs"]) == 15


def test_sizes_snap_to_multiples_of_32() -> None:
    spec = MiniMax().validate({**T2I, "params": {"prompt": "x", "width": 3000, "height": 2000}})
    assert (spec["params"]["width"], spec["params"]["height"]) == (2976, 1984)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mode": "i2i"}, "can't do 'i2i'"),
        ({"mode": "edit", "inputs": {}}, "Choose a source image"),
        ({"mode": "edit", "inputs": {"source": SHA, "refs": [SHA] * 16}}, "At most 15 images"),
        ({"loras": [{"path": "loras/minimax/x.safetensors"}]}, "doesn't take LoRAs"),
        ({"control": [{"kind": "depth"}]}, "doesn't take control units"),
        ({"params": {"prompt": "x", "width": 6272, "height": 6272}}, "pixel count"),
    ],
)
def test_minimax_validation(change: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        MiniMax().validate({**T2I, **change})


def test_an_edit_sends_the_source_then_the_references(client: TestClient, harness: Harness) -> None:
    src = upload(client, image(1200, 800))
    ref = upload(client, image(640, 640))
    spec = {
        **T2I,
        "mode": "edit",
        "params": {"prompt": "put the cat from <Picture 2> on the sofa in <Picture 1>"},
        "inputs": {"source": f"sha256:{src['sha256']}", "refs": [f"sha256:{ref['sha256']}"]},
    }
    done = run(client, spec)
    assert done["status"] == "done"
    # The source is fitted to the output, as in every edit; references keep their own size.
    assert harness.minimax.calls[-1] == {"mode": "edit", "images": [(2048, 2048), (640, 640)]}

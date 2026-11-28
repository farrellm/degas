"""Phase 22: PAN 2 (text- and image-to-video, with IFM's prompt rewriter)."""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from degas.families.base import SpecError, describe, spec_assets
from degas.families.pan2 import UPSAMPLER, Pan2

from .conftest import PAN2, PAN2_REWRITER, Harness
from .test_video import image, results, run, upload

SHA = "sha256:" + "a" * 64
# A caption in PAN 2's schema, for runs with the rewriter off.
CAPTION = json.dumps(
    {
        "video_style": "Photorealistic, one continuous shot.",
        "lighting": "Cold dawn light.",
        "perspective_view": "Low tracking view.",
        "subjects_lifecycle": [],
        "init_frame_visual_description": "A fox at the edge of a pine forest in snow.",
        "events": [],
        "quality": {},
    },
    separators=(",", ":"),
)
T2V: dict[str, Any] = {
    "family": "pan2",
    "variant": "int8",
    "mode": "t2v",
    "model": {"path": PAN2["path"]},
    "params": {"prompt": "a red fox trots through fresh snow", "seed": 3},
}


def test_defaults_follow_ifm() -> None:
    spec = Pan2().validate(T2V)
    params = spec["params"]
    assert (params["width"], params["height"]) == (1248, 704)
    assert (params["num_frames"], params["fps"], params["steps"]) == (121, 24, 50)
    assert (params["cfg"], params["shift"], params["upsample"]) == (2.5, 9.0, True)
    assert (spec["loras"], spec["control"], spec["inputs"]) == ([], [], {})


def test_upsampling_needs_the_rewriter() -> None:
    spec = Pan2().validate(T2V)
    assert PAN2_REWRITER["path"] == UPSAMPLER
    assert [(a["path"], a["kind"]) for a in spec_assets(spec)] == [
        (PAN2["path"], "model"),
        (UPSAMPLER, "upsampler"),
    ]
    plain = Pan2().validate({**T2V, "params": {"prompt": CAPTION, "upsample": False}})
    assert "upsampler" not in plain
    assert [a["path"] for a in spec_assets(plain)] == [PAN2["path"]]


def test_one_variant_that_extends_itself() -> None:
    family = describe(Pan2())
    (variant,) = family["variants"]
    assert (family["media"], family["extendable"]) == ("video", True)
    assert (variant["modes"], variant["min_gpu"]) == (["t2v", "i2v"], "A100")
    size = variant["size_constraints"]
    assert all(
        w % 32 == 0 and h % 32 == 0 and w * h <= size["max_pixels"] for w, h in size["presets"]
    )


def test_frames_and_size_snap() -> None:
    params = {"prompt": "x", "width": 1000, "height": 560, "num_frames": 100}
    spec = Pan2().validate({**T2V, "params": params})
    assert (spec["params"]["width"], spec["params"]["height"]) == (992, 544)
    assert spec["params"]["num_frames"] == 97  # 4k + 1
    longest = Pan2().validate({**T2V, "params": {"prompt": "x", "num_frames": 600}})
    assert longest["params"]["num_frames"] == 241  # 10 s at 24 fps: what fits on 40 GB


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mode": "flf2v"}, "can't do 'flf2v'"),
        ({"mode": "i2v", "inputs": {}}, "Choose a source image"),
        ({"loras": [{"path": "loras/pan2/x.safetensors"}]}, "doesn't take LoRAs"),
        ({"control": [{"kind": "depth"}]}, "doesn't take control units"),
        ({"params": {"prompt": "x", "negative_prompt": "y"}}, "Unknown parameters"),
        ({"params": {"prompt": "x", "width": 1248, "height": 1248}}, "pixel count"),
        ({"params": {"prompt": "a fox", "upsample": False}}, "needs a JSON caption"),
        ({"params": {"prompt": '{"video_style": "x"}', "upsample": False}}, "lacks lighting"),
    ],
)
def test_pan2_validation(change: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        Pan2().validate({**T2V, **change})


def test_a_caption_goes_through_compacted() -> None:
    spaced = json.dumps(json.loads(CAPTION), indent=2)
    spec = Pan2().validate({**T2V, "params": {"prompt": spaced, "upsample": False}})
    assert spec["params"]["prompt"] == CAPTION


def test_a_clip_keeps_the_rewritten_caption(client: TestClient, harness: Harness) -> None:
    done = run(client, T2V)
    (clip,) = results(client, done["id"])
    assert (clip["media_type"], clip["width"], clip["height"]) == ("video/mp4", 1248, 704)
    assert clip["caption"] == json.dumps({"video_style": T2V["params"]["prompt"]})
    assert harness.pan2.upsamplers == [UPSAMPLER]
    kept = client.post(f"/api/results/{clip['id']}/save").json()
    assert kept["config"]["caption"] == clip["caption"]


def test_image_to_video_and_extend(client: TestClient, harness: Harness) -> None:
    first = upload(client, image(600, 900))
    spec = {
        **T2V,
        "mode": "i2v",
        "params": {"prompt": CAPTION, "upsample": False, "width": 960, "height": 544},
        "inputs": {"source": f"sha256:{first['sha256']}"},
    }
    done = run(client, spec)
    # The portrait first frame is cropped to the clip's size.
    assert harness.pan2.sources == [(960, 544)]
    assert harness.pan2.upsamplers == [None]
    (clip,) = results(client, done["id"])
    assert clip["caption"] is None

    extended = client.post(f"/api/results/{clip['id']}/extend").json()["spec"]
    assert (extended["family"], extended["variant"], extended["mode"]) == ("pan2", "int8", "i2v")
    second = run(client, extended)
    assert len(results(client, second["id"])) == 2  # the continuation and the stitched chain

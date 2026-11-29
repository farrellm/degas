import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from degas.blobs import BlobStore
from degas.db import Database
from degas.drive import (
    FOLDER,
    DriveAuth,
    DriveAuthError,
    DriveIndexer,
    parse_sidecar,
    save_refresh_token,
)
from degas.drive.catalog import index_drive

# folder id → children
TREE: dict[str, list[dict[str, Any]]] = {
    "root": [{"id": "degas", "name": "degas", "mimeType": FOLDER}],
    "degas": [
        {"id": "models", "name": "models", "mimeType": FOLDER},
        {"id": "loras", "name": "loras", "mimeType": FOLDER},
        {"id": "pre", "name": "preprocessors", "mimeType": FOLDER},
        {"id": "cn", "name": "controlnets", "mimeType": FOLDER},
        {"id": "vae", "name": "vae", "mimeType": FOLDER},
        {"id": "cfg", "name": "configs", "mimeType": FOLDER},
        {"id": "ipa", "name": "ip_adapters", "mimeType": FOLDER},
        {"id": "enc", "name": "image_encoders", "mimeType": FOLDER},
        {"id": "ups", "name": "upsamplers", "mimeType": FOLDER},
        {"id": "tes", "name": "text_encoders", "mimeType": FOLDER},
        {"id": "junk", "name": "notes.txt", "mimeType": "text/plain"},
    ],
    "models": [
        {"id": "m-sdxl", "name": "sdxl", "mimeType": FOLDER},
        {"id": "m-wan", "name": "wan22", "mimeType": FOLDER},
        {"id": "m-f3", "name": "flux3", "mimeType": FOLDER},
    ],
    "m-f3": [{"id": "f3", "name": "flux-3-image-klein-base", "mimeType": FOLDER}],
    "f3": [
        {"id": "f3i", "name": "modular_model_index.json", "mimeType": "x", "size": "2"},
        {"id": "f3t", "name": "transformer", "mimeType": FOLDER},
    ],
    "f3t": [{"id": "f3w", "name": "model.safetensors", "mimeType": "x", "size": "20"}],
    "ups": [{"id": "ups-f3", "name": "flux3", "mimeType": FOLDER}],
    "ups-f3": [{"id": "pup", "name": "flux-3-image-klein-pup", "mimeType": FOLDER}],
    "pup": [
        {"id": "pc", "name": "config.json", "mimeType": "application/json", "size": "1"},
        {"id": "pw", "name": "model.safetensors", "mimeType": "x", "size": "18"},
    ],
    "tes": [{"id": "tes-fb", "name": "fibo2", "mimeType": FOLDER}],
    "tes-fb": [{"id": "her", "name": "Qwen3-VL-4B-Heretic", "mimeType": FOLDER}],
    "her": [
        {"id": "hc", "name": "config.json", "mimeType": "application/json", "size": "1"},
        {"id": "hw", "name": "model-00001-of-00002.safetensors", "mimeType": "x", "size": "5"},
        {"id": "hx", "name": "model-00002-of-00002.safetensors", "mimeType": "x", "size": "4"},
    ],
    "m-sdxl": [
        {
            "id": "f1",
            "name": "studio.safetensors",
            "mimeType": "application/octet-stream",
            "size": "6938040682",
            "modifiedTime": "2026-09-01T00:00:00Z",
            "md5Checksum": "abc",
        },
        {"id": "f2", "name": "studio.yaml", "mimeType": "text/yaml", "size": "10"},
    ],
    "m-wan": [{"id": "d-5b", "name": "ti2v-5b", "mimeType": FOLDER}],
    "d-5b": [
        {"id": "mi", "name": "model_index.json", "mimeType": "application/json", "size": "5"},
        {"id": "sub", "name": "transformer", "mimeType": FOLDER},
    ],
    "pre": [
        {"id": "sam3", "name": "sam3", "mimeType": FOLDER},
        {"id": "dwpose", "name": "dwpose", "mimeType": FOLDER},
    ],
    "dwpose": [
        {"id": "dw1", "name": "yolox_l.onnx", "mimeType": "x", "size": "200"},
        {"id": "dw2", "name": "dw-ll_ucoco_384.onnx", "mimeType": "x", "size": "100"},
    ],
    "cn": [{"id": "cn-sdxl", "name": "sdxl", "mimeType": FOLDER}],
    "cn-sdxl": [
        {"id": "cn1", "name": "depth-xl", "mimeType": FOLDER},
        {"id": "cn2", "name": "canny.safetensors", "mimeType": "x", "size": "2500"},
        {"id": "cn2y", "name": "canny.yaml", "mimeType": "text/yaml"},
    ],
    "cn1": [
        {"id": "cnc", "name": "config.json", "mimeType": "application/json", "size": "4"},
        {"id": "cnw", "name": "diffusion_pytorch_model.safetensors", "mimeType": "x", "size": "5"},
    ],
    "vae": [{"id": "vae-sdxl", "name": "sdxl", "mimeType": FOLDER}],
    "vae-sdxl": [{"id": "fix", "name": "sdxl-vae-fp16-fix", "mimeType": FOLDER}],
    "fix": [
        {"id": "fc", "name": "config.json", "mimeType": "application/json", "size": "6"},
        {"id": "fw", "name": "diffusion_pytorch_model.safetensors", "mimeType": "x", "size": "50"},
    ],
    "ipa": [{"id": "ipa-sdxl", "name": "sdxl", "mimeType": FOLDER}],
    "ipa-sdxl": [
        {
            "id": "ip1",
            "name": "ip-adapter-plus_sdxl_vit-h.safetensors",
            "mimeType": "x",
            "size": "8",
        }
    ],
    "enc": [{"id": "enc-sdxl", "name": "sdxl", "mimeType": FOLDER}],
    "enc-sdxl": [{"id": "vith", "name": "clip-vit-h-14", "mimeType": FOLDER}],
    "vith": [
        {"id": "vc", "name": "config.json", "mimeType": "application/json", "size": "1"},
        {"id": "vw", "name": "model.safetensors", "mimeType": "x", "size": "90"},
    ],
    "cfg": [{"id": "cfg-sdxl", "name": "sdxl", "mimeType": FOLDER}],
    "cfg-sdxl": [{"id": "base", "name": "stable-diffusion-xl-base-1.0", "mimeType": FOLDER}],
    "base": [
        {"id": "bi", "name": "model_index.json", "mimeType": "application/json", "size": "2"},
        {"id": "bt", "name": "tokenizer", "mimeType": FOLDER},
    ],
    "bt": [{"id": "bv", "name": "vocab.json", "mimeType": "application/json", "size": "8"}],
    "sam3": [
        {"id": "sc", "name": "config.json", "mimeType": "application/json", "size": "7"},
        {"id": "sw", "name": "model.safetensors", "mimeType": "x", "size": "3000"},
    ],
    "sub": [{"id": "w", "name": "weights.safetensors", "mimeType": "x", "size": "1000"}],
    "loras": [{"id": "l-sdxl", "name": "sdxl", "mimeType": FOLDER}],
    "l-sdxl": [
        {"id": "l1", "name": "film.safetensors", "mimeType": "application/octet-stream"},
        {"id": "l1y", "name": "film.yaml", "mimeType": "text/yaml", "md5Checksum": "y1"},
        {"id": "l1p", "name": "film-sample.jpg", "mimeType": "image/jpeg", "md5Checksum": "p1"},
        {"id": "l2", "name": "detail.safetensors", "mimeType": "application/octet-stream"},
        {"id": "l2p", "name": "detail.png", "mimeType": "image/png", "md5Checksum": "p2"},
    ],
}

# file id → content (alt=media downloads)
CONTENT = {
    "f2": b"label: Studio XL v10\n",
    "l1y": b"label: Film Grain v3\ntrigger_words: [filmgrain]\ndefault_weight: 0.8\n"
    b"preview: film-sample.jpg\nbogus: 1\n",
    "l1p": b"jpeg bytes",
    "l2p": b"png bytes",
    "cn2y": b"label: Canny XL\ncontrol: canny\n",
}
downloads: list[str] = []


def drive_api(request: httpx2.Request) -> httpx2.Response:
    if request.url.host == "oauth2.googleapis.com":
        body = dict(x.split("=") for x in request.content.decode().split("&"))
        if body["refresh_token"] != "refresh-1":
            return httpx2.Response(400, json={"error": "invalid_grant"})
        return httpx2.Response(200, json={"access_token": "access-1", "expires_in": 3600})
    assert request.headers["authorization"] == "Bearer access-1"
    if request.url.params.get("alt") == "media":
        file_id = request.url.path.rsplit("/", 1)[1]
        downloads.append(file_id)
        return httpx2.Response(200, content=CONTENT[file_id])
    q = request.url.params["q"]
    parent = q.split("'")[1]
    files = TREE.get(parent, [])
    if "name = '" in q:
        name = q.split("name = '")[1].split("'")[0]
        files = [f for f in files if f["name"] == name]
    return httpx2.Response(200, json={"files": files})


@pytest.fixture
def auth(tmp_path: Path) -> DriveAuth:
    client = tmp_path / "client.json"
    client.write_text(json.dumps({"installed": {"client_id": "id", "client_secret": "s"}}))
    token = tmp_path / "token.json"
    save_refresh_token(token, "refresh-1")
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(drive_api))
    return DriveAuth(client, token, http=http)


async def test_access_token_is_cached(auth: DriveAuth) -> None:
    first = await auth.access_token()
    assert first.token == "access-1"
    assert await auth.access_token() is first
    assert first.expiry_rfc3339.endswith("Z")


async def test_revoked_refresh_token(auth: DriveAuth) -> None:
    save_refresh_token(auth.token_file, "revoked")
    with pytest.raises(DriveAuthError):
        await auth.access_token()
    assert auth.error is not None
    assert auth.token_file.stat().st_mode & 0o077 == 0


async def test_scan(auth: DriveAuth) -> None:
    indexer = DriveIndexer(
        auth, "degas", http=httpx2.AsyncClient(transport=httpx2.MockTransport(drive_api))
    )
    assets = {a["path"]: a for a in await indexer.scan()}
    assert set(assets) == {
        "models/sdxl/studio.safetensors",
        "models/wan22/ti2v-5b",
        "loras/sdxl/film.safetensors",
        "loras/sdxl/detail.safetensors",
        "preprocessors/sam3",
        "preprocessors/dwpose",
        "controlnets/sdxl/depth-xl",
        "controlnets/sdxl/canny.safetensors",
        "vae/sdxl/sdxl-vae-fp16-fix",
        "configs/sdxl/stable-diffusion-xl-base-1.0",
        "ip_adapters/sdxl/ip-adapter-plus_sdxl_vit-h.safetensors",
        "image_encoders/sdxl/clip-vit-h-14",
        "models/flux3/flux-3-image-klein-base",
        "upsamplers/flux3/flux-3-image-klein-pup",
        "text_encoders/fibo2/Qwen3-VL-4B-Heretic",
    }
    flux3 = assets["models/flux3/flux-3-image-klein-base"]
    assert (flux3["kind"], flux3["family"], flux3["size"]) == ("model", "flux3", 22)
    pup = assets["upsamplers/flux3/flux-3-image-klein-pup"]
    assert (pup["kind"], pup["family"], pup["size"]) == ("upsampler", "flux3", 19)
    heretic = assets["text_encoders/fibo2/Qwen3-VL-4B-Heretic"]
    assert (heretic["kind"], heretic["family"], heretic["size"]) == ("text_encoder", "fibo2", 10)
    assert assets["preprocessors/dwpose"]["size"] == 300
    ipa = assets["ip_adapters/sdxl/ip-adapter-plus_sdxl_vit-h.safetensors"]
    assert (ipa["kind"], ipa["family"]) == ("ip_adapter", "sdxl")
    encoder = assets["image_encoders/sdxl/clip-vit-h-14"]
    assert (encoder["kind"], encoder["family"], encoder["size"]) == ("image_encoder", "sdxl", 91)
    vae = assets["vae/sdxl/sdxl-vae-fp16-fix"]
    assert (vae["kind"], vae["family"], vae["size"]) == ("vae", "sdxl", 56)
    config = assets["configs/sdxl/stable-diffusion-xl-base-1.0"]
    assert (config["kind"], config["family"], config["size"]) == ("config", "sdxl", 10)
    depth = assets["controlnets/sdxl/depth-xl"]
    assert (depth["kind"], depth["family"], depth["size"]) == ("controlnet", "sdxl", 9)
    sam = assets["preprocessors/sam3"]
    assert (sam["kind"], sam["family"], sam["size"]) == ("preprocessor", None, 3007)
    model = assets["models/sdxl/studio.safetensors"]
    assert (model["family"], model["kind"], model["size"]) == ("sdxl", "model", 6938040682)
    assert model["md5"] == "abc"
    assert assets["models/wan22/ti2v-5b"]["family"] == "wan22"
    assert assets["models/wan22/ti2v-5b"]["size"] == 1005  # includes transformer/
    assert assets["loras/sdxl/film.safetensors"]["kind"] == "lora"


async def test_scan_missing_root(auth: DriveAuth) -> None:
    indexer = DriveIndexer(
        auth, "elsewhere", http=httpx2.AsyncClient(transport=httpx2.MockTransport(drive_api))
    )
    with pytest.raises(Exception, match="not found"):
        await indexer.scan()


async def test_sidecars_and_previews(auth: DriveAuth) -> None:
    indexer = DriveIndexer(
        auth, "degas", http=httpx2.AsyncClient(transport=httpx2.MockTransport(drive_api))
    )
    stored: dict[str, bytes] = {}

    def store(data: bytes, media_type: str) -> str:
        sha = f"sha-{len(stored)}-{media_type}"
        stored[sha] = data
        return sha

    downloads.clear()
    assets = await indexer.scan()
    await indexer.enrich(assets, {}, store)
    by_path = {a["path"]: a for a in assets}
    film = by_path["loras/sdxl/film.safetensors"]
    assert film["sidecar"] == {
        "label": "Film Grain v3",
        "trigger_words": ["filmgrain"],
        "default_weight": 0.8,
        "preview": "film-sample.jpg",
    }
    # The sidecar names the preview; otherwise it is the image with the same name.
    assert stored[film["preview_thumb"]] == b"jpeg bytes"
    detail = by_path["loras/sdxl/detail.safetensors"]
    assert detail["sidecar"] is None
    assert stored[detail["preview_thumb"]] == b"png bytes"
    model = by_path["models/sdxl/studio.safetensors"]
    assert (model["sidecar"], model["preview_thumb"]) == ({"label": "Studio XL v10"}, None)
    canny = by_path["controlnets/sdxl/canny.safetensors"]
    assert canny["sidecar"] == {"label": "Canny XL", "control": "canny"}
    assert sorted(downloads) == ["cn2y", "f2", "l1p", "l1y", "l2p"]

    # A rescan reuses unchanged sidecars and previews without downloading them again.
    downloads.clear()
    again = await indexer.scan()
    await indexer.enrich(again, by_path, store)
    assert downloads == []
    assert {a["path"]: a["preview_thumb"] for a in again} == {
        a["path"]: a["preview_thumb"] for a in assets
    }

    # Sidecars parsed by an older `parse_sidecar` are parsed again.
    downloads.clear()
    stale = {p: {**a, "sidecar_rev": a["sidecar_rev"] and a["sidecar_rev"].split(":", 1)[1]}
             for p, a in by_path.items()}  # fmt: skip
    again = await indexer.scan()
    await indexer.enrich(again, stale, store)
    assert sorted(downloads) == ["cn2y", "f2", "l1y"]


async def test_index_drive_stores_sidecars_and_previews(auth: DriveAuth, tmp_path: Path) -> None:
    # `degas rescan` once stored a bare scan, which wiped every sidecar and preview.
    indexer = DriveIndexer(
        auth, "degas", http=httpx2.AsyncClient(transport=httpx2.MockTransport(drive_api))
    )
    db = Database(tmp_path / "degas.sqlite")
    blobs = BlobStore(tmp_path)
    blobs.ensure()
    assert await index_drive(db, blobs, indexer) == 15
    film = {a["path"]: a for a in db.list_assets(kind="lora")}["loras/sdxl/film.safetensors"]
    assert film["sidecar"] is not None
    assert film["sidecar"]["label"] == "Film Grain v3"
    assert film["preview_thumb"] is not None
    db.close()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", {}),
        ("trigger_words: 'a, b ,'\n", {"trigger_words": ["a", "b"]}),
        ("label: 3\ndefault_weight: true\n", {"label": "3"}),
        (
            "pair: {high: h.safetensors, low: l.safetensors}\nvariants: [t2v-a14b]\n",
            {"pair": {"high": "h.safetensors", "low": "l.safetensors"}, "variants": ["t2v-a14b"]},
        ),
        ("purpose: face\n", {"purpose": "face"}),
        ("purpose: style\n", {}),
    ],
)
def test_parse_sidecar(text: str, expected: dict[str, Any]) -> None:
    assert parse_sidecar(text) == expected


def test_parse_sidecar_rejects_non_mappings() -> None:
    with pytest.raises(ValueError, match="mapping"):
        parse_sidecar("- a\n- b\n")

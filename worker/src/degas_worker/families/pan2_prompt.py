"""PAN 2's prompt rewriter: what Qwen3.5-9B is asked, and how its answer becomes the caption the
pipeline reads. Torch-free, so it's unit-tested.

The instructions (`pan2_rewriter.txt`) are IFM's `inference/pan-prompt-rewriter/system_prompt.md`
from https://github.com/ifm-ai/PAN2 (Apache-2.0), as released. They ask for one JSON object,
`{"refined_prompt": "<the positive caption, serialized as compact JSON>"}`, whose caption has
seven keys in a fixed order, timed over the clip's duration. The request follows their input
contract: JSON with `original_prompt` and `duration_sec`, and the first frame as an image in
image-to-video. The negative is the pipeline's own, PAN 2's fixed one fitted to the duration.
"""

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

SYSTEM_PROMPT = (Path(__file__).with_name("pan2_rewriter.txt")).read_text(encoding="utf-8")
# The positive caption's keys, in the order the instructions require.
FIELDS = (
    "video_style",
    "lighting",
    "perspective_view",
    "subjects_lifecycle",
    "init_frame_visual_description",
    "events",
    "quality",
)
# IFM's sampling (inference/prompts_rewritter.py).
TEMPERATURE = 0.2
TOP_P = 0.9
FIRST_FRAME = "The attached image is the exact first visible frame for this image-to-video rewrite."
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def duration_sec(num_frames: int, fps: float) -> float:
    """The clip's length as the instructions take it: a positive number with at most one
    decimal place. The pipeline's negative spans `(num_frames - 1) / fps`."""
    return max(0.1, round((num_frames - 1) / fps, 1))


def messages(
    prompt: str, duration: float, image: Image.Image | None = None
) -> list[dict[str, Any]]:
    """The chat for one rewrite: IFM's instructions as the system turn, then the request."""
    request = json.dumps(
        {"original_prompt": prompt.strip(), "duration_sec": duration}, ensure_ascii=False
    )
    if image is None:
        user: Any = request
    else:
        user = [{"type": "image"}, {"type": "text", "text": f"{FIRST_FRAME}\n\n{request}"}]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_caption(answer: str) -> str:
    """The positive caption in the rewriter's answer, as compact JSON with its keys in order.

    The answer should be `{"refined_prompt": "<caption JSON>"}`; a caption given as an object
    rather than a string, a bare caption, or one in a Markdown fence are taken too. Raises
    ValueError if there's no caption with all seven keys, as when the model ran out of tokens.
    """
    text = _FENCE.sub("", answer.strip())
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        # Text around the object: take the outermost braces.
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"The rewriter didn't answer with JSON: {text[:200]!r}") from None
        try:
            record = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"The rewriter didn't answer with JSON: {text[:200]!r}") from e
    if isinstance(record, dict) and "refined_prompt" in record:
        record = record["refined_prompt"]
    if isinstance(record, str):
        try:
            record = json.loads(record)
        except json.JSONDecodeError as e:
            raise ValueError(f"The caption isn't JSON: {record[:200]!r}") from e
    if not isinstance(record, dict):
        raise ValueError(f"The caption isn't a JSON object: {str(record)[:200]!r}")
    missing = [name for name in FIELDS if name not in record]
    if missing:
        raise ValueError(f"The caption lacks {', '.join(missing)}")
    caption = {name: record[name] for name in FIELDS}
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))

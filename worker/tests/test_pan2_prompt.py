import json

import pytest
from PIL import Image

from degas_worker.families.pan2_prompt import (
    FIELDS,
    SYSTEM_PROMPT,
    duration_sec,
    messages,
    parse_caption,
)

CAPTION = {
    "video_style": "Photorealistic, one continuous shot.",
    "lighting": "Cold dawn light.",
    "perspective_view": "Low tracking view.",
    "subjects_lifecycle": [
        {"subject_id": "<|Subject1|>", "display_name": "Red fox", "subject_attribute": "lean"}
    ],
    "init_frame_visual_description": "A fox stands at the edge of a pine forest in snow.",
    "events": [
        {
            "event_index": 0,
            "time_range_sec": "0 to 5",
            "event_description": "The fox trots forward, kicking up snow.",
            "camera_motion": [{"time_range_sec": "0 to 5", "camera_motion": ["track_right"]}],
            "contained_actions": [{"time_range_sec": "0 to 5", "action": "<|Subject1|> trots"}],
        }
    ],
    "quality": {"video_quality": "sharp", "text_logos_overlays": None, "artifacts": None},
}
COMPACT = json.dumps(CAPTION, ensure_ascii=False, separators=(",", ":"))


def test_the_instructions_are_ifms() -> None:
    assert SYSTEM_PROMPT.startswith("# Video prompt rewriter\n")
    assert "refined_prompt" in SYSTEM_PROMPT
    assert "## Positive caption schema" in SYSTEM_PROMPT


def test_duration_has_one_decimal() -> None:
    assert duration_sec(121, 24) == 5.0
    assert duration_sec(49, 24) == 2.0
    assert duration_sec(97, 24) == 4.0
    assert duration_sec(81, 16) == 5.0
    assert duration_sec(17, 30) == 0.5
    assert duration_sec(101, 24) == 4.2


def test_text_request() -> None:
    system, user = messages("  a fox in snow ", 5.0)
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert json.loads(user["content"]) == {"original_prompt": "a fox in snow", "duration_sec": 5.0}


def test_image_request_puts_the_first_frame_before_the_text() -> None:
    _, user = messages("the fox runs off", 4.0, Image.new("RGB", (8, 8)))
    image, text = user["content"]
    assert image == {"type": "image"}
    assert text["text"].startswith("The attached image is the exact first visible frame")
    assert '"duration_sec": 4.0' in text["text"]


@pytest.mark.parametrize(
    "answer",
    [
        json.dumps({"refined_prompt": COMPACT}),  # as asked: the caption as a JSON string
        json.dumps({"refined_prompt": CAPTION}),  # a nested object
        json.dumps(CAPTION, indent=2),  # the bare caption
        "```json\n" + json.dumps({"refined_prompt": COMPACT}) + "\n```",
        "Here it is:\n" + json.dumps({"refined_prompt": COMPACT}) + "\nDone.",
    ],
)
def test_parses_the_caption(answer: str) -> None:
    assert parse_caption(answer) == COMPACT


def test_keeps_the_schema_order_and_drops_extra_keys() -> None:
    shuffled = {"extra": 1, **dict(reversed(list(CAPTION.items())))}
    caption = json.loads(parse_caption(json.dumps({"refined_prompt": json.dumps(shuffled)})))
    assert tuple(caption) == FIELDS


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (json.dumps({"refined_prompt": '{"video_style": "cut off'}), "isn't JSON"),
        ("I can't help with that.", "didn't answer with JSON"),
        (json.dumps({"refined_prompt": ["x"]}), "isn't a JSON object"),
        (json.dumps({"refined_prompt": {"video_style": "x"}}), "lacks lighting"),
    ],
)
def test_refuses_what_isnt_a_caption(answer: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_caption(answer)

"""Tests for vision_analyze crop=/shrink (Evan, 2026-12-05).

Covers:
  1. The ``crop`` parameter on the vision_analyze schema (default 'shrink',
     13 compass directions).
  2. The compass-box math (800×800 centered on a 5-row × 3-column grid).
  3. ``_apply_vision_crop_shrink``: shrink default warns and fits 800×800;
     a direction crops at full resolution; tiny images pass through untouched;
     unknown directions raise.
  4. The legacy aux-LLM path sends the processed image (crop or shrink) and
     includes the shrink note in the result.
  5. The native fast path embeds the processed image and surfaces the shrink
     note in the envelope text.
  6. Stale temp-file pruning never touches the current image.
  7. The image_too_large recovery never retries without the image (parts are
     re-encoded, never removed; unshrinkable ⇒ no retry).
"""
import base64
import io
import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from tools.vision_tools import (
    VISION_ANALYZE_SCHEMA,
    _apply_vision_crop_shrink,
    _crop_box_for_direction,
    _handle_vision_analyze,
    _prune_stale_vision_temp_files,
    _vision_analyze_native,
    vision_analyze_tool,
)

CROP_DIRECTIONS = {
    "NW", "N", "NE", "E", "SE", "S", "SW", "W", "Center",
    "WNW", "WSW", "ESE", "ENE",
}


def make_grid_png(path: Path, width: int = 2400, height: int = 3200) -> Path:
    """Write a PNG where each 800×800 cell has a unique flat color.

    Color formula: (60 * (x // 800), 40 * (y // 800), 100) — lossless PNG so
    crops can be verified pixel-exactly.
    """
    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = (60 * (x // 800), 40 * (y // 800), 100)
    img.save(path, format="PNG")
    return path


def decode_data_url(data_url: str) -> Image.Image:
    assert data_url.startswith("data:")
    header, _, b64 = data_url.partition(",")
    assert header.startswith("data:")
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw))


class TestCropSchema:
    def test_schema_has_crop_param_with_default_shrink(self):
        props = VISION_ANALYZE_SCHEMA["parameters"]["properties"]
        assert "crop" in props
        crop = props["crop"]
        assert crop.get("default") == "shrink"
        assert crop["type"] == "string"

    def test_schema_enum_matches_the_13_directions_plus_shrink(self):
        crop = VISION_ANALYZE_SCHEMA["parameters"]["properties"]["crop"]
        assert set(crop["enum"]) == CROP_DIRECTIONS | {"shrink"}
        assert len(crop["enum"]) == 14

    def test_required_params_unchanged(self):
        required = VISION_ANALYZE_SCHEMA["parameters"]["required"]
        assert required == ["image_url", "question"]


class TestCropBoxMath:
    def test_west_edge_5_rows_2400x4000(self):
        # NW / WNW / W / WSW / SW down the W edge (left column).
        assert _crop_box_for_direction("NW", 2400, 4000) == (0, 0, 800, 800)
        assert _crop_box_for_direction("WNW", 2400, 4000) == (0, 800, 800, 1600)
        assert _crop_box_for_direction("W", 2400, 4000) == (0, 1600, 800, 2400)
        assert _crop_box_for_direction("WSW", 2400, 4000) == (0, 2400, 800, 3200)
        assert _crop_box_for_direction("SW", 2400, 4000) == (0, 3200, 800, 4000)

    def test_east_edge_5_rows_2400x4000(self):
        assert _crop_box_for_direction("NE", 2400, 4000) == (1600, 0, 2400, 800)
        assert _crop_box_for_direction("ENE", 2400, 4000) == (1600, 800, 2400, 1600)
        assert _crop_box_for_direction("E", 2400, 4000) == (1600, 1600, 2400, 2400)
        assert _crop_box_for_direction("ESE", 2400, 4000) == (1600, 2400, 2400, 3200)
        assert _crop_box_for_direction("SE", 2400, 4000) == (1600, 3200, 2400, 4000)

    def test_middle_column(self):
        assert _crop_box_for_direction("N", 2400, 4000) == (800, 0, 1600, 800)
        assert _crop_box_for_direction("Center", 2400, 4000) == (800, 1600, 1600, 2400)
        assert _crop_box_for_direction("S", 2400, 4000) == (800, 3200, 1600, 4000)

    def test_boxes_are_800x800_when_image_is_large_enough(self):
        for d in CROP_DIRECTIONS:
            l, t, r, b = _crop_box_for_direction(d, 2400, 4000)
            assert (r - l, b - t) == (800, 800)

    def test_clamped_on_small_image(self):
        # 500×400 image: never out-of-bounds; box covers the whole image.
        l, t, r, b = _crop_box_for_direction("NW", 500, 400)
        assert l >= 0 and t >= 0 and r <= 500 and b <= 400


class TestApplyCropShrink:
    def test_shrink_default_fits_800_and_warns(self, tmp_path):
        src = make_grid_png(tmp_path / "big.png", 1600, 1200)
        out, warning = _apply_vision_crop_shrink(src, "image/png", "shrink")
        assert out != src
        with Image.open(out) as img:
            assert max(img.size) <= 800
            assert img.size == (800, 600)  # aspect preserved (4:3)
        assert warning is not None
        assert "%" in warning and "shrunk" in warning

    def test_shrink_small_image_passthrough_no_warning(self, tmp_path):
        src = make_grid_png(tmp_path / "small.png", 400, 300)
        out, warning = _apply_vision_crop_shrink(src, "image/png", "shrink")
        assert out == src
        assert warning is None

    def test_crop_nw_full_res_800x800(self, tmp_path):
        src = make_grid_png(tmp_path / "grid.png", 2400, 3200)
        out, warning = _apply_vision_crop_shrink(src, "image/png", "NW")
        assert out != src
        with Image.open(out) as img:
            assert img.size == (800, 800)
            # Top-left cell color.
            assert img.getpixel((400, 400)) == (0, 0, 100)
        assert warning is None

    def test_crop_center_full_res_800x800(self, tmp_path):
        src = make_grid_png(tmp_path / "grid.png", 2400, 3200)
        out, _ = _apply_vision_crop_shrink(src, "image/png", "Center")
        with Image.open(out) as img:
            assert img.size == (800, 800)
            # Center cell = x band 1 (60), y band 2 (80).
            assert img.getpixel((400, 400)) == (60, 80, 100)

    def test_crop_s_full_res_800x800(self, tmp_path):
        src = make_grid_png(tmp_path / "grid.png", 2400, 3200)
        out, _ = _apply_vision_crop_shrink(src, "image/png", "S")
        with Image.open(out) as img:
            assert img.size == (800, 800)
            # Bottom-center cell = x band 1 (60), y band 3 (120).
            assert img.getpixel((400, 400)) == (60, 120, 100)

    def test_unknown_direction_raises(self, tmp_path):
        src = make_grid_png(tmp_path / "grid.png")
        with pytest.raises(ValueError, match="Unknown crop"):
            _apply_vision_crop_shrink(src, "image/png", "BOGUS")


class TestVisionToolCropLegacy:
    def _mock_llm(self, text="A test analysis"):
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = text
        mock_response.choices = [mock_choice]
        return mock_response

    @pytest.mark.asyncio
    async def test_crop_nw_sends_800x800_full_res_region(self, tmp_path):
        src = make_grid_png(tmp_path / "grid.png")
        with patch(
            "tools.vision_tools.async_call_llm",
            new_callable=AsyncMock,
            return_value=self._mock_llm(),
        ) as mock_llm:
            result = json.loads(
                await vision_analyze_tool(str(src), "describe", crop="NW")
            )
        assert result["success"] is True
        assert "note" not in result
        sent = mock_llm.await_args.kwargs["messages"][0]["content"][1]
        img = decode_data_url(sent["image_url"]["url"])
        assert img.size == (800, 800)
        assert img.getpixel((400, 400)) == (0, 0, 100)

    @pytest.mark.asyncio
    async def test_default_shrink_warns_and_fits_800(self, tmp_path):
        src = make_grid_png(tmp_path / "wide.png", 1600, 1200)
        with patch(
            "tools.vision_tools.async_call_llm",
            new_callable=AsyncMock,
            return_value=self._mock_llm(),
        ) as mock_llm:
            result = json.loads(
                await vision_analyze_tool(str(src), "describe")
            )
        assert result["success"] is True
        assert "note" in result and "shrunk" in result["note"]
        sent = mock_llm.await_args.kwargs["messages"][0]["content"][1]
        img = decode_data_url(sent["image_url"]["url"])
        assert max(img.size) <= 800

    @pytest.mark.asyncio
    async def test_small_image_default_no_warning(self, tmp_path):
        src = make_grid_png(tmp_path / "small.png", 400, 300)
        with patch(
            "tools.vision_tools.async_call_llm",
            new_callable=AsyncMock,
            return_value=self._mock_llm(),
        ):
            result = json.loads(await vision_analyze_tool(str(src), "describe"))
        assert result["success"] is True
        assert "note" not in result


class TestVisionToolCropNative:
    @pytest.mark.asyncio
    async def test_native_crop_embeds_full_res_region(self, tmp_path):
        src = make_grid_png(tmp_path / "grid.png")
        envelope = await _vision_analyze_native(str(src), "What is here?", crop="NW")
        assert envelope["_multimodal"] is True
        img_url = envelope["content"][1]["image_url"]["url"]
        img = decode_data_url(img_url)
        assert img.size == (800, 800)
        assert img.getpixel((400, 400)) == (0, 0, 100)
        # Crop mode: no shrink note.
        assert "Note:" not in envelope["content"][0]["text"]

    @pytest.mark.asyncio
    async def test_native_default_shrink_warns_in_envelope(self, tmp_path):
        src = make_grid_png(tmp_path / "wide.png", 1600, 1200)
        envelope = await _vision_analyze_native(str(src), "What is here?")
        assert "Note: Image shrunk by" in envelope["content"][0]["text"]
        assert "shrunk" in envelope["text_summary"]
        img_url = envelope["content"][1]["image_url"]["url"]
        img = decode_data_url(img_url)
        assert max(img.size) <= 800

    @pytest.mark.asyncio
    async def test_handler_rejects_unknown_crop_without_llm(self, tmp_path):
        with patch(
            "tools.vision_tools.async_call_llm",
            new_callable=AsyncMock,
        ) as mock_llm:
            result = json.loads(
                await _handle_vision_analyze(
                    {"image_url": "x", "question": "q", "crop": "BOGUS"}
                )
            )
        assert result["success"] is False
        assert "Unknown crop" in result["error"]
        mock_llm.assert_not_awaited()


class TestPruneStaleVisionTempFiles:
    def test_prunes_stale_but_keeps_current_and_fresh(self, tmp_path):
        current = tmp_path / "temp_image_current.img"
        stale = tmp_path / "temp_image_stale.img"
        fresh = tmp_path / "temp_image_fresh.img"
        for p in (current, stale, fresh):
            p.write_bytes(b"x")
        old = time.time()
        os.utime(stale, (old - 4000, old - 4000))

        with patch("tools.vision_tools.get_hermes_dir", return_value=tmp_path):
            removed = _prune_stale_vision_temp_files(current)

        assert removed == 1
        assert current.exists()
        assert fresh.exists()
        assert not stale.exists()

    def test_keeps_current_even_when_stale(self, tmp_path):
        current = tmp_path / "temp_image_current.img"
        current.write_bytes(b"x")
        old = time.time() - 4000
        os.utime(current, (old, old))
        with patch("tools.vision_tools.get_hermes_dir", return_value=tmp_path):
            removed = _prune_stale_vision_temp_files(current)
        assert removed == 0
        assert current.exists()


class TestNoImagelessRetryGuard:
    """image_too_large recovery must never retry without the image."""

    def _data_url(self, img: Image.Image, fmt="PNG") -> str:
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def _image_part_count(self, messages):
        count = 0
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in (
                        "image", "image_url", "input_image",
                    ):
                        count += 1
        return count

    def test_shrink_keeps_image_parts_never_removes(self):
        from agent.conversation_compression import try_shrink_image_parts_in_messages

        img = Image.new("RGB", (8500, 100), (200, 100, 50))  # over 8000px side
        data_url = self._data_url(img)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}]
        before = self._image_part_count(messages)

        changed = try_shrink_image_parts_in_messages(
            messages, max_dimension=8000,
        )

        assert changed is True
        assert self._image_part_count(messages) == before == 1
        new_url = messages[0]["content"][0]["image_url"]["url"]
        assert new_url != data_url
        with Image.open(io.BytesIO(base64.b64decode(new_url.partition(",")[2]))) as out:
            assert max(out.size) <= 8000

    def test_unshrinkable_returns_false_no_retry(self):
        from agent.conversation_compression import try_shrink_image_parts_in_messages

        img = Image.new("RGB", (8500, 100), (0, 0, 0))
        data_url = self._data_url(img)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}]

        # Force the resizer to return an over-cap blob → unshrinkable.
        def noop_resize(image_path, mime_type=None, max_base64_bytes=0, max_dimension=None):
            return data_url

        with patch(
            "tools.vision_tools._resize_image_for_vision", side_effect=noop_resize,
        ):
            changed = try_shrink_image_parts_in_messages(
                messages, max_dimension=8000,
            )

        assert changed is False  # caller surfaces original error, no retry
        assert self._image_part_count(messages) == 1  # image still present

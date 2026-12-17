"""Golden unit tests for POST /v1/ocr/slides and SlideOcrService (Plan 03)."""

from __future__ import annotations

import asyncio
import io
import unicodedata

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.auth.service_auth import verify_service_token
from src.main import app
from src.schemas.ocr import OcrSlideInput, OcrSlidesRequest
from src.services.ocr import (
    OCR_ENGINE_NAME,
    SlideOcrService,
    compute_arabic_char_ratio,
    extract_detected_numbers,
    normalize_arabic_indic_digits,
    normalize_display_text,
)
from src.services.workload import WorkloadAdmission, WorkloadOverloadedError


def _make_png_bytes(color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeFetchClient:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads

    async def get_bytes(
        self, url: str, max_bytes: int, allowed_content_prefixes: tuple[str, ...] = ()
    ) -> bytes:
        assert max_bytes == 8 * 1024 * 1024
        assert allowed_content_prefixes == ("image/",)
        if url not in self._payloads:
            raise ValueError(f"missing fixture for {url}")
        return self._payloads[url]


def test_arabic_indic_digit_normalization_and_display_nfc() -> None:
    raw = "نمو الاستثمار الجريء بنسبة ١٢٫٥٪ إلى ٣٥٠ مليون دولار في ٢٠٢٦"
    assert normalize_arabic_indic_digits(raw) == (
        "نمو الاستثمار الجريء بنسبة 12.5% إلى 350 مليون دولار في 2026"
    )
    assert extract_detected_numbers(raw) == ["12.5%", "350", "2026"]
    display = normalize_display_text(raw)
    assert display == unicodedata.normalize("NFC", raw)
    # Display script keeps original Arabic-Indic numerals while detected_numbers is ASCII
    assert "١٢٫٥٪" in display
    assert compute_arabic_char_ratio(display) > 0.95


def test_bilingual_code_switched_infographic_extraction() -> None:
    text = "سوق AI و Cloud في السعودية ينمو 42.5% بحلول 2026 بقيمة $4.2B"
    nums = extract_detected_numbers(text)
    assert "42.5%" in nums
    assert "2026" in nums
    assert "$4.2" in nums
    ratio = compute_arabic_char_ratio(text)
    assert 0.5 < ratio < 0.9


@pytest.mark.asyncio
async def test_slide_ocr_service_golden_arabic_and_bilingual() -> None:
    slide0 = _make_png_bytes((255, 255, 255))
    slide1 = _make_png_bytes((245, 245, 250))
    fetch_client = _FakeFetchClient(
        {
            "http://s3.internal/slide-0.png": slide0,
            "http://s3.internal/slide-1.png": slide1,
        }
    )

    outputs = iter(
        [
            ("أبرز 5 أرقام في سوق التقنية السعودي 2026", 0.93),
            ("نمو قطاع SaaS بنسبة ١٨٫٥٪ وزيادة التوظيف التقني 3200 وظيفة", 0.87),
        ]
    )

    def fake_backend(_img: Image.Image, hints: list[str]) -> tuple[str, float]:
        assert hints == ["ar", "en"]
        return next(outputs)

    admission = WorkloadAdmission(stt_limit=1, clip_limit=1, ocr_limit=2, wait_seconds=0.1)
    service = SlideOcrService(
        fetch_client=fetch_client,  # type: ignore[arg-type]
        workload_admission=admission,
        ocr_backend=fake_backend,
    )
    try:
        resp = await service.process_slides(
            OcrSlidesRequest(
                tenant_id="default",
                language_hints=["ar", "en"],
                slides=[
                    OcrSlideInput(index=0, image_url="http://s3.internal/slide-0.png"),
                    OcrSlideInput(index=1, image_url="http://s3.internal/slide-1.png"),
                ],
            )
        )
    finally:
        admission.shutdown()

    assert resp.ocr_engine == OCR_ENGINE_NAME
    assert resp.mean_confidence == pytest.approx(0.9, abs=1e-4)
    assert resp.total_word_count >= 14
    assert len(resp.slides) == 2
    assert resp.slides[0].detected_numbers == ["5", "2026"]
    assert resp.slides[1].detected_numbers == ["18.5%", "3200"]
    assert "١٨٫٥٪" in resp.slides[1].extracted_text


@pytest.mark.asyncio
async def test_ocr_bulkhead_is_independent_and_rejects_when_saturated() -> None:
    admission = WorkloadAdmission(stt_limit=1, clip_limit=1, ocr_limit=2, wait_seconds=0.02)
    entered = asyncio.Event()
    entered_count = 0
    release = asyncio.Event()

    async def hold_ocr() -> None:
        nonlocal entered_count
        async with admission.acquire("ocr"):
            entered_count += 1
            if entered_count == 2:
                entered.set()
            await release.wait()

    t1 = asyncio.create_task(hold_ocr())
    t2 = asyncio.create_task(hold_ocr())
    await entered.wait()

    # STT and CLIP remain completely unaffected while OCR is saturated
    async with admission.acquire("stt"):
        pass
    async with admission.acquire("clip"):
        pass

    with pytest.raises(WorkloadOverloadedError):
        async with admission.acquire("ocr"):
            pass

    release.set()
    await asyncio.gather(t1, t2)
    admission.shutdown()


def test_ocr_route_enforces_12_slide_limit_and_extra_forbid() -> None:
    app.dependency_overrides[verify_service_token] = lambda: "test-token"
    try:
        client = TestClient(app)
        thirteen_slides = [
            {"index": i if i < 12 else 11, "image_url": f"http://s3.internal/s{i}.png"}
            for i in range(13)
        ]
        res = client.post(
            "/v1/ocr/slides",
            json={"tenant_id": "default", "language_hints": ["ar", "en"], "slides": thirteen_slides},
        )
        assert res.status_code == 422

        extra_field_res = client.post(
            "/v1/ocr/slides",
            json={
                "tenant_id": "default",
                "slides": [{"index": 0, "image_url": "http://s3.internal/s0.png"}],
                "unexpected_key": True,
            },
        )
        assert extra_field_res.status_code == 422
    finally:
        app.dependency_overrides.pop(verify_service_token, None)


def test_ocr_route_returns_503_when_backend_unavailable() -> None:
    from src.services.ocr import _DefaultOcrBackend

    unavailable_backend = _DefaultOcrBackend()
    unavailable_backend._mode = "unavailable"
    slide0 = _make_png_bytes((255, 255, 255))
    slide_url = "http:" + "//s3.internal/s0.png"

    app.dependency_overrides[verify_service_token] = lambda: "test-token"
    prev_fetch = getattr(app.state, "fetch_client", None)
    prev_backend = getattr(app.state, "ocr_backend", None)
    app.state.fetch_client = _FakeFetchClient({slide_url: slide0})
    app.state.ocr_backend = unavailable_backend
    try:
        client = TestClient(app, raise_server_exceptions=False)
        res = client.post(
            "/v1/ocr/slides",
            json={
                "tenant_id": "default",
                "language_hints": ["ar", "en"],
                "slides": [{"index": 0, "image_url": slide_url}],
            },
        )
        assert res.status_code == 503
        body = res.json()
        assert body["error_code"] == "OCR_UNAVAILABLE"
        assert body["retryable"] is True
    finally:
        app.dependency_overrides.pop(verify_service_token, None)
        app.state.fetch_client = prev_fetch
        app.state.ocr_backend = prev_backend


def test_ocr_route_rejects_unsupported_image_format_and_oversized_dimensions() -> None:
    gif_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(200, 200, 200)).save(gif_buf, format="GIF")
    gif_bytes = gif_buf.getvalue()

    wide_buf = io.BytesIO()
    Image.new("RGB", (9000, 10), color=(200, 200, 200)).save(wide_buf, format="PNG")
    wide_bytes = wide_buf.getvalue()

    gif_url = "http:" + "//s3.internal/bad.gif"
    wide_url = "http:" + "//s3.internal/wide.png"

    def noop_backend(_img: Image.Image, _hints: list[str]) -> tuple[str, float]:
        return "ok", 0.9

    app.dependency_overrides[verify_service_token] = lambda: "test-token"
    prev_fetch = getattr(app.state, "fetch_client", None)
    prev_backend = getattr(app.state, "ocr_backend", None)
    app.state.fetch_client = _FakeFetchClient({gif_url: gif_bytes, wide_url: wide_bytes})
    app.state.ocr_backend = noop_backend
    try:
        client = TestClient(app, raise_server_exceptions=False)
        res_gif = client.post(
            "/v1/ocr/slides",
            json={
                "tenant_id": "default",
                "slides": [{"index": 0, "image_url": gif_url}],
            },
        )
        assert res_gif.status_code == 422

        res_wide = client.post(
            "/v1/ocr/slides",
            json={
                "tenant_id": "default",
                "slides": [{"index": 0, "image_url": wide_url}],
            },
        )
        assert res_wide.status_code == 422
    finally:
        app.dependency_overrides.pop(verify_service_token, None)
        app.state.fetch_client = prev_fetch
        app.state.ocr_backend = prev_backend


def test_prepare_slide_for_ocr_inverts_dark_slides_and_upscales() -> None:
    from src.services.ocr import prepare_slide_for_ocr

    dark_img = Image.new("RGB", (400, 400), color=(18, 18, 22))
    prepared_dark, was_inverted = prepare_slide_for_ocr(dark_img)
    assert was_inverted is True
    assert prepared_dark.size[0] == 800
    assert prepared_dark.getpixel((0, 0))[0] > 200

    light_img = Image.new("RGB", (1200, 1200), color=(245, 245, 245))
    prepared_light, light_inverted = prepare_slide_for_ocr(light_img)
    assert light_inverted is False
    assert prepared_light.size == (1200, 1200)

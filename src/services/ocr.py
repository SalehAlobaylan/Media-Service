"""Bounded Arabic + English carousel slide OCR service (Plan 03).

Media-Service exclusively owns OCR per AGENTS.md. Slide images are fetched
through SafeFetchClient (SSRF-protected, 8 MB cap per slide) and executed
inside the dedicated `ocr` WorkloadAdmission bulkhead (concurrency = 2).
"""

from __future__ import annotations

import asyncio
import csv
import io
import os
import re
import shutil
import tempfile
import time
import unicodedata
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from src.clients.safe_fetch import SafeFetchClient
from src.common.managed_process import run_managed_process
from src.middleware.error_handler import OcrUnavailableError
from src.schemas.ocr import OcrSlideResult, OcrSlidesRequest, OcrSlidesResponse
from src.services.workload import WorkloadAdmission
from src.utils.logging import get_logger
from src.utils.metrics import ocr_duration_seconds, ocr_slides_total

logger = get_logger(__name__)

OCR_ENGINE_NAME = "paddleocr_ar_en_v1"
MAX_SLIDE_BYTES = 8 * 1024 * 1024  # 8 MB per slide
MAX_IMAGE_PIXELS = 24_000_000
MAX_IMAGE_DIMENSION = 8_192
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_IMAGE_PREFIXES = ("image/",)

_ARABIC_INDIC_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬٪",
    "01234567890123456789.,%",
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?:[$€£¥])?\d+(?:,\d{3})*(?:\.\d+)?%?"
)

_WORD_RE = re.compile(r"[\w\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+", re.UNICODE)

SlideOcrBackend = Callable[[Image.Image, list[str]], tuple[str, float]]


def _find_tesseract_binary() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _decode_slide_image(raw_bytes: bytes) -> Image.Image:
    """Safely decode and validate slide image bytes before OCR."""
    if not raw_bytes:
        raise ValueError("Empty slide image payload")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as decoded:
                if decoded.format not in ALLOWED_IMAGE_FORMATS:
                    raise ValueError(f"Unsupported image format: {decoded.format}")
                if getattr(decoded, "n_frames", 1) != 1:
                    raise ValueError("Animated multi-frame images are not supported")
                width, height = decoded.size
                if (
                    width <= 0
                    or height <= 0
                    or width > MAX_IMAGE_DIMENSION
                    or height > MAX_IMAGE_DIMENSION
                    or width * height > MAX_IMAGE_PIXELS
                ):
                    raise ValueError(
                        f"Image dimensions {width}x{height} exceed safety limits"
                    )
                return decoded.convert("RGB")
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ValueError("Image exceeds decompression safety limit") from exc


def normalize_arabic_indic_digits(text: str) -> str:
    """Convert Arabic-Indic and Extended Arabic-Indic digits/separators to ASCII."""
    return text.translate(_ARABIC_INDIC_MAP)


def normalize_display_text(text: str) -> str:
    """Preserve Arabic RTL script in Unicode NFC while normalizing whitespace."""
    nfc = unicodedata.normalize("NFC", text or "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in nfc.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_detected_numbers(text: str) -> list[str]:
    """Extract ASCII-normalized numeric tokens in order of appearance."""
    normalized = normalize_arabic_indic_digits(text or "")
    seen: set[str] = set()
    numbers: list[str] = []
    for match in _NUMBER_TOKEN_RE.finditer(normalized):
        token = match.group(0).strip()
        if not token:
            continue
        if token not in seen:
            seen.add(token)
            numbers.append(token)
    return numbers


def compute_arabic_char_ratio(text: str) -> float:
    """Return fraction of alphabetic characters belonging to Arabic script blocks."""
    arabic = 0
    alpha = 0
    for ch in text or "":
        if not ch.isalpha():
            continue
        alpha += 1
        code = ord(ch)
        if (
            0x0600 <= code <= 0x06FF
            or 0x0750 <= code <= 0x077F
            or 0x08A0 <= code <= 0x08FF
            or 0xFB50 <= code <= 0xFDFF
            or 0xFE70 <= code <= 0xFEFF
        ):
            arabic += 1
    if alpha == 0:
        return 0.0
    return round(arabic / alpha, 4)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def detect_chart_or_table(image: Image.Image, text: str, numbers: list[str]) -> bool:
    """Lightweight heuristic for chart/table slides using numeric density and grid edges."""
    if len(numbers) >= 4 and ("%" in normalize_arabic_indic_digits(text) or len(text.splitlines()) >= 3):
        return True
    try:
        gray = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32)
        horiz_diff = np.abs(np.diff(gray, axis=0))
        vert_diff = np.abs(np.diff(gray, axis=1))
        strong_horiz_rows = int(np.sum(np.mean(horiz_diff > 28, axis=1) > 0.45))
        strong_vert_cols = int(np.sum(np.mean(vert_diff > 28, axis=0) > 0.45))
        return strong_horiz_rows >= 3 and strong_vert_cols >= 2
    except Exception:
        return False


def _tesseract_langs(language_hints: list[str]) -> str:
    seen: list[str] = []
    for hint in language_hints:
        code = "ara" if hint.lower().startswith("ar") else "eng"
        if code not in seen:
            seen.append(code)
    return "+".join(seen) or "ara+eng"


def _parse_tesseract_tsv(tsv_output: str) -> tuple[str, float]:
    reader = csv.DictReader(io.StringIO(tsv_output), delimiter="\t")
    lines_map: dict[tuple[str, str, str], list[str]] = {}
    line_order: list[tuple[str, str, str]] = []
    confs: list[float] = []
    for row in reader:
        word = (row.get("text") or "").strip()
        if not word:
            continue
        raw_conf = (row.get("conf") or "").strip()
        try:
            conf_val = float(raw_conf)
        except ValueError:
            conf_val = -1.0
        if conf_val >= 0:
            confs.append(conf_val / 100.0)
        key = (
            row.get("block_num") or "0",
            row.get("par_num") or "0",
            row.get("line_num") or "0",
        )
        if key not in lines_map:
            lines_map[key] = []
            line_order.append(key)
        lines_map[key].append(word)
    text = "\n".join(" ".join(lines_map[k]) for k in line_order)
    mean_conf = sum(confs) / len(confs) if confs else (0.75 if text.strip() else 0.0)
    return text, mean_conf


class _DefaultOcrBackend:
    """Lazy-loading PaddleOCR / RapidOCR / Tesseract adapter."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._mode: str | None = None
        self._tesseract_bin: str | None = None

    @property
    def engine_name(self) -> str:
        self._ensure_loaded()
        if self._mode == "paddleocr":
            return OCR_ENGINE_NAME
        return self._mode or "unavailable"

    def _ensure_loaded(self) -> None:
        if self._mode is not None:
            return
        try:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._engine = PaddleOCR(use_angle_cls=True, lang="ar", show_log=False)
            self._mode = "paddleocr"
            return
        except Exception:
            pass
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            self._engine = RapidOCR()
            self._mode = "rapidocr_onnxruntime"
            return
        except Exception:
            pass
        tesseract_bin = _find_tesseract_binary()
        if tesseract_bin:
            self._tesseract_bin = tesseract_bin
            try:
                import pytesseract  # type: ignore[import-not-found]

                pytesseract.pytesseract.tesseract_cmd = tesseract_bin
                self._engine = pytesseract
                self._mode = "pytesseract"
                return
            except Exception:
                self._engine = tesseract_bin
                self._mode = "tesseract_cli"
                return
        self._mode = "unavailable"
        logger.warning("ocr_backend_unavailable", engine="unavailable")

    def __call__(self, image: Image.Image, language_hints: list[str]) -> tuple[str, float]:
        self._ensure_loaded()
        if self._mode == "paddleocr":
            result = self._engine.ocr(np.asarray(image), cls=True)
            lines: list[str] = []
            confs: list[float] = []
            for block in result or []:
                for item in block or []:
                    if len(item) >= 2 and isinstance(item[1], (list, tuple)) and len(item[1]) >= 2:
                        lines.append(str(item[1][0]))
                        confs.append(float(item[1][1]))
            return "\n".join(lines), (sum(confs) / len(confs) if confs else 0.0)

        if self._mode == "rapidocr_onnxruntime":
            result, _ = self._engine(np.asarray(image))
            lines = [str(item[1]) for item in (result or []) if len(item) >= 3]
            confs = [float(item[2]) for item in (result or []) if len(item) >= 3]
            return "\n".join(lines), (sum(confs) / len(confs) if confs else 0.0)

        if self._mode == "pytesseract":
            langs = _tesseract_langs(language_hints)
            tsv = self._engine.image_to_data(image, lang=langs)
            return _parse_tesseract_tsv(tsv)

        if self._mode == "tesseract_cli" and self._tesseract_bin:
            langs = _tesseract_langs(language_hints)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
                image.save(tmp, format="PNG")
            try:
                returncode, stdout, stderr = asyncio.run(
                    run_managed_process(
                        [self._tesseract_bin, tmp_path, "stdout", "-l", langs, "--psm", "6", "tsv"],
                        timeout_sec=20.0,
                    )
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            if returncode != 0:
                err_text = stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"tesseract exited with {returncode}: {err_text[:200]}")
            return _parse_tesseract_tsv(stdout.decode("utf-8", errors="replace"))

        raise OcrUnavailableError("OCR backend is not available")


_default_backend = _DefaultOcrBackend()


def prepare_slide_for_ocr(image: Image.Image) -> tuple[Image.Image, bool]:
    """Enhance dark-background or low-res social slides for higher Arabic/EN OCR accuracy.

    Returns (prepared_image, was_inverted). Dark-background infographics (mean
    luminance < 110) are auto-inverted and contrast-normalized so both RapidOCR
    and Tesseract read light-on-dark typography reliably.
    """
    gray = image.convert("L")
    mean_luma = float(np.mean(np.asarray(gray, dtype=np.float32)))
    was_inverted = mean_luma < 110.0
    processed = ImageOps.invert(image) if was_inverted else image
    processed = ImageOps.autocontrast(processed, cutoff=1)
    width, height = processed.size
    if 0 < width < 1000:
        scale = min(2.0, 1200.0 / float(width))
        new_w = min(MAX_IMAGE_DIMENSION, max(1, int(round(width * scale))))
        new_h = min(MAX_IMAGE_DIMENSION, max(1, int(round(height * scale))))
        if new_w * new_h <= MAX_IMAGE_PIXELS:
            processed = processed.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return processed, was_inverted


class SlideOcrService:
    def __init__(
        self,
        fetch_client: SafeFetchClient | None = None,
        workload_admission: WorkloadAdmission | None = None,
        ocr_backend: SlideOcrBackend | None = None,
    ) -> None:
        self._fetch_client = fetch_client or SafeFetchClient()
        self._owns_fetch = fetch_client is None
        self._admission = workload_admission
        self._backend = ocr_backend or _default_backend

    def _run_slide_ocr_sync(
        self, raw_bytes: bytes, index: int, language_hints: list[str]
    ) -> OcrSlideResult:
        image = _decode_slide_image(raw_bytes)
        prepared, was_inverted = prepare_slide_for_ocr(image)
        raw_text, raw_conf = self._backend(prepared, language_hints)
        if was_inverted and float(raw_conf) < 0.65:
            fallback_text, fallback_conf = self._backend(image, language_hints)
            if float(fallback_conf) > float(raw_conf):
                raw_text, raw_conf = fallback_text, fallback_conf
        extracted_text = normalize_display_text(raw_text)
        confidence = round(max(0.0, min(1.0, float(raw_conf))), 4)
        detected_numbers = extract_detected_numbers(extracted_text)
        arabic_char_ratio = compute_arabic_char_ratio(extracted_text)
        contains_chart = detect_chart_or_table(image, extracted_text, detected_numbers)
        return OcrSlideResult(
            index=index,
            extracted_text=extracted_text,
            confidence=confidence,
            arabic_char_ratio=arabic_char_ratio,
            contains_chart_or_table=contains_chart,
            detected_numbers=detected_numbers,
        )

    async def process_slides(self, payload: OcrSlidesRequest) -> OcrSlidesResponse:
        started = time.monotonic()
        results: list[OcrSlideResult] = []
        try:
            ordered_slides = sorted(payload.slides, key=lambda item: item.index)
            for slide in ordered_slides:
                raw_bytes = await self._fetch_client.get_bytes(
                    slide.image_url,
                    max_bytes=MAX_SLIDE_BYTES,
                    allowed_content_prefixes=ALLOWED_IMAGE_PREFIXES,
                )
                if self._admission is not None:
                    slide_result = await self._admission.run_ocr(
                        self._run_slide_ocr_sync,
                        raw_bytes,
                        slide.index,
                        payload.language_hints,
                    )
                else:
                    slide_result = self._run_slide_ocr_sync(
                        raw_bytes, slide.index, payload.language_hints
                    )
                results.append(slide_result)

            mean_confidence = (
                round(sum(s.confidence for s in results) / len(results), 4)
                if results
                else 0.0
            )
            total_word_count = sum(count_words(s.extracted_text) for s in results)
            ocr_engine = getattr(self._backend, "engine_name", OCR_ENGINE_NAME)
            ocr_slides_total.labels(status="success").inc()
            return OcrSlidesResponse(
                ocr_engine=ocr_engine,
                mean_confidence=mean_confidence,
                total_word_count=total_word_count,
                slides=results,
            )
        except Exception:
            ocr_slides_total.labels(status="failure").inc()
            raise
        finally:
            ocr_duration_seconds.observe(max(0.0, time.monotonic() - started))
            if self._owns_fetch:
                await self._fetch_client.aclose()

"""Pydantic contracts for POST /v1/ocr/slides (Plan 03 — Carousel OCR)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class OcrSlideInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, le=11)
    image_url: str = Field(min_length=1, max_length=2048)


class OcrSlidesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_item_id: str | None = Field(default=None, max_length=128)
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    language_hints: list[str] = Field(
        default_factory=lambda: ["ar", "en"],
        min_length=1,
        max_length=5,
    )
    slides: list[OcrSlideInput] = Field(min_length=1, max_length=12)


class OcrSlideResult(BaseModel):
    index: int = Field(ge=0)
    extracted_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    arabic_char_ratio: float = Field(ge=0.0, le=1.0)
    contains_chart_or_table: bool = False
    detected_numbers: list[str] = Field(default_factory=list)


class OcrSlidesResponse(BaseModel):
    ocr_engine: str
    mean_confidence: float = Field(ge=0.0, le=1.0)
    total_word_count: int = Field(ge=0)
    slides: list[OcrSlideResult]

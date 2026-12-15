from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.routes.caption_import import CaptionImportRequest, CaptionSegment, import_caption


class _FakeCMSClient:
    def __init__(self) -> None:
        self.last_call: dict | None = None

    async def create_transcript(self, **kwargs):
        self.last_call = kwargs
        return {"id": "tr-123"}


def _make_request(cms_client: _FakeCMSClient):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(cms_client=cms_client)))


@pytest.mark.asyncio
async def test_import_caption_accepts_monid_caption_provenance():
    cms = _FakeCMSClient()
    payload = CaptionImportRequest(
        content_item_id=uuid4(),
        full_text="مرحبا بكم في الحلقة",
        language="ar",
        segments=[
            CaptionSegment(start=0.0, end=4.5, text="مرحبا بكم"),
            CaptionSegment(start=4.5, end=9.0, text="في الحلقة"),
        ],
        source="youtube_auto",
        provider="monid",
        provenance="monid_caption",
    )
    res = await import_caption(payload, _make_request(cms))
    assert res == {"status": "ok", "transcript_id": "tr-123", "provenance": "monid_caption"}
    assert cms.last_call is not None
    assert cms.last_call["provider"] == "monid"


@pytest.mark.asyncio
async def test_import_caption_rejects_non_monotonic_segments():
    cms = _FakeCMSClient()
    payload = CaptionImportRequest(
        content_item_id=uuid4(),
        full_text="test",
        language="ar",
        segments=[
            CaptionSegment(start=10.0, end=15.0, text="second"),
            CaptionSegment(start=2.0, end=8.0, text="out of order"),
        ],
        source="youtube_auto",
    )
    res = await import_caption(payload, _make_request(cms))
    assert res["status"] == "rejected"
    assert cms.last_call is None


def test_import_caption_rejects_unknown_provenance():
    with pytest.raises(ValidationError):
        CaptionImportRequest(
            content_item_id=uuid4(),
            full_text="test",
            language="ar",
            source="youtube_auto",
            provenance="arbitrary_external",  # type: ignore[arg-type]
        )

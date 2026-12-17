"""POST /v1/ocr/slides — bounded Arabic + English carousel slide OCR endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from src.auth.service_auth import verify_service_token
from src.middleware.error_handler import OcrError, OcrUnavailableError
from src.schemas.ocr import OcrSlidesRequest, OcrSlidesResponse
from src.services.ocr import SlideOcrService
from src.services.workload import WorkloadOverloadedError
from src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(dependencies=[Depends(verify_service_token)])


@router.post("/ocr/slides", response_model=OcrSlidesResponse)
async def ocr_slides(
    request: Request,
    payload: OcrSlidesRequest,
) -> OcrSlidesResponse:
    service = SlideOcrService(
        fetch_client=getattr(request.app.state, "fetch_client", None),
        workload_admission=getattr(request.app.state, "workload_admission", None),
        ocr_backend=getattr(request.app.state, "ocr_backend", None),
    )
    try:
        return await service.process_slides(payload)
    except (OcrError, OcrUnavailableError, WorkloadOverloadedError):
        raise
    except ValueError as exc:
        raise OcrError(str(exc)) from exc
    except Exception as exc:
        logger.error("slide_ocr_failed", error_code="slide_ocr_failed")
        raise OcrError("Slide OCR failed") from exc

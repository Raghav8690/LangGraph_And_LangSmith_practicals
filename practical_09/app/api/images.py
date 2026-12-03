"""Image OCR endpoints: eagerly recognize text from attached images."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.api.schemas import OcrImageResult, OcrResponse
from app.core.config import settings
from app.services.ocr_service import OcrDecodeError, OcrUnavailableError, ocr_service
from app.services.ocr_store import ocr_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/images", tags=["images"])


@router.post("/ocr", response_model=OcrResponse)
async def ocr_images_endpoint(files: list[UploadFile] = File(...)):
    """Run Windows OCR on up to ``ocr_max_images`` images and cache the results."""
    if not files:
        raise HTTPException(status_code=400, detail="No images provided.")
    if len(files) > settings.ocr_max_images:
        raise HTTPException(
            status_code=400,
            detail=f"Attach at most {settings.ocr_max_images} images per message.",
        )

    availability = ocr_service.check_available()
    if availability["status"] != "ok":
        raise HTTPException(status_code=503, detail=availability["error"])

    results: list[OcrImageResult] = []
    for upload in files:
        filename = upload.filename or "image"
        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"'{filename}' is empty.")
        if len(raw) > settings.ocr_max_bytes:
            limit_mb = settings.ocr_max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=400,
                detail=f"'{filename}' is too large. Limit is {limit_mb:.0f} MB per image.",
            )
        try:
            result = await ocr_service.recognize(raw)
        except OcrDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"'{filename}': {exc}") from exc
        except OcrUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        record = ocr_store.put(
            filename=filename,
            text=result.text,
            lang=result.lang,
            line_count=result.line_count,
            width=result.width,
            height=result.height,
            duration_ms=result.duration_ms,
            size_bytes=len(raw),
        )
        results.append(
            OcrImageResult(
                id=record.id,
                filename=record.filename,
                text=record.text,
                lang=record.lang,
                line_count=record.line_count,
                width=record.width,
                height=record.height,
                duration_ms=record.duration_ms,
                size_bytes=record.size_bytes,
                char_count=len(record.text),
            )
        )

    return OcrResponse(images=results, total_chars=sum(r.char_count for r in results))


@router.delete("/{image_id}")
def delete_image_endpoint(image_id: str):
    """Drop a cached OCR result (e.g. when the user removes an attached image)."""
    if not ocr_store.delete(image_id):
        raise HTTPException(status_code=404, detail="Image not found or already expired")
    return {"deleted": True, "id": image_id}

"""FastAPI web application for MediScan AI Skin Lesion Analysis & Triage."""

from __future__ import annotations

import json
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from src.config import PROJECT_ROOT, REPORTS_DIR
from src.inference_service import (
    InvalidDomainImageError,
    LesionAnalyzerService,
    validate_and_open_jpeg,
)
from src.pdf_report import generate_analysis_pdf

TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"
REPORT_CACHE_DIR = REPORTS_DIR / "generated"
MAX_MEMORY_REPORTS = 20
PDF_PREVIEW_MAX_SIZE = (480, 480)


class ReportStore:
    """Disk-backed report store holding zero full-resolution images in RAM."""

    def __init__(self, cache_dir: Path = REPORT_CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self._meta_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    @staticmethod
    def _sanitize_id(report_id: str) -> str:
        return "".join(ch for ch in report_id if ch.isalnum() or ch in {"-", "_"})

    def save(self, report_id: str, image: Image.Image, analysis: dict[str, Any]) -> None:
        safe_id = self._sanitize_id(report_id)
        self._meta_cache[safe_id] = analysis
        if len(self._meta_cache) > MAX_MEMORY_REPORTS:
            self._meta_cache.popitem(last=False)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        img_path = self.cache_dir / f"{safe_id}.jpg"
        meta_path = self.cache_dir / f"{safe_id}.json"

        thumb = image if image.mode == "RGB" else image.convert("RGB")
        if thumb is image:
            thumb = image.copy()
        thumb.thumbnail(PDF_PREVIEW_MAX_SIZE, Image.Resampling.BILINEAR)
        thumb.save(img_path, format="JPEG", quality=85, optimize=True)
        thumb.close()

        meta_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    def get(self, report_id: str) -> tuple[Image.Image, dict[str, Any]] | None:
        safe_id = self._sanitize_id(report_id)
        img_path = self.cache_dir / f"{safe_id}.jpg"
        meta_path = self.cache_dir / f"{safe_id}.json"
        if not img_path.exists() or not meta_path.exists():
            return None

        analysis = self._meta_cache.get(safe_id)
        if analysis is None:
            analysis = json.loads(meta_path.read_text(encoding="utf-8"))
            self._meta_cache[safe_id] = analysis
            if len(self._meta_cache) > MAX_MEMORY_REPORTS:
                self._meta_cache.popitem(last=False)

        with Image.open(img_path) as img:
            loaded_img = img.convert("RGB")
        return loaded_img, analysis


def create_app(
    analyzer: LesionAnalyzerService | None = None,
    report_store: ReportStore | None = None,
) -> FastAPI:
    """Create and configure the MediScan AI FastAPI application."""
    service = analyzer or LesionAnalyzerService()
    store = report_store or ReportStore()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if service.model_path.exists():
            service.ensure_loaded()
        yield

    application = FastAPI(
        title="MediScan AI",
        description="Educational skin lesion analysis & triage assistant (ISIC 2016 Task 3)",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.state.analyzer = service
    application.state.report_store = store

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @application.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "index.html")

    @application.get("/health")
    async def health() -> dict[str, Any]:
        info = service.get_model_info()
        return {
            "status": "ok" if info["model_available"] else "degraded",
            "model_loaded": service.is_loaded(),
            **info,
        }

    @application.post("/api/analyze")
    async def analyze_lesion(file: UploadFile = File(...)) -> dict[str, Any]:
        raw_bytes = await file.read()
        try:
            image = validate_and_open_jpeg(file.filename, raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            del raw_bytes

        if not service.model_path.exists():
            image.close()
            raise HTTPException(
                status_code=503,
                detail="Trained model checkpoint is not available yet. Run training.train first.",
            )

        report_id = uuid.uuid4().hex[:12]
        try:
            result = service.predict_pil(
                image=image,
                filename=Path(file.filename or "lesion.jpg").name,
                report_id=report_id,
            )
            if result.get("status") == "ok":
                store.save(report_id, image, result)
        except InvalidDomainImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            image.close()
        return result

    @application.get("/api/report/{report_id}/pdf")
    async def download_pdf_report(report_id: str) -> Response:
        record = store.get(report_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Analysis report not found.")

        image, analysis = record
        try:
            pdf_bytes = generate_analysis_pdf(image, analysis)
        finally:
            image.close()

        safe_name = (
            "".join(ch for ch in report_id if ch.isalnum() or ch in {"-", "_"}) or "report"
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="mediscan_report_{safe_name}.pdf"'
            },
        )

    return application


app = create_app()

if __name__ == "__main__":
    import os
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        workers=1,
        reload=False,
    )

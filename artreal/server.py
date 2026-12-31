import asyncio
import json
import logging
import os
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders, UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from artreal.detector import Detector
from artreal.imaging import MAX_BYTES, Rejected, check_bytes, decode
from artreal.provenance import read_provenance
from artreal.report import build_report

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
EXAMPLES = ROOT / "examples"
EVALUATION = ROOT / "evaluation" / "results.json"

MAX_BODY = MAX_BYTES + 64 * 1024
MAX_DISCARD = 4 * MAX_BYTES
MAX_PENDING = 8
UPLOAD_SECONDS = 120
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; "
        "base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
HTTP_CODES = {404: "not_found", 405: "method_not_allowed"}

log = logging.getLogger("artreal")


class MemoryParser(MultiPartParser):
    spool_max_size = MAX_BODY


class SecurityHeaders:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(SECURITY_HEADERS)
            await send(message)

        await self.app(scope, receive, send_with_headers)


@asynccontextmanager
async def lifespan(app):
    app.state.detector = await run_in_threadpool(Detector)
    app.state.worker = asyncio.Semaphore(1)
    app.state.pending = 0
    yield
    app.state.detector = None


app = FastAPI(title="ArtReal", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SecurityHeaders)
app.mount("/static", StaticFiles(directory=STATIC, check_dir=False), name="static")
app.mount("/examples", StaticFiles(directory=EXAMPLES, check_dir=False), name="examples")


def error(status, code, message, headers=None):
    return JSONResponse({"error": {"code": code, "message": message}}, status, headers)


def internal_error(exc, headers=None):
    where = traceback.extract_tb(exc.__traceback__)[-1]
    log.error("%s at %s:%s", type(exc).__name__, Path(where.filename).name, where.lineno)
    return error(500, "internal", "Something went wrong on our side. Please try again.", headers)


@app.exception_handler(Rejected)
async def on_rejected(request, exc):
    return error(exc.status, exc.code, exc.message)


@app.exception_handler(HTTPException)
async def on_http_error(request, exc):
    return error(exc.status_code, HTTP_CODES.get(exc.status_code, "http_error"), exc.detail, exc.headers)


@app.exception_handler(Exception)
async def on_unexpected(request, exc):
    return internal_error(exc, SECURITY_HEADERS)


def no_file():
    return Rejected(400, "empty_file", "No image was received.")


async def limited(request, limit):
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_DISCARD:
            break
        if total <= limit:
            yield chunk
    if total > limit:
        raise Rejected(413, "too_large", "This file is larger than 25 MB.")


async def discard_body(request):
    try:
        async with asyncio.timeout(UPLOAD_SECONDS):
            async for _ in limited(request, MAX_DISCARD):
                pass
    except (Rejected, TimeoutError, ClientDisconnect):
        pass


def clean_name(name):
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    return "".join(c for c in base if c.isprintable())[:200] or "image"


async def read_upload(request):
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise no_file()
    parser = MemoryParser(request.headers, limited(request, MAX_BODY), max_files=1, max_fields=10)
    try:
        async with asyncio.timeout(UPLOAD_SECONDS):
            form = await parser.parse()
    except (MultiPartException, ClientDisconnect, TimeoutError):
        raise no_file() from None
    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise no_file()
        data = await upload.read()
    finally:
        await form.close()
    check_bytes(data)
    return clean_name(upload.filename), data


def analyze_bytes(detector, name, data):
    image = decode(data)
    width, height = image.rgb.size
    file = {
        "name": name,
        "format": image.format,
        "mime": image.mime,
        "width": width,
        "height": height,
        "bytes": len(data),
        "megapixels": round(width * height / 1e6, 2),
    }
    provenance = read_provenance(data, image.mime, image.original)
    return build_report(file, detector.analyze(image.rgb), provenance)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": request.app.state.detector is not None}


@app.get("/api/examples")
def examples():
    return read_json(EXAMPLES / "examples.json") or []


@app.get("/api/evaluation")
def evaluation():
    results = read_json(EVALUATION)
    if results is None:
        return error(404, "not_available", "Evaluation results are not available yet.")
    return results


@app.post("/api/analyze")
async def analyze(request: Request):
    state = request.app.state
    if state.pending >= MAX_PENDING:
        await discard_body(request)
        return error(429, "busy", "ArtReal is busy right now. Please try again in a moment.")
    state.pending += 1
    try:
        name, data = await read_upload(request)
        async with state.worker:
            report = await run_in_threadpool(analyze_bytes, state.detector, name, data)
        return JSONResponse(report, headers={"Cache-Control": "no-store"})
    except Rejected:
        raise
    except Exception as exc:
        return internal_error(exc)
    finally:
        state.pending -= 1


def main():
    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "7860")),
        access_log=False,
    )


if __name__ == "__main__":
    main()

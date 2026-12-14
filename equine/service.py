"""Bounded, loopback-only HTTP interface for a preloaded breed pipeline."""

import asyncio
import re
import struct
from collections import Counter
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.requests import ClientDisconnect

MAX_BYTES = 10 * 1024**2
MAX_PIXELS = 16_000_000
MAX_SIDE = 8192
UPLOAD_TIMEOUT_S = 15
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
LOOPBACK = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::([1-9][0-9]{0,4}))?")
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' blob: data:; font-src 'self'; connect-src 'self'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def _local_request(request):
    hosts = request.headers.getlist("host")
    host = hosts[0].lower() if len(hosts) == 1 else ""
    match = LOOPBACK.fullmatch(host)
    if not match or int(match[1] or 0) > 65535:
        return False
    origins = request.headers.getlist("origin")
    return request.headers.get("sec-fetch-site", "none") in (
        "none",
        "same-origin",
    ) and (not origins or origins == [f"{request.scope['scheme']}://{host}"])


def _check_dimensions(width, height):
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise HTTPException(413, "Image dimensions exceed the limits in /api/health.")


def _webp_header(data):
    """Check canvas bounds before Pillow constructs its native animation decoder."""
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError
    kind = data[12:16]
    if kind == b"VP8X":
        if data[20] & 2:
            raise HTTPException(400, "Choose a still image.")
        return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(
            data[27:30], "little"
        )
    if kind == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return 1 + (bits & 0x3FFF), 1 + ((bits >> 14) & 0x3FFF)
    if kind == b"VP8 ":
        return int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(
            data[28:30], "little"
        ) & 0x3FFF
    raise ValueError


def _decode(stream, image_format):
    """Decode one bounded, orientation-corrected image into contiguous BGR pixels."""
    try:
        if image_format == "WEBP":
            _check_dimensions(*_webp_header(stream.read(30)))
        stream.seek(0)
        if image_format == "PNG":
            # PNG pixel decoding alone can accept a truncated file or a bad CRC.
            with Image.open(stream, formats=["PNG"]) as header:
                _check_dimensions(*header.size)
                header.verify()
            stream.seek(0)
        with Image.open(stream, formats=[image_format]) as image:
            _check_dimensions(*image.size)
            if image.format != image_format or getattr(image, "n_frames", 1) != 1:
                raise HTTPException(
                    400, "Choose a still image matching the Content-Type."
                )
            ImageOps.exif_transpose(image, in_place=True)
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[:, :, ::-1])
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions are too large.") from None
    except (
        OSError,
        ValueError,
        TypeError,
        SyntaxError,
        EOFError,
        OverflowError,
        LookupError,
        struct.error,
    ):
        raise HTTPException(
            400, "Invalid image. Check the file and Content-Type."
        ) from None


def _content_length(request):
    lengths = request.headers.getlist("content-length")
    if not lengths:
        return None
    if len(lengths) > 1 or not re.fullmatch("[0-9]+", lengths[0]):
        raise HTTPException(400, "Invalid Content-Length.")
    if len(lengths[0]) > 20 or int(lengths[0]) > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds the byte limit in /api/health.")
    return int(lengths[0])


async def _read(request, stream, length):
    try:
        async with asyncio.timeout(UPLOAD_TIMEOUT_S):
            async for chunk in request.stream():
                if stream.tell() + len(chunk) > MAX_BYTES:
                    raise HTTPException(
                        413, "Upload exceeds the byte limit in /api/health."
                    )
                stream.write(chunk)
    except TimeoutError:
        raise HTTPException(408, "Image upload timed out.") from None
    except ClientDisconnect:
        raise HTTPException(400, "Incomplete upload.") from None
    if not stream.tell() or (length is not None and length != stream.tell()):
        raise HTTPException(400, "Empty or incomplete upload.")
    stream.seek(0)


class _Stats:
    def __init__(self):
        self.slot = Lock()
        self.requests = Counter()
        self.horses = self.completed = 0
        self.seconds = 0.0

    def render(self):
        lines = [
            "# TYPE equine_analyze_requests_total counter",
            *(
                f'equine_analyze_requests_total{{status="{s}"}} {n}'
                for s, n in sorted(self.requests.items())
            ),
            "# TYPE equine_analyze_in_flight gauge",
            f"equine_analyze_in_flight {int(self.slot.locked())}",
            "# TYPE equine_horses_total counter",
            f"equine_horses_total {self.horses}",
            "# TYPE equine_pipeline_seconds summary",
            f"equine_pipeline_seconds_count {self.completed}",
            f"equine_pipeline_seconds_sum {self.seconds:.9f}",
        ]
        return "\n".join(lines) + "\n"


def create_app(engine, site: Path | None = None) -> FastAPI:
    """Create a local application. The caller owns the model and its lifetime."""
    app = FastAPI(openapi_url=None)
    stats = _Stats()

    @app.middleware("http")
    async def protect(request, call_next):
        if _local_request(request):
            response = await call_next(request)
        else:
            response = JSONResponse(
                {"detail": "A local same-origin request is required."}, 403
            )
        if request.method == "POST" and request.scope["path"] == "/api/analyze":
            stats.requests[response.status_code] += 1
        response.headers.update(HEADERS)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({"detail": "Thresholds must be numbers from 0 to 1."}, 422)

    @app.get("/api/health")
    async def health():
        return {
            "status": "ready",
            "model": engine.metadata,
            "limits": {
                "media_types": list(FORMATS),
                "max_bytes": MAX_BYTES,
                "max_pixels": MAX_PIXELS,
                "max_side": MAX_SIDE,
                "upload_timeout_s": UPLOAD_TIMEOUT_S,
                "max_in_flight": 1,
            },
        }

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(stats.render(), media_type="text/plain; version=0.0.4")

    def process(stream, image_format, options):
        try:
            with stream:
                try:
                    image = _decode(stream, image_format)
                except HTTPException as exc:
                    return JSONResponse({"detail": exc.detail}, exc.status_code), 0, 0
            start = perf_counter()
            horses = engine.analyze(image, **options)
            elapsed = perf_counter() - start
            response = JSONResponse(
                {
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "horses": horses,
                    "pipeline_ms": round(elapsed * 1000, 3),
                    "model": engine.metadata,
                    **options,
                }
            )
            return response, elapsed, len(horses)
        except Exception:  # noqa: BLE001 - never expose arbitrary model errors to clients.
            return JSONResponse({"detail": "Image analysis failed."}, 500), 0, 0
        finally:
            stats.slot.release()

    @app.post("/api/analyze")
    async def analyze(
        request: Request,
        confidence: float = Query(0.25, ge=0, le=1),
        iou: float = Query(0.45, ge=0, le=1),
        abstain: float = Query(0.0, ge=0, le=1),
    ):
        options = {"confidence": confidence, "iou": iou, "abstain": abstain}
        if any(
            key not in options or len(request.query_params.getlist(key)) != 1
            for key in request.query_params
        ):
            raise HTTPException(
                422, "Use confidence, iou and abstain at most once each."
            )
        media = (
            request.headers.get("content-type", "").partition(";")[0].strip().lower()
        )
        if (
            media not in FORMATS
            or len(request.headers.getlist("content-type")) != 1
            or request.headers.getlist("content-encoding") not in ([], ["identity"])
        ):
            raise HTTPException(415, "Send raw JPEG, PNG or WebP bytes.")
        length = _content_length(request)
        if not stats.slot.acquire(blocking=False):
            raise HTTPException(
                503, "Analysis is busy. Try again.", headers={"Retry-After": "1"}
            )

        # The worker owns the slot after dispatch, even if the caller disconnects.
        stream = BytesIO()
        try:
            await _read(request, stream, length)
            worker = asyncio.get_running_loop().run_in_executor(
                None, process, stream, FORMATS[media], options
            )
        except BaseException:
            stream.close()
            stats.slot.release()
            raise
        response, elapsed, count = await asyncio.shield(worker)
        if response.status_code == 200:
            stats.completed += 1
            stats.seconds += elapsed
            stats.horses += count
        return response

    if site is not None:
        app.mount("/", StaticFiles(directory=site, html=True))
    return app

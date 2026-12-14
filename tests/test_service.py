"""Exercise ASGI requests with a local test engine, no network or weights."""

import asyncio
from io import BytesIO
from threading import Event
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from equine import service

LOCAL = "http://127.0.0.1:8020"
HEADERS = {"content-type": "image/png"}


def picture(fmt="PNG", *, size=(6, 4), **options):
    raw = BytesIO()
    Image.new("RGB", size, (173, 69, 8)).save(raw, format=fmt, **options)
    return raw.getvalue()


class Engine:
    metadata: ClassVar = {
        "detector": "detector.pt",
        "classifier": "classifier.pt",
        "size": 640,
        "detector_sha256": "a" * 64,
        "classifier_sha256": "b" * 64,
        "split_sha256": None,
    }

    def __init__(self):
        self.calls = []

    def analyze(self, image, **options):
        assert image.dtype == np.uint8 and image.flags.c_contiguous
        self.calls.append((image[0, 0].tolist(), options))
        return []


@pytest.fixture
def client():
    with TestClient(service.create_app(Engine()), base_url=LOCAL) as client:
        yield client


def test_site_only_exposes_the_static_directory(tmp_path):
    site = tmp_path / "site"
    (site / "assets").mkdir(parents=True)
    (tmp_path / "model.bin").write_bytes(b"private")
    (site / "index.html").write_text("<h1>Console</h1>")
    (site / "assets/app.js").write_text("void 0")
    with TestClient(service.create_app(Engine(), site), base_url=LOCAL) as client:
        assert client.get("/").text == "<h1>Console</h1>"
        assert client.get("/assets/app.js").text == "void 0"
        assert client.get("/%2e%2e/model.bin").status_code == 404
        health = client.get("/api/health")
        assert health.json()["model"] == Engine.metadata
        assert health.json()["limits"]["max_bytes"] == service.MAX_BYTES
        assert health.headers["cache-control"] == "no-store"
        assert "script-src 'self'" in health.headers["content-security-policy"]
        assert "access-control-allow-origin" not in health.headers


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_raw_image_is_oriented_bgr_with_thresholds(fmt):
    engine = Engine()
    exif = Image.Exif()
    exif[274] = 6
    options = {"confidence": 0.1, "iou": 0.8, "abstain": 0.96}
    with TestClient(service.create_app(engine), base_url=LOCAL) as client:
        response = client.post(
            "/api/analyze",
            params=options,
            content=picture(fmt, exif=exif),
            headers={"content-type": "image/" + fmt.lower(), "Origin": LOCAL},
        )
        assert response.status_code == 200
        data = response.json()
        assert (data["width"], data["height"]) == (4, 6)
        assert data["model"] == engine.metadata and data["horses"] == []
        assert data["pipeline_ms"] >= 0
        color, sent = engine.calls[0]
        assert sent == options
        assert color == pytest.approx([8, 69, 173], abs=3)
        assert all(data[key] == value for key, value in options.items())


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://127.0.0.1:8000"},
        {"Origin": "null"},
        {"Host": "localhost.example"},
        {"Host": "127.0.0.1:99999"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Host": "0.0.0.0"},
    ],
)
def test_other_origins_and_hosts_are_blocked(client, headers):
    response = client.post("/api/analyze", content=picture(), headers=HEADERS | headers)
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize(
    "options",
    [
        "iou=-1",
        "confidence=1.1",
        "confidence=nan",
        "abstain=inf",
        "iou=secret",
        "iou=.5&iou=.4",
        "path=secret",
    ],
)
def test_bad_thresholds_never_echo_user_input(client, options):
    response = client.post(
        "/api/analyze?" + options, content=picture(), headers=HEADERS
    )
    assert response.status_code == 422
    assert "secret" not in response.text


def test_errors_and_capacity_recovery(client):
    animated = picture(save_all=True, append_images=[Image.new("RGB", (6, 4))])
    for body, extra, status in [
        (b"", {}, 400),
        (b"private", {}, 400),
        (picture()[:-20], {}, 400),
        (picture("JPEG"), {}, 400),
        (animated, {}, 400),
        (picture(), {"Content-Length": "2"}, 400),
        (picture(), {"Content-Length": "-1"}, 400),
        (picture(), {"Content-Length": str(service.MAX_BYTES + 1)}, 413),
        (picture(size=(service.MAX_SIDE + 1, 1)), {}, 413),
        (picture(), {"content-type": "multipart/form-data"}, 415),
        (picture(), {"content-encoding": "gzip"}, 415),
    ]:
        response = client.post("/api/analyze", content=body, headers=HEADERS | extra)
        assert response.status_code == status
        assert "private" not in response.text
    assert (
        client.post("/api/analyze", content=picture(), headers=HEADERS).status_code
        == 200
    )


def test_dimensions_checked_before_loading_pixels(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_PIXELS", 16)
    for fmt in ("PNG", "JPEG", "WEBP"):
        response = client.post(
            "/api/analyze",
            headers={"content-type": "image/" + fmt.lower()},
            content=picture(fmt),
        )
        assert response.status_code == 413


def test_stream_limits_without_length_and_upload_timeout(monkeypatch):
    monkeypatch.setattr(service, "MAX_BYTES", 8)
    monkeypatch.setattr(service, "UPLOAD_TIMEOUT_S", 0.05)

    async def large():
        yield b"12345678"
        yield b"9"
        pytest.fail("Read past the byte limit")

    async def slow():
        yield b"1"
        await asyncio.sleep(1)

    async def exercise():
        transport = httpx.ASGITransport(app=service.create_app(Engine()))
        async with httpx.AsyncClient(transport=transport, base_url=LOCAL) as client:
            for body, status in ((large(), 413), (slow(), 408)):
                response = await client.post(
                    "/api/analyze", headers=HEADERS, content=body
                )
                assert response.status_code == status
            assert "equine_analyze_in_flight 0" in (await client.get("/metrics")).text

    asyncio.run(exercise())


def test_bad_engine_output_is_private_and_releases_slot():
    class Failing(Engine):
        def analyze(self, image, **options):
            if not self.calls:
                self.calls.append("failed")
                raise RuntimeError("private/path/model.pt")
            return [{"detection_score": float("nan")}]

    with TestClient(service.create_app(Failing()), base_url=LOCAL) as client:
        for _ in range(2):
            response = client.post("/api/analyze", content=picture(), headers=HEADERS)
            assert response.status_code == 500
            assert response.json() == {"detail": "Image analysis failed."}
        metrics = client.get("/metrics").text
        assert 'equine_analyze_requests_total{status="500"} 2' in metrics
        assert "equine_pipeline_seconds_count 0" in metrics
        assert "private" not in metrics


def test_busy_worker_does_not_block_health_or_queue_another_image():
    started, finish = Event(), Event()

    class Slow(Engine):
        def analyze(self, image, **options):
            started.set()
            assert finish.wait(5)
            return [
                {
                    "box_xyxy": [1, 0, 4, 2],
                    "breed": "Arabian",
                    "detection_score": 0.75,
                    "top3": [],
                }
            ]

    async def exercise():
        transport = httpx.ASGITransport(app=service.create_app(Slow()))
        async with httpx.AsyncClient(transport=transport, base_url=LOCAL) as client:

            async def upload():
                return await client.post(
                    "/api/analyze", headers=HEADERS, content=picture()
                )

            first = asyncio.create_task(upload())
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert (await client.get("/api/health")).status_code == 200
                assert (
                    "equine_analyze_in_flight 1" in (await client.get("/metrics")).text
                )
                busy = await upload()
                assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
            finally:
                finish.set()
            assert (await first).json()["horses"][0]["breed"] == "Arabian"
            assert (await upload()).status_code == 200
            metrics = (await client.get("/metrics")).text
            assert "equine_pipeline_seconds_count 2" in metrics
            assert "equine_horses_total 2" in metrics
            assert 'equine_analyze_requests_total{status="503"} 1' in metrics
            assert "Arabian" not in metrics and "detector.pt" not in metrics

    asyncio.run(exercise())


def test_cancelling_client_does_not_allow_concurrent_use_of_engine():
    started, finish = Event(), Event()

    class Slow(Engine):
        def analyze(self, image, **options):
            started.set()
            assert finish.wait(5)
            return []

    async def exercise():
        transport = httpx.ASGITransport(app=service.create_app(Slow()))
        async with httpx.AsyncClient(transport=transport, base_url=LOCAL) as client:
            first = asyncio.create_task(
                client.post("/api/analyze", headers=HEADERS, content=picture())
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                response = await client.post(
                    "/api/analyze", headers=HEADERS, content=picture()
                )
                assert response.status_code == 503
            finally:
                finish.set()
            async with asyncio.timeout(2):
                while (
                    "equine_analyze_in_flight 1" in (await client.get("/metrics")).text
                ):
                    await asyncio.sleep(0.01)
            assert (
                await client.post("/api/analyze", headers=HEADERS, content=picture())
            ).status_code == 200

    asyncio.run(exercise())


def test_webp_canvas_is_bounded_before_native_decode(client, monkeypatch):
    def unexpected_decode(*args, **kwargs):
        pytest.fail("Unsafe canvas reached the decoder")

    monkeypatch.setattr(Image, "open", unexpected_decode)
    # In extended WebP, the width and height fields each store dimension minus one.
    prefix = b"RIFF" + bytes(4) + b"WEBPVP8X" + bytes(8)
    for width, height in ((9000, 1), (5000, 5000)):
        raw = (
            prefix
            + (width - 1).to_bytes(3, "little")
            + (height - 1).to_bytes(3, "little")
        )
        response = client.post(
            "/api/analyze", content=raw, headers={"content-type": "image/webp"}
        )
        assert response.status_code == 413


def test_ambiguous_media_type_rejected(client):
    response = client.post(
        "/api/analyze",
        content=picture(),
        headers=[("Content-Type", "image/png"), ("Content-Type", "image/jpeg")],
    )
    assert response.status_code == 415

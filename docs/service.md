# Local photo analysis API

Follow the [project setup](../README.md) from the repository root. Run `python serve_breeds.py` with trusted local PyTorch checkpoints or `python serve_breeds.py --release artifacts/onnx` with a verified ONNX release. Open [the inspector](http://127.0.0.1:8020/) or send a photo directly.

```bash
base=http://127.0.0.1:8020
curl -fsS "$base/api/health"
curl -fsS "$base/api/analyze?confidence=0.25&iou=0.45&abstain=0.5" \
  -H 'Content-Type: image/png' \
  --data-binary @data/images/combined_7_horses.png
curl -fsS "$base/metrics"
```

## Request contract

`GET /api/health` returns `status`, `model` and `limits`. A ready service has a loaded engine. A separate request may already be using it.

`POST /api/analyze` takes the raw bytes of one still image. Set `Content-Type` to `image/jpeg`, `image/png` or `image/webp`. The maximum encoded size is 10 MiB (10,485,760 bytes). The image must fit within 16,000,000 pixels and 8,192 pixels on either axis. Streaming uploads have a 15-second deadline. The handler checks the count as bytes arrive, including when there is no Content-Length.

Each optional query parameter accepts one finite number between 0 and 1 inclusive.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `confidence` | 0.25 | Detector score threshold for horse candidates |
| `iou` | 0.45 | Intersection-over-union threshold for suppressing overlapping boxes |
| `abstain` | 0.0 | Withhold a breed label below this top classifier score |

The response includes the applied thresholds and the following fields.

| Field | Meaning |
| --- | --- |
| `width`, `height` | Pixel dimensions after applying EXIF orientation. Draw boxes on the oriented photo. |
| `horses` | Array of detections. An empty array means the detector retained no horse boxes. |
| `pipeline_ms` | Engine execution time in milliseconds, excluding upload, decoding and response serialization. |
| `model` | Runtime, detector input size, checkpoint names and SHA-256 fingerprints of the source checkpoints. The split fingerprint may be null. |

Each horse includes `box_xyxy` in pixels with exclusive right and bottom edges, `detection_score`, `breed`, and `top3` entries containing `breed` and `score`. Abstention returns a null `breed` and keeps the ranked scores for inspection. A high score cannot establish a horse's ancestry.

## Capacity and errors

A single process admits one upload or inference at a time. Decode and model work run on a worker thread so health and metrics stay responsive. If a client disconnects after inference begins, that worker retains its slot until completion. A second image is rejected immediately without waiting in a queue.

API errors carry a short `detail` message.

| HTTP status | What to do |
| --- | --- |
| 400 | Check that the file is complete, still and matches its media type. |
| 403 | Use the loopback URL and load the UI from the same origin. |
| 408 | Retry the timed-out upload. |
| 413 | Reduce encoded size or image dimensions. |
| 415 | Send raw JPEG, PNG or WebP bytes without HTTP compression or multipart wrapping. |
| 422 | Check parameter names, ranges and duplicates. |
| 500 | Check the local model installation and release compatibility. |
| 503 | Wait at least the number of seconds in `Retry-After` before retrying. |

## Privacy and metrics

Keep the server bound to loopback. The container port must also be published on loopback only. Host checks allow `127.0.0.1`, `localhost` and `[::1]` with an optional port. Browser requests with a foreign origin are rejected. These checks do not authenticate local programs. Serve only trusted UI files from the site directory.

The handler processes image bytes in memory and saves no uploads, crops or prediction records. The CLI disables access logs. The Prometheus endpoint `GET /metrics` reports process-local aggregates that reset on restart.

- `equine_analyze_requests_total{status="…"}` counts analysis responses by HTTP status.
- `equine_analyze_in_flight` is 1 while the upload or inference slot is occupied.
- `equine_horses_total` counts detections in successful analyses, including those with a withheld breed.
- `equine_pipeline_seconds_count` and `equine_pipeline_seconds_sum` report successful analyses and their total engine time in seconds.

Run `python -m pytest -q tests/test_service.py` in the studio environment to exercise the API with an in-process test engine. These tests need no checkpoint downloads or listening port.

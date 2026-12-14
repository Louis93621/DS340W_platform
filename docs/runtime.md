# Run Equine Atlas locally

The `equine-atlas` workflow artifact contains the offline study. Extract the archive and open `index.html` with the other files beside it. If a browser restricts local files, run `python -m http.server 8080 --bind 127.0.0.1` from the extracted folder and visit [the study](http://127.0.0.1:8080/). Opening a photograph of your own requires the service below.

## Local inference bundle

Extract the `equine-atlas-runtime` workflow artifact. Run from the folder containing `compose.yaml`. This bundle already contains the verified ONNX files and the static study. The initial Docker build installs the runtime dependencies from PyPI. No separate model download or GPU is required.

```bash
docker compose up -d --build --wait
```

Open [the inspector](http://127.0.0.1:8020/). Use **Open photo** or drag a JPEG, PNG or WebP onto the photo. Select a numbered horse or use the left and right arrows in the thumbnail row. The browser uses unrounded scores to apply the cutoff to all horses in a JSON export. A withheld breed is `null`. The ranked candidates remain visible.

Open [the health endpoint](http://127.0.0.1:8020/api/health) to check the exact model hashes. See the [HTTP contract](service.md) for image limits and metrics. Stop the service with `docker compose down`. To avoid a local port conflict, set `ATLAS_PORT` before starting Compose.

If Docker is unavailable, use Python 3.12 on Linux x86-64 in the extracted bundle.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-server.txt
python serve_breeds.py --release artifacts/onnx --site artifacts/studio
```

## From a source checkout

Install the training and export environment documented in the repository README. Create the two build inputs before running Compose. Each command expects a new output folder to avoid overwriting an existing study or release.

```bash
python scripts/build_studio.py
python export_breeds.py --output artifacts/onnx
docker compose up -d --build --wait
```

The image copies only the inference code, the exported release and the offline study. Rebuild after changing any of them. It runs as UID 10001 with a read-only root filesystem and a temporary directory in memory. The Docker port binds to loopback. The service has no user authentication. Keep it off public networks and use trusted model bundles only.

The three example photos use recorded predictions, even if you load a different model for uploads. The model study uses the same 72 labeled whole photos for the two reference runs. It contains no private uploads. Exported JSON includes the filename, model identifiers, boxes and scores. Handle exported results as private data.

The source project is [DS340W_platform](https://github.com/Louis93621/DS340W_platform). It builds on YOLOv9 and YOLOv5. Refer to the included license and verify original photo and checkpoint permissions before redistribution or commercial use.

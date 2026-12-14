"""Start a single-worker, loopback-only photo inspector."""

import argparse
import tempfile
from pathlib import Path

import cv2
import uvicorn

from equine.service import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, help="Verified two-stage ONNX directory"
    )
    parser.add_argument(
        "--classifier", type=Path, help="Trusted local PyTorch checkpoint"
    )
    parser.add_argument(
        "--detector", type=Path, help="Trusted local PyTorch checkpoint"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--site", type=Path, help="Use a prebuilt inspector")
    parser.add_argument(
        "--container", action="store_true", help="Only behind a loopback container port"
    )
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.port <= 65535:
        parser.error("Use positive threads and a port between 1 and 65535")
    cv2.setNumThreads(1)
    if args.release:
        if args.classifier or args.detector:
            parser.error("Choose either --release or PyTorch checkpoints")
        from equine.onnx_engine import OnnxEngine

        engine = OnnxEngine(args.release, args.threads)
        engine.metadata = {**engine.metadata, "runtime": "onnxruntime"}
    else:
        from equine.torch_engine import CLASSIFIER, DETECTOR, TorchEngine

        engine = TorchEngine(
            args.detector or DETECTOR, args.classifier or CLASSIFIER, args.threads
        )

    with tempfile.TemporaryDirectory(prefix="equine-") as root:
        site = args.site
        if site is None:
            from scripts.build_studio import build

            site = Path(root) / "studio"
            build(site)
        if (
            not (site / "index.html").is_file()
            or not (site / "study-data.js").is_file()
        ):
            parser.error("Missing inspector. Run python scripts/build_studio.py first.")
        uvicorn.run(
            create_app(engine, site),
            host="0.0.0.0" if args.container else "127.0.0.1",
            port=args.port,
            proxy_headers=False,
            access_log=False,
            ws="none",
        )


if __name__ == "__main__":
    main()

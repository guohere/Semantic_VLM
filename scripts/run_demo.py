"""Launch the FastAPI backend and/or Gradio UI demonstrator.

Examples:
  # Run FastAPI backend only (default port 8000):
  python scripts/run_demo.py --mode api --backend mock

  # Run Gradio UI connected to FastAPI backend:
  python scripts/run_demo.py --mode ui --api-url http://127.0.0.1:8000

  # Run both FastAPI + Gradio together (or standalone Gradio in Colab with --share):
  python scripts/run_demo.py --mode both --backend mock
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Semantic VLM FastAPI + Gradio Demo.")
    parser.add_argument("--mode", choices=["api", "ui", "both"], default="both")
    parser.add_argument("--backend", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--calibrator", default=None)
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=7860)
    parser.add_argument("--api-url", default=None, help="Connect Gradio UI to an existing FastAPI URL.")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link (useful in Colab).")
    args = parser.parse_args()

    from semantic_vlm.app.service import AuditInferenceService

    service = None
    if args.mode in ("api", "both") or not args.api_url:
        service = AuditInferenceService(
            backend=args.backend,
            config_path=args.config,
            calibrator_path=args.calibrator,
            lora_adapter_path=args.lora_adapter,
        )

    if args.mode == "api":
        import uvicorn
        from semantic_vlm.app.api import create_app

        app = create_app(service=service)
        uvicorn.run(app, host=args.host, port=args.api_port)
        return

    if args.mode == "both":
        import uvicorn
        from semantic_vlm.app.api import create_app
        from semantic_vlm.app.ui import build_gradio_app

        app = create_app(service=service)
        server_thread = threading.Thread(
            target=uvicorn.run,
            kwargs={"app": app, "host": args.host, "port": args.api_port, "log_level": "warning"},
            daemon=True,
        )
        server_thread.start()
        time.sleep(1.0)
        api_url = f"http://{args.host}:{args.api_port}"
        print(f"FastAPI backend running at {api_url} (Swagger docs: {api_url}/docs)")
        demo = build_gradio_app(api_url=api_url)
        demo.launch(server_name=args.host, server_port=args.ui_port, share=args.share)
        return

    # mode == "ui"
    from semantic_vlm.app.ui import build_gradio_app

    demo = build_gradio_app(service=service if not args.api_url else None, api_url=args.api_url)
    demo.launch(server_name=args.host, server_port=args.ui_port, share=args.share)


if __name__ == "__main__":
    main()

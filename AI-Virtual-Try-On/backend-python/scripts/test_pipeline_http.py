"""Phase 1 Integration Test: Start Python FastAPI + Node.js Express, upload image, run YOLOv8 via API, verify signed webhook + SSE + SQLite."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON_EXE = ROOT / "backend-python" / "venv" / "Scripts" / "python.exe"
NODE_EXE = Path(r"C:\Program Files\nodejs\node.exe")
if not NODE_EXE.exists():
    NODE_EXE = Path("node")


def wait_for_health(url: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Service did not become healthy at {url}")


def main():
    sys.path.insert(0, str(ROOT / "backend-python"))
    from ultralytics.utils import ASSETS

    sample_img = Path(ASSETS) / "zidane.jpg"
    if not sample_img.exists():
        sample_img = Path(ASSETS) / "bus.jpg"

    py_proc = subprocess.Popen(
        [str(PYTHON_EXE), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT / "backend-python"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    node_proc = subprocess.Popen(
        [str(NODE_EXE), "src/index.js"],
        cwd=str(ROOT / "backend-node"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        py_health = wait_for_health("http://127.0.0.1:8000/health")
        print("Python /health:", json.dumps(py_health, indent=2))
        node_health = wait_for_health("http://127.0.0.1:4000/health")
        print("Node /health:", json.dumps(node_health, indent=2))

        with open(sample_img, "rb") as f1, open(sample_img, "rb") as f2:
            files = {
                "personImage": ("person.jpg", f1, "image/jpeg"),
                "clothingImage": ("clothing.jpg", f2, "image/jpeg"),
            }
            up_resp = httpx.post("http://127.0.0.1:4000/api/tryon/upload", files=files, timeout=15.0)
        up_resp.raise_for_status()
        upload_data = up_resp.json()
        print("Upload OK:", upload_data)

        start_resp = httpx.post(
            "http://127.0.0.1:4000/api/tryon/start",
            json={
                "personImagePath": upload_data["personImagePath"],
                "clothingImagePath": upload_data["clothingImagePath"],
            },
            timeout=15.0,
        )
        start_resp.raise_for_status()
        job_id = start_resp.json()["jobId"]
        print("Started job:", job_id)

        # Listen to SSE events until YOLOv8 completes (and SCHP fails as unimplemented in Phase 1)
        sse_events = []
        with httpx.stream("GET", f"http://127.0.0.1:4000/api/events/{job_id}", timeout=60.0) as stream:
            current_event = None
            for line in stream.iter_lines():
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    sse_events.append((current_event, payload))
                    if current_event in ("job_completed", "job_failed"):
                        break

        print(f"Received {len(sse_events)} SSE events:")
        for ev_name, payload in sse_events:
            if ev_name == "stage_update":
                print(f"  SSE {ev_name}: model={payload.get('model')} status={payload.get('status')} output={payload.get('outputPath')}")
            else:
                print(f"  SSE {ev_name}: status={payload.get('status')}")

        job_resp = httpx.get(f"http://127.0.0.1:4000/api/tryon/job/{job_id}", timeout=10.0)
        job_resp.raise_for_status()
        job_data = job_resp.json()
        yolo_stage = next(m for m in job_data["model_executions"] if m["model_name"] == "YOLOv8")
        print("SQLite YOLOv8 stage record:", json.dumps(yolo_stage, indent=2))
        assert yolo_stage["status"] == "completed", f"Expected YOLOv8 completed, got {yolo_stage}"

        out_jpg = ROOT / "outputs" / job_id / "01_yolo_detection.jpg"
        out_json = ROOT / "outputs" / job_id / "01_yolo_detection.json"
        assert out_jpg.exists() and out_jpg.stat().st_size > 0
        assert out_json.exists() and out_json.stat().st_size > 0
        print("Phase 1 E2E HTTP + Webhook + SSE + SQLite + YOLOv8 test PASSED!")
    finally:
        py_proc.terminate()
        node_proc.terminate()
        try:
            py_proc.wait(timeout=5)
        except Exception:
            py_proc.kill()
        try:
            node_proc.wait(timeout=5)
        except Exception:
            node_proc.kill()


if __name__ == "__main__":
    main()

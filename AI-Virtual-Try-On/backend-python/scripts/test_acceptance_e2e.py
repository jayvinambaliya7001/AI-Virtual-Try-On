"""Full End-to-End Acceptance Test across Python FastAPI, Node.js Express, React Vite, SQLite, Signed Webhooks, and SSE."""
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
NPM_CMD = Path(r"C:\Program Files\nodejs\npm.cmd")


def wait_for_http(url: str, timeout: float = 60.0) -> httpx.Response:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=2.5)
            if r.status_code == 200:
                return r
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Service did not respond at {url} within {timeout}s")


def main():
    ex_dir = ROOT / "backend-python" / "repos" / "idm_vton" / "gradio_demo" / "example"
    person_img = sorted((ex_dir / "human").glob("*.*"))[0]
    cloth_img = sorted((ex_dir / "cloth").glob("*.*"))[0]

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
    ui_env = os.environ.copy()
    ui_env["PATH"] = r"C:\Program Files\nodejs;" + ui_env.get("PATH", "")
    ui_proc = subprocess.Popen(
        [str(NPM_CMD), "run", "dev"],
        cwd=str(ROOT / "frontend"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=ui_env,
    )

    try:
        py_health = wait_for_http("http://127.0.0.1:8000/health").json()
        node_health = wait_for_http("http://127.0.0.1:4000/health").json()
        ui_resp = wait_for_http("http://127.0.0.1:5173")
        print("Python /health:", py_health["status"], py_health["device_name"])
        print("Node /health:", node_health["status"])
        print("React UI HTTP:", ui_resp.status_code)

        # Test React Vite proxy to Node API
        proxy_health = httpx.get("http://127.0.0.1:5173/api/health", timeout=20.0)
        assert proxy_health.status_code == 200, f"Expected 200 from /api/health, got {proxy_health.status_code}"
        print("Vite proxy -> Node /api/health OK:", proxy_health.json()["python"]["device_name"])
        hist = httpx.get("http://127.0.0.1:5173/api/tryon/history", timeout=15.0)
        hist.raise_for_status()
        print("Vite proxy -> Node /api/tryon/history OK")

        with open(person_img, "rb") as f1, open(cloth_img, "rb") as f2:
            up = httpx.post(
                "http://127.0.0.1:5173/api/tryon/upload",
                files={
                    "personImage": (person_img.name, f1, "image/jpeg"),
                    "clothingImage": (cloth_img.name, f2, "image/jpeg"),
                },
                timeout=15.0,
            )
        up.raise_for_status()
        upload_data = up.json()
        print("Uploaded via Vite->Node:", upload_data)

        start = httpx.post(
            "http://127.0.0.1:5173/api/tryon/start",
            json={
                "personImagePath": upload_data["personImagePath"],
                "clothingImagePath": upload_data["clothingImagePath"],
            },
            timeout=15.0,
        )
        start.raise_for_status()
        job_id = start.json()["jobId"]
        print("Started pipeline job:", job_id)

        events = []
        with httpx.stream("GET", f"http://127.0.0.1:4000/api/events/{job_id}", timeout=1800.0) as stream:
            cur_ev = None
            for line in stream.iter_lines():
                if line.startswith("event:"):
                    cur_ev = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    events.append((cur_ev, payload))
                    if cur_ev == "stage_update":
                        print(f"  [SSE] {payload.get('model')}: {payload.get('status')} -> {payload.get('outputPath')}")
                    elif cur_ev in ("job_completed", "job_failed"):
                        print(f"  [SSE] {cur_ev}: status={payload.get('status')}")
                        break

        job_detail = httpx.get(f"http://127.0.0.1:4000/api/tryon/job/{job_id}", timeout=10.0).json()
        print("Final job status:", job_detail["status"])
        assert job_detail["status"] == "completed", f"Job failed: {job_detail}"

        dl = httpx.get(f"http://127.0.0.1:4000/api/tryon/download/{job_id}", timeout=15.0)
        assert dl.status_code == 200 and len(dl.content) > 1000
        print(f"Download endpoint OK ({len(dl.content)} bytes)")

        expected_files = [
            "01_yolo_detection.jpg",
            "01_yolo_detection.json",
            "02_schp_segmentation.png",
            "02_schp_visualization.jpg",
            "03_dwpose_keypoints.json",
            "03_dwpose_skeleton.jpg",
            "04_densepose_map.png",
            "05_final_tryon.png",
        ]
        out_dir = ROOT / "outputs" / job_id
        for fname in expected_files:
            p = out_dir / fname
            assert p.exists() and p.stat().st_size > 0, f"Missing output file: {p}"
        print("All 8 output files verified on disk for", job_id)
        print("ACCEPTANCE TEST PASSED!")
    finally:
        for proc in (py_proc, node_proc, ui_proc):
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()

# Sentry Box

A self-hosted AI security appliance built from a decommissioned Dell OptiPlex — real-time object detection, multi-person tracking, event logging, and a natural-language query interface, running entirely offline on CPU-only hardware.

## What it does

- Live object detection and tracking via YOLOv8, optimized with Intel OpenVINO for CPU-only inference
- Persistent multi-object tracking (ByteTrack) — each detected person gets a stable ID across frames
- Event-driven logging (entered/left), not noisy per-frame spam
- Web dashboard with live annotated video feed + event log, accessible from any browser on the network
- Ask plain-English questions about what's happened via a locally-run LLM (Llama 3.2 3B via Ollama) — fully offline, zero API cost
- Runs as a self-starting systemd service — survives reboots with no manual intervention

## Hardware

- Decommissioned Dell OptiPlex (CPU-only, no GPU)
- Logitech USB webcam
- Built entirely from $0 in new hardware

## Performance

Benchmarked three inference backends on the same CPU-only hardware:

| Backend | FPS | Latency |
|---|---|---|
| PyTorch (baseline) | 18.46 | 54.2ms |
| ONNX Runtime | 10.76 | 92.9ms |
| OpenVINO | 20.62 | 48.5ms |

OpenVINO was selected as the production backend after benchmarking showed a ~12% FPS improvement and ~10% latency reduction over the PyTorch baseline. ONNX Runtime underperformed the baseline in this configuration.

## Stack

Python, OpenCV, Ultralytics YOLOv8, Flask, Intel OpenVINO, Ollama (Llama 3.2 3B), systemd

## Setup

\`\`\`bash
git clone https://github.com/cymmerman/Sentry-Box.git
cd Sentry-Box
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='openvino')"
python3 stream.py
\`\`\`

Visit http://<device-ip>:5000

## Deploying as a service

See `sentry-box.service` for the systemd unit file used to run this as a self-starting background service.

## Lessons learned

- Headless Ubuntu Server requires manually installing libgl1 and related graphics libraries for OpenCV to import successfully
- systemd services don't inherit your interactive shell's group memberships — accessing /dev/video0 required adding the user to the video group explicitly
- Default ByteTrack thresholds caused ID churn on a static camera; tuning conf and iou thresholds fixed persistent ID stability
- ONNX Runtime isn't automatically faster than native PyTorch — benchmark before assuming

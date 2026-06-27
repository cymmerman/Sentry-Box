import cv2
import time
from ultralytics import YOLO

model = YOLO("yolov8n_openvino_model/")
cap = cv2.VideoCapture(0)

frame_count = 0
start_time = time.time()
test_duration = 30

print(f"Running OpenVINO benchmark for {test_duration} seconds...")

while time.time() - start_time < test_duration:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml", conf=0.4, iou=0.5)
    frame_count += 1

elapsed = time.time() - start_time
fps = frame_count / elapsed

print(f"\n--- OpenVINO Benchmark Results ---")
print(f"Frames processed: {frame_count}")
print(f"Elapsed time: {elapsed:.2f}s")
print(f"Average FPS: {fps:.2f}")
print(f"Average latency per frame: {(elapsed/frame_count)*1000:.1f}ms")

cap.release()

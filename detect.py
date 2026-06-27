import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
	print ("Error: could not open camera")
	exit()

print ("Camera opened. Press Ctrl+C in  terminal to stop")

while True:
	ret, frame = cap.read()
	if not ret:
		print ("Failed to grab frame")
		break

	results = model(frame, verbose=False)

	for r in results:
		for box in r.boxes:
			cls_id = int(box.cls[0])
			label = model.names[cls_id]
			conf = float(box.conf[0])
			if conf > 0.5:
				print (f"Detected: {label} ({conf:2f})")

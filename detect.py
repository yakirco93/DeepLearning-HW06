import os
import time
import cv2
import torch
from ultralytics import YOLO

device = ('cuda' if torch.cuda.is_available()
          else 'mps' if torch.backends.mps.is_available()
          else 'cpu')
print(f"Device: {device.upper()}")

WEIGHTS = "./runs/pose/train/weights/best.pt"
OUTPUT  = "./runs/pose/predict/successful_attempt.mp4"

if not os.path.exists(WEIGHTS):
    print(f"ERROR: weights not found at {WEIGHTS}")
    print("Place best.pt there and re-run.")
    exit(1)

print(f"Loading weights: {WEIGHTS}")
model = YOLO(WEIGHTS)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    exit(1)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
out = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))

print("Recording 8 seconds — show your hand to the camera. Press Q to stop early.")
start = time.time()
frame_count = 0
while (time.time() - start) < 8.0:
    ret, frame = cap.read()
    if not ret:
        break

    # Pass BGR directly — YOLO handles it internally
    results = model.predict(frame, imgsz=640, device=device, verbose=False, conf=0.1)

    n = len(results[0].boxes) if results[0].boxes is not None else 0
    if frame_count % 30 == 0:
        print(f"  t={time.time()-start:.1f}s  detections: {n}")

    annotated = results[0].plot()
    out.write(annotated)
    cv2.imshow("Hand Pose — Press Q to stop", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    frame_count += 1

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Saved: {OUTPUT}")

from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

model.predict(
    source=0,
    show=True,
    save=True,
    conf=0.5,
    project="runs",
    name="failed_attempt"
)

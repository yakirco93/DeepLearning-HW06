 -*- coding: utf-8 -*-
"""
Created on Sat Dec 27 18:53:48 2025

@author: IdanLT
"""

from ultralytics import YOLO

# 1. Load a pre-trained YOLOv8 Pose model
# The 'n' stands for nano - runs super fast on CPU/Laptop
model = YOLO('yolov8n-pose.pt') 

# 2. Run inference on a source (webcam or video)
# show=True opens a window with the skeleton drawn automatically
results = model(source=0, show=True, conf=0.5) 

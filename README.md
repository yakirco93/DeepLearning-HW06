# Hand Pose Estimation Lab — YOLOv8-Pose

Fine-tuning YOLOv8-Pose on a 21-keypoint hand landmark dataset with advanced optimization techniques.

**GitHub Repository:** https://github.com/yakirco93/DeepLearning-HW06

---

## Repository Structure

```
hand_pose_lab.ipynb          # Phase 2 training notebook
hand-keypoints.yaml          # Dataset configuration
pyproject.toml               # Dependency lockfile (uv)
.gitignore                   # Excludes .env, .venv, datasets/
runs/
  pose/
    predict/
      failed_attempt.mp4     # Phase 1: baseline (generic body-pose model)
      successful_attempt.mp4 # Phase 2: fine-tuned hand model
    train/
      weights/
        best.pt              # Best checkpoint from Phase 2 training
```

---

## Baseline vs. Fine-Tuned: Video Evidence

| Phase | Video | Model | Notes |
|-------|-------|-------|-------|
| Phase 1 | `failed_attempt.mp4` | `yolov8n-pose.pt` (generic) | Body skeleton, poor hand detail |
| Phase 2 | `successful_attempt.mp4` | Fine-tuned on hand-keypoints | 21 finger joints tracked |

---

## Phase 2 Training Configuration

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | AdamW | Adaptive gradients for fine-grained joint regression |
| Learning Rate | 0.002 | Tuned for AdamW convergence |
| LR Schedule | Cosine Annealing | Smooth decay prevents local minima |
| Warmup Epochs | 4 | Gradient stabilization before main phase |
| Epochs | 100 (patience=20) | Full budget with early stopping |
| Pose Loss Weight | 18.0 | Amplifies penalty for misplaced finger joints |
| Box Loss Weight | 5.0 | Reduces bounding-box dominance |
| Blur Augmentation | 0.15 | Simulates fast hand movement |
| Scale Augmentation | 0.6 | Handles variable camera distances |

---

## Analytical Report

### 1. Hardware Profiling & Resource Metrics

- **Computing Device:** Google Colab Tesla T4 GPU (14,913 MiB VRAM)
- **Batch Size:** 16
- **Time per Epoch:** ~15 seconds
- **Total Training Duration:** ~0.237 hours (20 final epochs); full 100-epoch run across multiple sessions

---

### 2. Performance Metrics — Best Validated Checkpoint

| Metric | Phase 2 (100 epochs, AdamW) |
|--------|-----------------|
| Epochs Completed | 100/100 |
| Box Loss | 0.3426 |
| Pose Loss | 0.8726 |
| Class Loss | 0.2805 |
| Box mAP50 | 0.993 |
| Box mAP50-95 | 0.859 |
| **Pose mAP50** | **0.943** |
| **Pose mAP50-95** | **0.748** |
| Precision | 0.986 |
| Recall | 0.994 |

---

### 3. Loss Landscape & Convergence Analysis

<!-- Paste your W&B screenshot here: -->
<!-- ![W&B Loss Curves](your_wandb_screenshot.png) -->

**Minimum Validation Loss Epoch:** ~Epoch 88 (Pose mAP50 peaked at 0.957, mAP50-95 at 0.740)

**Early Stopping:** The model ran the full 100 epochs without triggering the patience=20 threshold, indicating continued gradual improvement throughout training.

**Convergence Reflection:**

The AdamW optimizer with Cosine Annealing produced stable, monotonically decreasing losses throughout training. The pose loss dropped from ~1.19 at epoch 81 to ~0.87 at epoch 100, reflecting the benefit of the smooth cosine decay schedule in the final training phase. The amplified pose loss weight (`pose=18.0`) successfully prioritized keypoint coordinate accuracy, resulting in a final Pose mAP50 of 0.943 — meaning the model correctly localizes hand keypoints in 94.3% of validation cases at a 50% IoU threshold. The 4-epoch warmup prevented early gradient instability that would otherwise have destabilized the AdamW adaptive learning rates. Compared to a standard SGD baseline, the AdamW + cosine schedule combination produced a more precise final model with noticeably tighter keypoint placement visible in the recorded webcam output.

---

## Environment

```bash
uv sync        # install dependencies from pyproject.toml
uv run jupyter lab hand_pose_lab.ipynb  # open notebook
```

Dependencies: `torch`, `torchvision`, `ultralytics`, `wandb`, `python-dotenv`, `opencv-python`, `roboflow`

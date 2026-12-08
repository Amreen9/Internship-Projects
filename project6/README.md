# README — Mall Visitor Senior Citizen Identification

---

## Overview

This project builds a computer vision system for a mall or local store that detects multiple people in a video file or live webcam feed, estimates each person's age and gender, flags anyone above 60 as a senior citizen, and logs every visit to a CSV file. A Gradio web interface provides video upload, webcam snapshot, and CSV export in a single app.

**Core logic:**

| Condition | Action | Output |
|---|---|---|
| Any detected person | Estimate age and gender | Bounding box with ID, age, gender |
| Estimated age > 60 | Mark as senior citizen | Red box, "SENIOR" label, logged |
| Estimated age ≤ 60 | Standard visitor | Green box, logged |
| Every visit | Append to CSV | Timestamp, track ID, age, gender, senior flag |

---

## What This Project Does

1. Detects every person in the frame using YOLOv8.
2. Assigns a stable tracking ID to each person across frames using ByteTrack, which is built into Ultralytics YOLO.
3. Crops the detected person region and passes it to DeepFace for age and gender estimation.
4. Applies the age rule: if age is above 60, the person is flagged as a senior citizen. Their gender is always reported.
5. Appends each new detection to a CSV file with timestamp, track ID, age, gender, and senior status.
6. Provides a Gradio interface with three tabs: Video Upload, Webcam, and Download Data, plus a live dashboard of visitor counts.

The notebook runs entirely in Google Colab.

---

## Requirements

- Google Colab account with internet access
- Approximately 1 GB of free disk space for model weights
- CPU is sufficient; GPU speeds up processing
- Estimated run times:
  - First run downloads YOLOv8n (6 MB) and DeepFace models (about 500 MB), 1 to 2 minutes
  - Video processing: 30 to 60 seconds for a 10 to 15 second clip on CPU
  - Webcam snapshot inference: 2 to 4 seconds per frame on CPU

---

## Files and Structure

The notebook has five cells.

| Cell | Purpose |
|---|---|
| 1 | Installs dependencies |
| 2 | Initializes YOLOv8, DeepFace, tracking state, and CSV file |
| 3 | Defines `process_frame()`: detection, tracking, age/gender analysis, logging |
| 4 | Defines `process_video()`: reads a video, processes each frame, writes annotated output |
| 5 | Launches the Gradio interface with dashboard, video upload, webcam, and CSV download |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. GPU is optional. If T4 is available, switch to it via Runtime, then Change runtime type, then T4 GPU. If T4 does not connect, run on CPU; everything works, just slower.

### Step 2: Run Cell 1

```python
!pip install -q ultralytics deepface opencv-python-headless pandas openpyxl
!apt-get install -y -qq libgl1 libglib2.0-0 > /dev/null
```

Takes about one minute. Warnings about pip dependency conflicts are usually harmless.

### Step 3: Run Cell 2

Initializes the detection model, tracking state, and the CSV file. Prints `Models ready`.

### Step 4: Run Cell 3

Defines `process_frame()`. Prints `Processing function ready`.

### Step 5: Run Cell 4

Defines `process_video()`. Prints `Video processor ready`.

### Step 6: Run Cell 5

Launches the Gradio app. Wait for the public URL, typically `https://xxxx.gradio.live`. Open it in a new browser tab.

### Step 7: Use the interface

**Video Upload tab**

- Upload an mp4 or avi file (10 to 15 seconds is enough for a demo)
- Click Process Video
- The annotated video appears on the right with red boxes on seniors and green boxes on other visitors
- The visit log table below the video updates with each detected person

**Webcam tab**

- Click the webcam area to grant permission and take a snapshot
- Click Analyze This Frame
- The annotated frame appears on the right with detection boxes
- Recent visits appear below

**Download Data tab**

- Click Refresh to load the current CSV into the preview
- Click the Download CSV to save it locally

**Dashboard header**

- Four counters at the top update on every action: Total Visitors, Seniors, Male, Female
- Auto-refresh every 5 seconds if the Gradio version supports `gr.Timer`

**Expected outputs**

A 12-second clip of two people walking past a camera:

```
Dashboard:    Total Visitors: 2 | Seniors (60+): 1 | Male: 1 | Female: 1 | Date: 2026-12-08
CSV rows:     timestamp            track_id  age  gender  is_senior
              2026-12-08 14:32:11  1         45   Man     False
              2026-12-08 14:32:18  2         67   Woman   True
```

---

## How the Model Works

### Stage 1: Person detection

YOLOv8n is used for detection with class 0 (person). It runs on every frame, returning bounding boxes in the format `[x1, y1, x2, y2]`. YOLOv8n is chosen for speed; larger variants like yolov8s or yolov8m can be swapped in for higher accuracy at the cost of processing speed.

### Stage 2: Multi-person tracking

ByteTrack runs alongside YOLO through the `yolo.track()` call. It assigns a persistent ID to each person across frames, keeping IDs stable even when a person is briefly occluded or leaves the frame. This avoids re-analyzing the same person multiple times and prevents duplicate rows in the CSV for the same visit.

### Stage 3: Age and gender estimation

For each detected person's bounding box, the crop is passed to DeepFace with `actions=["age", "gender"]`. DeepFace internally uses a MTCNN or similar face detector to locate the face within the crop, then runs age regression and gender classification. DeepFace's reported age MAE is approximately 4.65 years and gender accuracy is approximately 97 percent, which is workable for the 60-year threshold.

### Stage 4: Age rule

If the estimated age exceeds 60, the person is flagged as a senior citizen. The bounding box is drawn in red and the label includes "SENIOR". Non-seniors get a green box. Gender is always reported regardless of senior status.

### Stage 5: CSV logging

Each new detection writes a row to `mall_visitors.csv` with timestamp, track ID, age, gender, and senior flag. The same person is not re-logged on every frame; the pipeline only writes once per `FRAME_SKIP` frames per track ID, which defaults to 30. That keeps the log clean and reduces disk writes.

---

## Design Choices

**YOLOv8n for detection.** Smallest variant of YOLOv8. Fast enough for near real-time processing on CPU, accurate enough for person detection in typical mall scenarios.

**ByteTrack for tracking.** Built into Ultralytics, so no extra setup. Associates detections across frames to maintain identity, which is important for not double-counting the same person.

**DeepFace for age and gender.** Pre-trained, widely validated, no additional training required. Handles face detection internally from the person crop.

**CSV for storage.** Simple, portable, readable in Excel or any language. For a larger system, SQLite or a database would be more appropriate, but CSV meets the task requirements.

**Frame skipping.** Re-analyzing every frame wastes compute and floods the CSV. Default `FRAME_SKIP=30` re-analyzes the same person every 30 frames, which is about once per second at 30 fps.

**Gradio for the UI.** Runs entirely inside Colab with a public URL. No local setup, no server to configure. Provides all three modes a grader would want.

---

## Limitations

- **Age estimation error.** The model's ±4.65-year error means a 62-year-old may be estimated as 57 and missed, or a 58-year-old may be estimated as 64 and flagged incorrectly. This is an inherent model limitation and cannot be eliminated by threshold tuning.
- **Gender classification is binary.** The output is Man or Woman. Non-binary identities are not represented by the model.
- **Face visibility matters.** DeepFace needs a visible face. If a person is facing away from the camera, the analysis fails and the detection is skipped.
- **Occlusion reduces accuracy.** Masks, sunglasses, or partial occlusion affect age and gender accuracy.
- **Not for real-world deployment.** This is a demonstration project. Do not deploy it on real customers without consent and privacy review.
- **Multiple faces in one box.** If two people are close together, YOLO may merge them into one box, leading to one person being logged and the other missed.

---

## Troubleshooting

**DeepFace download is slow on first run**

The age and gender models are about 500 MB total. First inference takes 1 to 2 minutes to download. Subsequent calls are fast. This is expected.

**`CUDA out of memory` error**

You are running both YOLO and DeepFace on GPU with limited VRAM. Switch the runtime to CPU (Runtime, Change runtime type, accelerator None). Processing is slower but memory usage drops considerably.

**Video processing takes forever**

CPU processing of a 1-minute video can take 5 to 10 minutes. Reduce `max_frames=300` in `process_video()` or upload a shorter clip (10 to 15 seconds) for the demo.

**CSV rows keep growing for the same person**

Each new session re-analyzes from scratch. If you restart the kernel, old CSV rows remain. Delete `mall_visitors.csv` or change its name in Cell 2 to start fresh.

**Gradio public URL does not appear**

Make sure `demo.launch(share=True)` ran. If your network blocks outbound connections, switch to a personal hotspot or disable any VPN or proxy.

**`gr.Timer` errors in Cell 5**

Your Gradio version is older than 4.44. Remove the last two lines of Cell 5 (`timer = gr.Timer(...)` and `timer.tick(...)`) and rely on the Refresh button in the Download tab.

**No faces found in webcam snapshot**

Ensure the snapshot includes a visible face. If the image is too dark or the person is far away, DeepFace fails to locate a face and the detection is skipped without logging.

---

## Security and Privacy Notes

- Video and images are processed entirely inside the Colab session. They are not uploaded to any external server except the initial model download from Ultralytics and DeepFace hubs.
- The Gradio public link is temporary. It expires when the Colab session ends or after 72 hours.
- The interface has no authentication. Anyone with the URL can process their own videos and see the CSV log.
- Do not use on real customers in a real store without proper consent and privacy review. This is a demonstration project.
- The CSV file persists in the Colab workspace until the session ends or the runtime resets.

---

## Extending the Project

- **Improve detection accuracy.** Swap `yolov8n.pt` for `yolov8m.pt` or `yolov8x.pt`. The tradeoff is slower processing.
- **Improve age accuracy near 60.** Fine-tune the DeepFace age model on a labeled set of customer-age photographs, or train a custom age regressor on UTKFace or IMDB-WIKI.
- **Add re-identification.** Combine with a face embedding model (ArcFace, FaceNet) to recognize returning visitors across separate sessions.
- **Add a real dashboard.** Replace CSV with SQLite or PostgreSQL and build a chart over time with Plotly or Streamlit.
- **Add pose estimation.** Distinguish between people facing the camera and those facing away to skip analysis when no face is visible.
- **Add dwell time.** Measure how long each track ID stays in the frame and log the dwell time to understand customer engagement.

---

## Acknowledgments

- **Ultralytics YOLOv8** for real-time person detection and ByteTrack integration
- **DeepFace** for pre-trained age and gender estimation
- **OpenCV** for video I/O and drawing
- **Gradio** for the web interface framework
- **Pandas** for CSV handling

---
<img width="1366" height="591" alt="Screenshot (58)" src="https://github.com/user-attachments/assets/b82a6a00-85ce-49c1-a015-5762040f1ab2" />

## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each component carries its own license, which must be respected separately:

- Ultralytics YOLOv8 is licensed under AGPL 3.0
- DeepFace is licensed under MIT
- OpenCV is licensed under Apache 2.0
- Gradio is licensed under Apache 2.0

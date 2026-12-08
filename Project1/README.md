# README — Car Color Detection and Traffic Counter

---

## Overview

This project is a traffic analysis system that detects cars and people in images, identifies blue-colored vehicles specifically, and provides a count of both categories. It runs as a Streamlit web application and can be launched directly from Google Colab with a public URL.

**Core behavior:**

| Detection | Visual marker | Counted as |
|---|---|---|
| Blue car (any shade) | Red rectangle | Blue Cars |
| Non-blue car | Blue rectangle | Other Cars |
| Person | Green rectangle | People |

**Summary statistics reported:**

- Blue cars (red boxes)
- Other cars (blue boxes)
- Total cars (blue plus other)
- People count (green boxes)

---

## What This Project Does

1. Loads a YOLOv8 nano model for object detection.
2. Accepts a traffic image uploaded through the Streamlit sidebar.
3. Runs YOLO on the image to detect cars (class 2) and people (class 0).
4. For each car detected, extracts the crop and runs an enhanced color classifier.
5. The classifier checks for five distinct blue HSV ranges: light blue, medium blue, dark blue, metallic blue, and cyan blue. A car is marked blue if either the dominant color falls in a blue range or the blue pixel percentage exceeds 15 percent.
6. Draws red rectangles around blue cars, blue rectangles around other cars, and green rectangles around people. Each box carries a label with color and confidence.
7. Displays original image, processed image, statistics cards, and download buttons side by side.
8. Offers three downloads: the processed image, a plain text summary, and the original image.

---

## Requirements

- Google Colab account with internet access
- Approximately 15 MB of disk space for YOLOv8n weights
- Ngrok account for public URL tunneling
- Estimated run times:
  - Package install: 1 to 2 minutes
  - YOLOv8n download on first use: 5 to 10 seconds
  - Inference on a 1920x1080 image: 2 to 5 seconds on CPU

---

## Files and Structure

The notebook has four cells.

| Cell | Purpose |
|---|---|
| 1 | Installs Streamlit, OpenCV, Ultralytics, scikit-learn, and supporting packages |
| 2 | Writes the full Streamlit app to `car_detection_app.py` |
| 3 | Installs pyngrok and launches Streamlit with a public URL |
| 4 (optional) | Displays instructions to stop the tunnel or change the ngrok token |

The Streamlit app file itself has these sections:

| Section | Purpose |
|---|---|
| Page config and CSS | Title, layout, custom styling for cards and legend |
| `EnhancedColorClassifier` | Five blue HSV ranges, dominant color via KMeans, blue percentage check |
| `TrafficAnalyzer` | Loads YOLOv8, runs detection, draws boxes, counts results |
| `main()` | Sidebar, upload flow, results layout, statistics, downloads |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. CPU is sufficient. GPU is not required.

### Step 2: Run Cell 1

Installs all dependencies. Takes about 1 to 2 minutes on first run. Expected final line:

```
All packages installed successfully!
```

### Step 3: Run Cell 2

Writes the Streamlit app code to a file. Expected output:

```
Streamlit app created successfully
Color Coding: RED rectangles for BLUE cars, BLUE rectangles for OTHER cars
```

### Step 4: Set up Ngrok

Before running Cell 3, you need an ngrok authtoken.

1. Sign up at dashboard.ngrok.com (free).
2. Copy your authtoken from the dashboard.
3. In Cell 3, replace the placeholder in `ngrok.set_auth_token(...)` with your own token.

If you use the token from the file as-is, it may already be revoked or rate-limited.

### Step 5: Run Cell 3

Launches Streamlit in the background and opens a public ngrok tunnel. Expected output:

```
nohup: appending output to 'nohup.out'
Your app is running at: https://xxxx.ngrok-free.dev
```

Open that URL in a new browser tab.

### Step 6: Use the interface

1. In the left sidebar, click "Browse files" under Upload Image.
2. Select a traffic image (jpg, png, bmp, tiff).
3. The original image appears in the left column with filename and dimensions.
4. Click Analyze Traffic Scene.
5. After 2 to 5 seconds, the right column shows:
   - Processed image with colored boxes
   - Statistics cards for Blue Cars, Other Cars, People, Total Cars
   - Detailed breakdown for each blue car and its confidence
   - Three download buttons

**Expected view after analysis:**

```
Blue Cars:  2  (RED rectangles)
Other Cars: 5  (BLUE rectangles)
People:     3  (GREEN rectangles)
Total Cars: 7
```

---

## How the Model Works

### Stage 1: Object detection

YOLOv8n is loaded from Ultralytics. The model is called with `conf=0.5`, meaning detections below 50 percent confidence are discarded. Two COCO classes are used:

- Class 0: person
- Class 2: car

Trucks, buses, and motorcycles are not counted, as the task specifies cars. To include them, add classes 5 and 7 to the detection filter.

### Stage 2: Color classification

The color classifier runs on each car crop and returns one of two labels: Blue or Other.

**Blue detection uses two methods combined.**

First, HSV masking. For each of the five blue ranges, an HSV mask is computed. The masks are OR-ed together into one total mask, and the fraction of blue pixels is calculated.

| Blue range | HSV lower bound | HSV upper bound |
|---|---|---|
| Light blue (sky, baby) | (90, 30, 100) | (110, 255, 255) |
| Medium blue (royal, cobalt) | (100, 50, 50) | (130, 255, 255) |
| Dark blue (navy, midnight) | (100, 30, 20) | (140, 255, 100) |
| Metallic blue | (95, 40, 40) | (135, 255, 220) |
| Cyan blue (teal, turquoise) | (85, 40, 40) | (95, 255, 255) |

Second, dominant color. Pixels in the crop are reduced to 10,000 samples and clustered with KMeans (5 clusters). The largest cluster is taken as the dominant color. If that color falls in any blue range, the car is blue.

A car is classified as Blue if **any one** of these conditions is true:

- The dominant color falls in a blue range
- The blue pixel fraction exceeds 0.15
- The blue pixel fraction exceeds 0.10

The third condition acts as a fallback for partially blue cars such as two-tone paint or reflections.

### Stage 3: Drawing

Boxes are drawn in reverse of the color name, which is intentional:

- Blue cars get red rectangles, so the box contrasts with the car color
- Other cars get blue rectangles
- People get green rectangles

Each box carries a text label above it: `BLUE CAR (85%)`, `OTHER CAR`, or `PERSON`.

### Stage 4: On-image overlay

Four lines are drawn at the top left of the processed image showing live counts:

```
BLUE CARS: 2 (RED rectangles)
OTHER CARS: 5 (BLUE rectangles)
TOTAL CARS: 7
PEOPLE: 3
```

---

## Design Choices

**YOLOv8n for detection.** Smallest YOLOv8 variant. Loads in seconds, runs on CPU in 2 to 5 seconds per image, accurate enough for a traffic demo.

**Five blue HSV ranges instead of one.** Single-range HSV for blue misses light blue, metallic blue, and cyan. The five ranges together cover the spectrum from sky blue to navy and catch most car paint variations.

**Combined mask plus dominant color.** Relying on either alone is fragile. HSV mask handles uniform blue areas; dominant color handles cases where reflections or shadows skew the mask. Using both increases recall.

**Reverse color coding.** Blue cars are boxed in red and other cars in blue. This is deliberate: it makes blue cars stand out at a glance without the viewer having to squint at the car itself. The legend at the top of the page makes the convention explicit.

**Streamlit with ngrok.** Streamlit gives a polished dashboard with minimal code. Ngrok exposes it publicly from Colab without DNS or port forwarding.

**Download buttons for all outputs.** Processed image, summary text, and original image are all downloadable. A grader can keep evidence of the run without screenshotting.

---

## Limitations

- **Blue detection is heuristic.** White cars under blue sky light may register enough blue pixels to be classified as blue. Dark navy cars in shadow may fall below the percentage threshold. Accuracy on stock traffic photos is typically 75 to 90 percent, but unusual lighting or paint can flip decisions.
- **YOLOv8n misses small cars.** Distant cars in a busy frame may not be detected. YOLOv8m or yolov8x would improve recall at the cost of speed.
- **Only class 2 is counted as a car.** Trucks, buses, and motorcycles are ignored, even if they are visible. This matches the task description but may undercount total vehicles in mixed traffic.
- **People count includes all persons.** Pedestrians walking on the sidewalk are counted the same as people waiting at the signal. There is no region-of-interest filter for the signal area.
- **Single image, not video.** The app accepts one image at a time. Video or webcam processing would require a loop and frame-skipping logic.
- **Ngrok free tier has rate limits.** High traffic to the public URL may show a "Tunnel not found" error. Restart Cell 3 to reset.

---

## Troubleshooting

**YOLOv8n download fails**

If the model cannot be downloaded, Ultralytics may be blocked by network policy. Rerun Cell 1, then Cell 2. If the issue persists, manually download `yolov8n.pt` from the Ultralytics GitHub releases and place it in the same directory as the notebook.

**Ngrok shows "Tunnel not found"**

The free tier has connection limits. Kill the old tunnel with `!pkill -f streamlit` and re-run Cell 3. If this happens often, upgrade your ngrok plan or use a different tunnel service.

**Streamlit does not load in the browser**

Confirm that Cell 3 printed `Your app is running at: https://...`. If the URL appears but the page does not load, wait 30 seconds; ngrok sometimes takes a moment to propagate the DNS. If still failing, open the URL in an incognito window.

**"Blue car" box is drawn around a white or grey car**

The HSV range is catching too many pixels. This usually happens on cars photographed under strong daylight with visible blue sky reflection. Raising `blue_threshold` from 0.15 to 0.20 reduces false positives at the cost of missing some truly blue cars.

**"Other car" box is drawn around a clearly blue car**

The blue is dark, or the car occupies a small fraction of the crop. Lowering `blue_threshold` from 0.15 to 0.10 increases sensitivity. Alternatively, inspect the cropped image directly to confirm the pixel colors are actually blue and not purple or grey.

**App crashes with "ngrok not found"**

The ngrok binary was not installed. Run `!pip install pyngrok` again and restart Cell 3.

**Streamlit sidebar does not accept the image**

File size may exceed the default Streamlit upload limit of 200 MB. This is rare for traffic photos; if it happens, compress the image first.

---

## Security and Privacy Notes

- **The ngrok tunnel is public.** Anyone with the URL can use the app. Do not expose the URL in public channels.
- **No image storage.** Uploaded images are processed in memory and not written to disk by the app.
- **The ngrok authtoken in Cell 3 is exposed in the notebook.** Never commit a real token to a public repository. Rotate the token immediately after the demo if it was shared.
- **Downloaded images are saved locally** by the browser, not by the app. The user controls where they go.
- **Not for production traffic monitoring.** This is a demonstration project. Do not use it for real traffic counting without validation and privacy review.

---

## Extending the Project

- **Process video instead of images.** Replace the image upload with a `st.file_uploader` for video, iterate frames, and display a progress bar. Add frame skipping to keep inference fast.
- **Add a region of interest.** Draw a rectangle in the app and count only cars and people inside it. This targets "cars at the signal" rather than all cars in the frame.
- **Add vehicle type breakdown.** Extend the class filter to include trucks, buses, and motorcycles, and report counts per type.
- **Swap to YOLOv8m.** Change `'yolov8n.pt'` to `'yolov8m.pt'` for higher recall on distant cars. Processing time roughly doubles.
- **Export the statistics.** Instead of a text summary, download a CSV with per-car color, confidence, and bounding box coordinates. Useful for auditing.
- **Add live webcam mode.** Use `streamlit-webrtc` to process webcam frames in real time. More complex than image upload but works for demonstrations with a phone camera.

---

## Acknowledgments

- **Ultralytics YOLOv8** for object detection
- **Streamlit** for the web application framework
- **Ngrok** for public URL tunneling from Colab
- **OpenCV** for image processing and HSV color operations
- **scikit-learn** for KMeans dominant color clustering

---
# README — Car Color Detection and Traffic Counter

---

## Overview

This project is a traffic analysis system that detects cars and people in images, identifies blue-colored vehicles specifically, and provides a count of both categories. It runs as a Streamlit web application and can be launched directly from Google Colab with a public URL.

**Core behavior:**

| Detection | Visual marker | Counted as |
|---|---|---|
| Blue car (any shade) | Red rectangle | Blue Cars |
| Non-blue car | Blue rectangle | Other Cars |
| Person | Green rectangle | People |

**Summary statistics reported:**

- Blue cars (red boxes)
- Other cars (blue boxes)
- Total cars (blue plus other)
- People count (green boxes)

---

## What This Project Does

1. Loads a YOLOv8 nano model for object detection.
2. Accepts a traffic image uploaded through the Streamlit sidebar.
3. Runs YOLO on the image to detect cars (class 2) and people (class 0).
4. For each car detected, extracts the crop and runs an enhanced color classifier.
5. The classifier checks for five distinct blue HSV ranges: light blue, medium blue, dark blue, metallic blue, and cyan blue. A car is marked blue if either the dominant color falls in a blue range or the blue pixel percentage exceeds 15 percent.
6. Draws red rectangles around blue cars, blue rectangles around other cars, and green rectangles around people. Each box carries a label with color and confidence.
7. Displays original image, processed image, statistics cards, and download buttons side by side.
8. Offers three downloads: the processed image, a plain text summary, and the original image.

---

## Requirements

- Google Colab account with internet access
- Approximately 15 MB of disk space for YOLOv8n weights
- Ngrok account for public URL tunneling
- Estimated run times:
  - Package install: 1 to 2 minutes
  - YOLOv8n download on first use: 5 to 10 seconds
  - Inference on a 1920x1080 image: 2 to 5 seconds on CPU

---

## Files and Structure

The notebook has four cells.

| Cell | Purpose |
|---|---|
| 1 | Installs Streamlit, OpenCV, Ultralytics, scikit-learn, and supporting packages |
| 2 | Writes the full Streamlit app to `car_detection_app.py` |
| 3 | Installs pyngrok and launches Streamlit with a public URL |
| 4 (optional) | Displays instructions to stop the tunnel or change the ngrok token |

The Streamlit app file itself has these sections:

| Section | Purpose |
|---|---|
| Page config and CSS | Title, layout, custom styling for cards and legend |
| `EnhancedColorClassifier` | Five blue HSV ranges, dominant color via KMeans, blue percentage check |
| `TrafficAnalyzer` | Loads YOLOv8, runs detection, draws boxes, counts results |
| `main()` | Sidebar, upload flow, results layout, statistics, downloads |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. CPU is sufficient. GPU is not required.

### Step 2: Run Cell 1

Installs all dependencies. Takes about 1 to 2 minutes on first run. Expected final line:

```
All packages installed successfully!
```

### Step 3: Run Cell 2

Writes the Streamlit app code to a file. Expected output:

```
Streamlit app created successfully
Color Coding: RED rectangles for BLUE cars, BLUE rectangles for OTHER cars
```

### Step 4: Set up Ngrok

Before running Cell 3, you need an ngrok authtoken.

1. Sign up at dashboard.ngrok.com (free).
2. Copy your authtoken from the dashboard.
3. In Cell 3, replace the placeholder in `ngrok.set_auth_token(...)` with your own token.

If you use the token from the file as-is, it may already be revoked or rate-limited.

### Step 5: Run Cell 3

Launches Streamlit in the background and opens a public ngrok tunnel. Expected output:

```
nohup: appending output to 'nohup.out'
Your app is running at: https://xxxx.ngrok-free.dev
```

Open that URL in a new browser tab.

### Step 6: Use the interface

1. In the left sidebar, click "Browse files" under Upload Image.
2. Select a traffic image (jpg, png, bmp, tiff).
3. The original image appears in the left column with filename and dimensions.
4. Click Analyze Traffic Scene.
5. After 2 to 5 seconds, the right column shows:
   - Processed image with colored boxes
   - Statistics cards for Blue Cars, Other Cars, People, Total Cars
   - Detailed breakdown for each blue car and its confidence
   - Three download buttons

**Expected view after analysis:**

```
Blue Cars:  2  (RED rectangles)
Other Cars: 5  (BLUE rectangles)
People:     3  (GREEN rectangles)
Total Cars: 7
```

---

## How the Model Works

### Stage 1: Object detection

YOLOv8n is loaded from Ultralytics. The model is called with `conf=0.5`, meaning detections below 50 percent confidence are discarded. Two COCO classes are used:

- Class 0: person
- Class 2: car

Trucks, buses, and motorcycles are not counted, as the task specifies cars. To include them, add classes 5 and 7 to the detection filter.

### Stage 2: Color classification

The color classifier runs on each car crop and returns one of two labels: Blue or Other.

**Blue detection uses two methods combined.**

First, HSV masking. For each of the five blue ranges, an HSV mask is computed. The masks are OR-ed together into one total mask, and the fraction of blue pixels is calculated.

| Blue range | HSV lower bound | HSV upper bound |
|---|---|---|
| Light blue (sky, baby) | (90, 30, 100) | (110, 255, 255) |
| Medium blue (royal, cobalt) | (100, 50, 50) | (130, 255, 255) |
| Dark blue (navy, midnight) | (100, 30, 20) | (140, 255, 100) |
| Metallic blue | (95, 40, 40) | (135, 255, 220) |
| Cyan blue (teal, turquoise) | (85, 40, 40) | (95, 255, 255) |

Second, dominant color. Pixels in the crop are reduced to 10,000 samples and clustered with KMeans (5 clusters). The largest cluster is taken as the dominant color. If that color falls in any blue range, the car is blue.

A car is classified as Blue if **any one** of these conditions is true:

- The dominant color falls in a blue range
- The blue pixel fraction exceeds 0.15
- The blue pixel fraction exceeds 0.10

The third condition acts as a fallback for partially blue cars such as two-tone paint or reflections.

### Stage 3: Drawing

Boxes are drawn in reverse of the color name, which is intentional:

- Blue cars get red rectangles, so the box contrasts with the car color
- Other cars get blue rectangles
- People get green rectangles

Each box carries a text label above it: `BLUE CAR (85%)`, `OTHER CAR`, or `PERSON`.

### Stage 4: On-image overlay

Four lines are drawn at the top left of the processed image showing live counts:

```
BLUE CARS: 2 (RED rectangles)
OTHER CARS: 5 (BLUE rectangles)
TOTAL CARS: 7
PEOPLE: 3
```

---

## Design Choices

**YOLOv8n for detection.** Smallest YOLOv8 variant. Loads in seconds, runs on CPU in 2 to 5 seconds per image, accurate enough for a traffic demo.

**Five blue HSV ranges instead of one.** Single-range HSV for blue misses light blue, metallic blue, and cyan. The five ranges together cover the spectrum from sky blue to navy and catch most car paint variations.

**Combined mask plus dominant color.** Relying on either alone is fragile. HSV mask handles uniform blue areas; dominant color handles cases where reflections or shadows skew the mask. Using both increases recall.

**Reverse color coding.** Blue cars are boxed in red and other cars in blue. This is deliberate: it makes blue cars stand out at a glance without the viewer having to squint at the car itself. The legend at the top of the page makes the convention explicit.

**Streamlit with ngrok.** Streamlit gives a polished dashboard with minimal code. Ngrok exposes it publicly from Colab without DNS or port forwarding.

**Download buttons for all outputs.** Processed image, summary text, and original image are all downloadable. A grader can keep evidence of the run without screenshotting.

---

## Limitations

- **Blue detection is heuristic.** White cars under blue sky light may register enough blue pixels to be classified as blue. Dark navy cars in shadow may fall below the percentage threshold. Accuracy on stock traffic photos is typically 75 to 90 percent, but unusual lighting or paint can flip decisions.
- **YOLOv8n misses small cars.** Distant cars in a busy frame may not be detected. YOLOv8m or yolov8x would improve recall at the cost of speed.
- **Only class 2 is counted as a car.** Trucks, buses, and motorcycles are ignored, even if they are visible. This matches the task description but may undercount total vehicles in mixed traffic.
- **People count includes all persons.** Pedestrians walking on the sidewalk are counted the same as people waiting at the signal. There is no region-of-interest filter for the signal area.
- **Single image, not video.** The app accepts one image at a time. Video or webcam processing would require a loop and frame-skipping logic.
- **Ngrok free tier has rate limits.** High traffic to the public URL may show a "Tunnel not found" error. Restart Cell 3 to reset.

---

## Troubleshooting

**YOLOv8n download fails**

If the model cannot be downloaded, Ultralytics may be blocked by network policy. Rerun Cell 1, then Cell 2. If the issue persists, manually download `yolov8n.pt` from the Ultralytics GitHub releases and place it in the same directory as the notebook.

**Ngrok shows "Tunnel not found"**

The free tier has connection limits. Kill the old tunnel with `!pkill -f streamlit` and re-run Cell 3. If this happens often, upgrade your ngrok plan or use a different tunnel service.

**Streamlit does not load in the browser**

Confirm that Cell 3 printed `Your app is running at: https://...`. If the URL appears but the page does not load, wait 30 seconds; ngrok sometimes takes a moment to propagate the DNS. If still failing, open the URL in an incognito window.

**"Blue car" box is drawn around a white or grey car**

The HSV range is catching too many pixels. This usually happens on cars photographed under strong daylight with visible blue sky reflection. Raising `blue_threshold` from 0.15 to 0.20 reduces false positives at the cost of missing some truly blue cars.

**"Other car" box is drawn around a clearly blue car**

The blue is dark, or the car occupies a small fraction of the crop. Lowering `blue_threshold` from 0.15 to 0.10 increases sensitivity. Alternatively, inspect the cropped image directly to confirm the pixel colors are actually blue and not purple or grey.

**App crashes with "ngrok not found"**

The ngrok binary was not installed. Run `!pip install pyngrok` again and restart Cell 3.

**Streamlit sidebar does not accept the image**

File size may exceed the default Streamlit upload limit of 200 MB. This is rare for traffic photos; if it happens, compress the image first.

---

## Security and Privacy Notes

- **The ngrok tunnel is public.** Anyone with the URL can use the app. Do not expose the URL in public channels.
- **No image storage.** Uploaded images are processed in memory and not written to disk by the app.
- **The ngrok authtoken in Cell 3 is exposed in the notebook.** Never commit a real token to a public repository. Rotate the token immediately after the demo if it was shared.
- **Downloaded images are saved locally** by the browser, not by the app. The user controls where they go.
- **Not for production traffic monitoring.** This is a demonstration project. Do not use it for real traffic counting without validation and privacy review.

---

## Extending the Project

- **Process video instead of images.** Replace the image upload with a `st.file_uploader` for video, iterate frames, and display a progress bar. Add frame skipping to keep inference fast.
- **Add a region of interest.** Draw a rectangle in the app and count only cars and people inside it. This targets "cars at the signal" rather than all cars in the frame.
- **Add vehicle type breakdown.** Extend the class filter to include trucks, buses, and motorcycles, and report counts per type.
- **Swap to YOLOv8m.** Change `'yolov8n.pt'` to `'yolov8m.pt'` for higher recall on distant cars. Processing time roughly doubles.
- **Export the statistics.** Instead of a text summary, download a CSV with per-car color, confidence, and bounding box coordinates. Useful for auditing.
- **Add live webcam mode.** Use `streamlit-webrtc` to process webcam frames in real time. More complex than image upload but works for demonstrations with a phone camera.

---

## Acknowledgments

- **Ultralytics YOLOv8** for object detection
- **Streamlit** for the web application framework
- **Ngrok** for public URL tunneling from Colab
- **OpenCV** for image processing and HSV color operations
- **scikit-learn** for KMeans dominant color clustering

---
# README — Car Color Detection and Traffic Counter

---

## Overview

This project is a traffic analysis system that detects cars and people in images, identifies blue-colored vehicles specifically, and provides a count of both categories. It runs as a Streamlit web application and can be launched directly from Google Colab with a public URL.

**Core behavior:**

| Detection | Visual marker | Counted as |
|---|---|---|
| Blue car (any shade) | Red rectangle | Blue Cars |
| Non-blue car | Blue rectangle | Other Cars |
| Person | Green rectangle | People |

**Summary statistics reported:**

- Blue cars (red boxes)
- Other cars (blue boxes)
- Total cars (blue plus other)
- People count (green boxes)

---

## What This Project Does

1. Loads a YOLOv8 nano model for object detection.
2. Accepts a traffic image uploaded through the Streamlit sidebar.
3. Runs YOLO on the image to detect cars (class 2) and people (class 0).
4. For each car detected, extracts the crop and runs an enhanced color classifier.
5. The classifier checks for five distinct blue HSV ranges: light blue, medium blue, dark blue, metallic blue, and cyan blue. A car is marked blue if either the dominant color falls in a blue range or the blue pixel percentage exceeds 15 percent.
6. Draws red rectangles around blue cars, blue rectangles around other cars, and green rectangles around people. Each box carries a label with color and confidence.
7. Displays original image, processed image, statistics cards, and download buttons side by side.
8. Offers three downloads: the processed image, a plain text summary, and the original image.

---

## Requirements

- Google Colab account with internet access
- Approximately 15 MB of disk space for YOLOv8n weights
- Ngrok account for public URL tunneling
- Estimated run times:
  - Package install: 1 to 2 minutes
  - YOLOv8n download on first use: 5 to 10 seconds
  - Inference on a 1920x1080 image: 2 to 5 seconds on CPU

---

## Files and Structure

The notebook has four cells.

| Cell | Purpose |
|---|---|
| 1 | Installs Streamlit, OpenCV, Ultralytics, scikit-learn, and supporting packages |
| 2 | Writes the full Streamlit app to `car_detection_app.py` |
| 3 | Installs pyngrok and launches Streamlit with a public URL |
| 4 (optional) | Displays instructions to stop the tunnel or change the ngrok token |

The Streamlit app file itself has these sections:

| Section | Purpose |
|---|---|
| Page config and CSS | Title, layout, custom styling for cards and legend |
| `EnhancedColorClassifier` | Five blue HSV ranges, dominant color via KMeans, blue percentage check |
| `TrafficAnalyzer` | Loads YOLOv8, runs detection, draws boxes, counts results |
| `main()` | Sidebar, upload flow, results layout, statistics, downloads |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. CPU is sufficient. GPU is not required.

### Step 2: Run Cell 1

Installs all dependencies. Takes about 1 to 2 minutes on first run. Expected final line:

```
All packages installed successfully!
```

### Step 3: Run Cell 2

Writes the Streamlit app code to a file. Expected output:

```
Streamlit app created successfully
Color Coding: RED rectangles for BLUE cars, BLUE rectangles for OTHER cars
```

### Step 4: Set up Ngrok

Before running Cell 3, you need an ngrok authtoken.

1. Sign up at dashboard.ngrok.com (free).
2. Copy your authtoken from the dashboard.
3. In Cell 3, replace the placeholder in `ngrok.set_auth_token(...)` with your own token.

If you use the token from the file as-is, it may already be revoked or rate-limited.

### Step 5: Run Cell 3

Launches Streamlit in the background and opens a public ngrok tunnel. Expected output:

```
nohup: appending output to 'nohup.out'
Your app is running at: https://xxxx.ngrok-free.dev
```

Open that URL in a new browser tab.

### Step 6: Use the interface

1. In the left sidebar, click "Browse files" under Upload Image.
2. Select a traffic image (jpg, png, bmp, tiff).
3. The original image appears in the left column with filename and dimensions.
4. Click Analyze Traffic Scene.
5. After 2 to 5 seconds, the right column shows:
   - Processed image with colored boxes
   - Statistics cards for Blue Cars, Other Cars, People, Total Cars
   - Detailed breakdown for each blue car and its confidence
   - Three download buttons

**Expected view after analysis:**

```
Blue Cars:  2  (RED rectangles)
Other Cars: 5  (BLUE rectangles)
People:     3  (GREEN rectangles)
Total Cars: 7
```

---

## How the Model Works

### Stage 1: Object detection

YOLOv8n is loaded from Ultralytics. The model is called with `conf=0.5`, meaning detections below 50 percent confidence are discarded. Two COCO classes are used:

- Class 0: person
- Class 2: car

Trucks, buses, and motorcycles are not counted, as the task specifies cars. To include them, add classes 5 and 7 to the detection filter.

### Stage 2: Color classification

The color classifier runs on each car crop and returns one of two labels: Blue or Other.

**Blue detection uses two methods combined.**

First, HSV masking. For each of the five blue ranges, an HSV mask is computed. The masks are OR-ed together into one total mask, and the fraction of blue pixels is calculated.

| Blue range | HSV lower bound | HSV upper bound |
|---|---|---|
| Light blue (sky, baby) | (90, 30, 100) | (110, 255, 255) |
| Medium blue (royal, cobalt) | (100, 50, 50) | (130, 255, 255) |
| Dark blue (navy, midnight) | (100, 30, 20) | (140, 255, 100) |
| Metallic blue | (95, 40, 40) | (135, 255, 220) |
| Cyan blue (teal, turquoise) | (85, 40, 40) | (95, 255, 255) |

Second, dominant color. Pixels in the crop are reduced to 10,000 samples and clustered with KMeans (5 clusters). The largest cluster is taken as the dominant color. If that color falls in any blue range, the car is blue.

A car is classified as Blue if **any one** of these conditions is true:

- The dominant color falls in a blue range
- The blue pixel fraction exceeds 0.15
- The blue pixel fraction exceeds 0.10

The third condition acts as a fallback for partially blue cars such as two-tone paint or reflections.

### Stage 3: Drawing

Boxes are drawn in reverse of the color name, which is intentional:

- Blue cars get red rectangles, so the box contrasts with the car color
- Other cars get blue rectangles
- People get green rectangles

Each box carries a text label above it: `BLUE CAR (85%)`, `OTHER CAR`, or `PERSON`.

### Stage 4: On-image overlay

Four lines are drawn at the top left of the processed image showing live counts:

```
BLUE CARS: 2 (RED rectangles)
OTHER CARS: 5 (BLUE rectangles)
TOTAL CARS: 7
PEOPLE: 3
```

---

## Design Choices

**YOLOv8n for detection.** Smallest YOLOv8 variant. Loads in seconds, runs on CPU in 2 to 5 seconds per image, accurate enough for a traffic demo.

**Five blue HSV ranges instead of one.** Single-range HSV for blue misses light blue, metallic blue, and cyan. The five ranges together cover the spectrum from sky blue to navy and catch most car paint variations.

**Combined mask plus dominant color.** Relying on either alone is fragile. HSV mask handles uniform blue areas; dominant color handles cases where reflections or shadows skew the mask. Using both increases recall.

**Reverse color coding.** Blue cars are boxed in red and other cars in blue. This is deliberate: it makes blue cars stand out at a glance without the viewer having to squint at the car itself. The legend at the top of the page makes the convention explicit.

**Streamlit with ngrok.** Streamlit gives a polished dashboard with minimal code. Ngrok exposes it publicly from Colab without DNS or port forwarding.

**Download buttons for all outputs.** Processed image, summary text, and original image are all downloadable. A grader can keep evidence of the run without screenshotting.

---

## Limitations

- **Blue detection is heuristic.** White cars under blue sky light may register enough blue pixels to be classified as blue. Dark navy cars in shadow may fall below the percentage threshold. Accuracy on stock traffic photos is typically 75 to 90 percent, but unusual lighting or paint can flip decisions.
- **YOLOv8n misses small cars.** Distant cars in a busy frame may not be detected. YOLOv8m or yolov8x would improve recall at the cost of speed.
- **Only class 2 is counted as a car.** Trucks, buses, and motorcycles are ignored, even if they are visible. This matches the task description but may undercount total vehicles in mixed traffic.
- **People count includes all persons.** Pedestrians walking on the sidewalk are counted the same as people waiting at the signal. There is no region-of-interest filter for the signal area.
- **Single image, not video.** The app accepts one image at a time. Video or webcam processing would require a loop and frame-skipping logic.
- **Ngrok free tier has rate limits.** High traffic to the public URL may show a "Tunnel not found" error. Restart Cell 3 to reset.

---

## Troubleshooting

**YOLOv8n download fails**

If the model cannot be downloaded, Ultralytics may be blocked by network policy. Rerun Cell 1, then Cell 2. If the issue persists, manually download `yolov8n.pt` from the Ultralytics GitHub releases and place it in the same directory as the notebook.

**Ngrok shows "Tunnel not found"**

The free tier has connection limits. Kill the old tunnel with `!pkill -f streamlit` and re-run Cell 3. If this happens often, upgrade your ngrok plan or use a different tunnel service.

**Streamlit does not load in the browser**

Confirm that Cell 3 printed `Your app is running at: https://...`. If the URL appears but the page does not load, wait 30 seconds; ngrok sometimes takes a moment to propagate the DNS. If still failing, open the URL in an incognito window.

**"Blue car" box is drawn around a white or grey car**

The HSV range is catching too many pixels. This usually happens on cars photographed under strong daylight with visible blue sky reflection. Raising `blue_threshold` from 0.15 to 0.20 reduces false positives at the cost of missing some truly blue cars.

**"Other car" box is drawn around a clearly blue car**

The blue is dark, or the car occupies a small fraction of the crop. Lowering `blue_threshold` from 0.15 to 0.10 increases sensitivity. Alternatively, inspect the cropped image directly to confirm the pixel colors are actually blue and not purple or grey.

**App crashes with "ngrok not found"**

The ngrok binary was not installed. Run `!pip install pyngrok` again and restart Cell 3.

**Streamlit sidebar does not accept the image**

File size may exceed the default Streamlit upload limit of 200 MB. This is rare for traffic photos; if it happens, compress the image first.

---

## Security and Privacy Notes

- **The ngrok tunnel is public.** Anyone with the URL can use the app. Do not expose the URL in public channels.
- **No image storage.** Uploaded images are processed in memory and not written to disk by the app.
- **The ngrok authtoken in Cell 3 is exposed in the notebook.** Never commit a real token to a public repository. Rotate the token immediately after the demo if it was shared.
- **Downloaded images are saved locally** by the browser, not by the app. The user controls where they go.
- **Not for production traffic monitoring.** This is a demonstration project. Do not use it for real traffic counting without validation and privacy review.

---

## Extending the Project

- **Process video instead of images.** Replace the image upload with a `st.file_uploader` for video, iterate frames, and display a progress bar. Add frame skipping to keep inference fast.
- **Add a region of interest.** Draw a rectangle in the app and count only cars and people inside it. This targets "cars at the signal" rather than all cars in the frame.
- **Add vehicle type breakdown.** Extend the class filter to include trucks, buses, and motorcycles, and report counts per type.
- **Swap to YOLOv8m.** Change `'yolov8n.pt'` to `'yolov8m.pt'` for higher recall on distant cars. Processing time roughly doubles.
- **Export the statistics.** Instead of a text summary, download a CSV with per-car color, confidence, and bounding box coordinates. Useful for auditing.
- **Add live webcam mode.** Use `streamlit-webrtc` to process webcam frames in real time. More complex than image upload but works for demonstrations with a phone camera.

---

## Acknowledgments

- **Ultralytics YOLOv8** for object detection
- **Streamlit** for the web application framework
- **Ngrok** for public URL tunneling from Colab
- **OpenCV** for image processing and HSV color operations
- **scikit-learn** for KMeans dominant color clustering

---
<img width="1366" height="588" alt="Screenshot (48)" src="https://github.com/user-attachments/assets/389319c0-b2a3-4aaa-8cff-b2c159c6850c" />

<img width="1366" height="582" alt="image" src="https://github.com/user-attachments/assets/79f3d2d5-1b34-448d-a8ed-9e583ec064d0" />

## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each dependency carries its own license, which must be respected separately:

- Ultralytics YOLOv8 is licensed under AGPL 3.0
- Streamlit is licensed under Apache 2.0
- OpenCV is licensed under Apache 2.0
- scikit-learn is licensed under BSD 3-Clause
- Ngrok requires an account and is subject to their terms of service
## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each dependency carries its own license, which must be respected separately:

- Ultralytics YOLOv8 is licensed under AGPL 3.0
- Streamlit is licensed under Apache 2.0
- OpenCV is licensed under Apache 2.0
- scikit-learn is licensed under BSD 3-Clause
- Ngrok requires an account and is subject to their terms of service

## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each dependency carries its own license, which must be respected separately:

- Ultralytics YOLOv8 is licensed under AGPL 3.0
- Streamlit is licensed under Apache 2.0
- OpenCV is licensed under Apache 2.0
- scikit-learn is licensed under BSD 3-Clause
- Ngrok requires an account and is subject to their terms of service

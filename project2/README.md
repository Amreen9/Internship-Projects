# README — Sign Language Detection System

---

## Overview

This project is a Streamlit web application that recognizes American Sign Language (ASL) gestures from images or a live camera. It classifies hand signs into 29 categories: the 26 letters A–Z and three words, Hello, Thank You, and Please, plus Yes and No.

Access to the app is restricted to a specific time window, 6 PM to 10 PM daily. Outside that window, the app displays a denial message and the remaining time until the next access period. This is a demonstration of time-gated access control layered on top of the detection system.

**Core behavior:**

| Condition | Action |
|---|---|
| Current time between 6 PM and 10 PM | App runs normally |
| Current time outside the window | App shows denial message and stops |
| Image uploaded or captured | Hand region detected, gesture classified |
| Prediction confidence | Shown as a percentage |

---

## What This Project Does

1. Trains a convolutional neural network on the ASL Alphabet dataset from Kaggle (about 87,000 images across 29 classes).
2. Saves the trained model to `sign_language_model.h5`.
3. Loads the model in a Streamlit app on launch.
4. Checks the current time against the 6 PM to 10 PM access window.
5. If access is granted, the app accepts an image upload or a camera capture.
6. Detects probable hand regions using skin-color masking in YCrCb color space.
7. Crops each hand region, resizes it to 64x64, and predicts the gesture.
8. Displays the original image, an annotated version with green boxes around detected regions, and the top prediction with confidence.

The notebook runs entirely in Google Colab.

---

## Requirements

- Google Colab account with internet access
- Kaggle account for the ASL Alphabet dataset (kagglehub handles authentication via cache or environment)
- Ngrok account for public URL tunneling
- Estimated run times:
  - Package install: 1 to 2 minutes
  - Dataset download: 2 to 5 minutes
  - Model training (5 epochs): 45 to 50 minutes on CPU or GPU
  - App startup after training: 15 to 20 seconds

Training can be skipped if `sign_language_model.h5` already exists in the working directory. The app will fall back to an untrained model if the file is missing, producing random predictions.

---

## Files and Structure

The notebook has four cells.

| Cell | Purpose |
|---|---|
| 1 | Installs Streamlit, pyngrok, OpenCV, TensorFlow, mediapipe, and supporting packages |
| 2 | Downloads the ASL Alphabet dataset and trains the CNN for 5 epochs. Saves `sign_language_model.h5` |
| 3 | Writes the full Streamlit app to `sign_language_app.py` |
| 4 | Starts Streamlit in a background thread, verifies it responds on port 8501, and opens an ngrok tunnel |

The Streamlit app file has these sections:

| Section | Purpose |
|---|---|
| Time access control | `get_time_status()` checks the 6 PM to 10 PM window |
| `SignClassifier` | Loads or creates the CNN, provides `predict()` |
| `find_hand_region()` | Skin-color detection in YCrCb space, contour extraction, cropping |
| Session state | Loads the classifier once per session |
| UI | Header, access status banner, sidebar controls |
| Upload mode | File upload, detect button, annotated output |
| Live camera mode | `st.camera_input` for frame capture, same detection flow |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. GPU is strongly recommended for training. Switch to T4 GPU via Runtime, then Change runtime type, then T4 GPU. If T4 does not connect, training on CPU works but takes 10 to 15 times longer.

### Step 2: Run Cell 1

Installs all dependencies. Expected final line:

```
Packages installed
```

### Step 3: Run Cell 2 (training, optional but recommended)

Downloads the ASL Alphabet dataset and trains the CNN. Expected output across 5 epochs:

```
Epoch 1/5 - accuracy: 0.7359 - val_accuracy: 0.8238
Epoch 2/5 - accuracy: 0.9524 - val_accuracy: 0.8516
Epoch 3/5 - accuracy: 0.9725 - val_accuracy: 0.8929
Epoch 4/5 - accuracy: 0.9800 - val_accuracy: 0.8886
Epoch 5/5 - accuracy: 0.9842 - val_accuracy: 0.8859
Model trained and saved
```

Training takes about 45 to 50 minutes on CPU. If you want to skip training, the app will use an untrained model and predictions will be random. That is still useful for testing the UI flow, but not for real gesture recognition.

If you have trained before and `sign_language_model.h5` is still present, this cell detects it and skips retraining.

### Step 4: Run Cell 3

Writes the Streamlit app to disk. Expected output:

```
App file created: 9230 bytes
```

### Step 5: Set up Ngrok

Before running Cell 4, replace the ngrok token in Cell 4 with your own.

1. Sign up at dashboard.ngrok.com (free).
2. Copy your authtoken.
3. In Cell 4, find the line `NGROK_TOKEN = "..."` and replace the value with your token.

The token shown in the source is likely revoked or rate-limited. Do not reuse it.

### Step 6: Run Cell 4

Starts Streamlit in the background and opens an ngrok tunnel. Expected output:

```
ngrok authenticated
Streamlit starting...
Streamlit responds: HTTP 200
============================================================
APP IS LIVE
============================================================
URL: NgrokTunnel: "https://xxxx.ngrok-free.dev" -> "http://localhost:8501"
============================================================
```

Open the URL in a new browser tab. On the first visit, ngrok shows a warning page; click "Visit Site" to continue.

### Step 7: Use the interface

**Access gate**

The app checks the current time on every page load. If the time is between 6 PM and 10 PM local time, the app proceeds. Otherwise:

```
Access Denied
Access hours: 6 PM - 10 PM. Next access in Xh Ym
Current time: 02:15 PM
```

The rest of the interface does not render until access is granted. If you need to test the app outside the window, adjust the `start` and `end` variables in `get_time_status()` in the app code.

**Upload Image mode**

1. In the sidebar, select Upload Image.
2. Click Browse files and select a photo with a visible hand sign.
3. Click Detect Gesture.
4. The app shows two columns: original image on the left, annotated image on the right with green boxes around detected hand regions.
5. Below, one prediction card per detected region, with the top class and confidence.

**Live Camera mode**

1. In the sidebar, select Live Camera.
2. Click Take Photo to capture a frame from the webcam.
3. The same detection and prediction flow runs.

**Expected view after detection:**

```
Region 1
A
Confidence: 94.32%

Region 2
Hello
Confidence: 87.10%
```

---

## How the Model Works

### Stage 1: Training

The ASL Alphabet dataset from Kaggle contains about 87,000 images, split into 29 classes, each a gesture. Images are resized to 64x64 and normalized to 0 to 1. A small CNN is trained for 5 epochs with Adam optimizer and categorical cross-entropy loss.

| Layer | Configuration |
|---|---|
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Conv2D | 64 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Conv2D | 128 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Flatten | — |
| Dense | 256 units, ReLU |
| Dropout | 0.5 |
| Dense | 29 units, softmax |

Training reaches about 98 percent training accuracy and 88 percent validation accuracy by epoch 5. This is sufficient for a demonstration, though not production-grade.

### Stage 2: Time gate

`get_time_status()` reads the current local time and checks it against a start of 18:00 and end of 22:00. If inside the window, it returns remaining time until 22:00. If outside, it returns the wait time until the next 18:00. The app calls `st.stop()` when access is denied, halting further rendering.

### Stage 3: Hand region detection

Rather than using MediaPipe (which has version-dependent installation problems), the app uses skin-color masking in the YCrCb color space.

| Step | Operation |
|---|---|
| Convert | BGR to YCrCb |
| Mask | Cr in 133 to 173, Cb in 77 to 127, Y unrestricted |
| Clean | Morphological close (7x7, 2 iterations) then open (7x7, 1 iteration) |
| Contours | External contours only |
| Filter | Area at least 1 percent of image |
| Crop | Bounding box padded by 10 pixels on each side |

If no contours pass the filter, the entire image is treated as one region and boxed in green. This ensures the app always produces a prediction, even if skin detection fails.

### Stage 4: Prediction

Each crop is resized to 64x64, normalized to 0 to 1, and passed to the CNN. The output is a 29-element softmax vector. The top class and its confidence are returned and displayed.

---

## Design Choices

**Custom CNN instead of a pretrained backbone.** A small CNN from scratch is enough for 29-class gesture classification at 64x64. It keeps the model file small (about 5 MB) and training fast. A pretrained backbone like MobileNetV2 would improve accuracy but requires more setup.

**YCrCb skin detection instead of MediaPipe.** MediaPipe installation has been fragile across Python and Colab versions. YCrCb skin masking is a standard OpenCV technique that runs anywhere OpenCV runs and adds no dependency. It is less accurate on unusual lighting but more reliable to deploy.

**Whole-image fallback.** If no skin region is found, predicting on the whole image at least gives the model a chance, rather than showing "no hand detected" and confusing the user. The green box around the full image makes it clear that the fallback is in effect.

**Time-gated access.** A deliberate restriction from the task description. Implemented with `datetime.time` comparisons and `st.stop()` to halt rendering when outside the window. This is a demonstration of rule-based access logic, not a security feature.

**Streamlit with ngrok.** Streamlit provides a polished UI with minimal code. Ngrok exposes the Colab-hosted Streamlit server with a public URL. The notebook starts Streamlit in a background thread, checks with `requests` that it responds on port 8501, then opens the tunnel. This avoids the race condition where ngrok connects before Streamlit is ready.

---

## Limitations

- **Model accuracy is 88 percent on validation.** Real gestures from varied lighting, camera angles, or hand orientations will do worse. Misclassifications are common, especially for similar-looking letters like M and N, or U and V.
- **Skin detection fails on non-standard skin tones.** The YCrCb range used here (Cr 133 to 173, Cb 77 to 127) is tuned for mid-tone skin under neutral lighting. Very light or very dark skin, or strong color casts, may cause missed detections.
- **Busy backgrounds generate false regions.** Skin-colored objects (wood, beige walls, cardboard, food) can produce false contours and spurious predictions.
- **No temporal smoothing.** Live camera mode captures a single frame at a time. There is no video stream or frame averaging, so predictions can flicker if you move.
- **Access window is local time.** If the Colab server is in UTC but you are in IST, the window will feel offset. Adjust the `start` and `end` variables in `get_time_status()` to match your timezone, or use `pytz` to convert explicitly.
- **The ngrok token in the notebook is public.** Rotate it immediately after sharing this notebook.
- **Not for real-world use.** This is a demonstration project. Do not deploy it as an accessibility tool without substantial retraining and validation.

---

## Troubleshooting

**Training takes hours**

You are on CPU. Switch to T4 GPU via Runtime, then Change runtime type, then T4 GPU. If T4 does not connect after several tries, reduce epochs from 5 to 3 in Cell 2 to cut training time roughly in half.

**`sign_language_model.h5` not found on app start**

If you skipped Cell 2, the app creates a new untrained model with random weights. Predictions will be meaningless but the UI will work. To train properly, run Cell 2 and then restart the app (re-run Cell 4).

**App shows Access Denied at the wrong time**

The Colab server uses UTC. The access window is 18:00 to 22:00 UTC, which corresponds to 11:30 PM to 3:30 AM IST. Adjust the `start` and `end` variables in `get_time_status()` to match your intended local timezone. For example, to grant access from 6 PM to 10 PM IST, use `start = time(12, 30)` and `end = time(16, 30)` in UTC.

**Ngrok shows "Tunnel not found" or 502 Bad Gateway**

The ngrok tunnel expired or was killed. Re-run Cell 4. If the issue persists, the ngrok free tier connection limit may have been exceeded. Wait a few minutes or upgrade.

**Streamlit does not respond on port 8501**

Check the Cell 4 output for `Streamlit responds: HTTP 200`. If it shows a different status or a connection error, Streamlit crashed on startup. Look above for a Python traceback, fix the error, and re-run Cell 4.

**App shows predictions but they are wrong**

This is expected for an untrained model. Confirm the model file exists and was trained:

```python
import os
print(os.path.exists("sign_language_model.h5"))
```

If False, run Cell 2.

**MediaPipe install fails**

Cell 1 installs MediaPipe but the app does not use it. If install fails, you can drop MediaPipe from the Cell 1 install line; the app works without it.

**Camera input does not work in the browser**

Streamlit's camera input requires HTTPS. Ngrok provides HTTPS, so it should work. If the camera does not appear, click the padlock icon in the browser address bar and allow camera permission.

---

## Security and Privacy Notes

- **The ngrok tunnel is public.** Anyone with the URL can access the app. Do not post the URL publicly.
- **No image or frame is stored on the server.** Captured frames are processed in memory and not written to disk.
- **The access window is trivially bypassable.** A user who edits `get_time_status()` in their own copy of the code grants themselves access. This is a demonstration of access logic, not a security control.
- **The ngrok authtoken in Cell 4 is exposed.** Never commit a real token to a public repository. Rotate it after the demo.
- **Do not use with recordings of real individuals.** This is a demonstration project for an academic task.

---

## Extending the Project

- **Improve accuracy.** Swap the custom CNN for a pretrained MobileNetV2 or EfficientNet backbone via transfer learning. Expect 5 to 10 percent improvement on validation.
- **Add video streaming.** Use `streamlit-webrtc` to process live video and smooth predictions over time. This is closer to real-time sign language recognition than per-frame capture.
- **Replace skin detection with hand landmarks.** Install MediaPipe reliably in a controlled environment, or use a YOLO hand detector, to get proper hand bounding boxes instead of skin-color regions.
- **Expand the vocabulary.** Add more ASL words. The dataset from Kaggle can be extended with recordings of common greetings and phrases.
- **Add sentence composition.** Buffer predictions across frames and let the user build a sentence by holding one sign for a second.
- **Add confidence thresholding.** Reject predictions below a confidence threshold rather than showing a label. Useful in noisy environments.
- **Move access control to server-side.** Store the access window in an environment variable rather than hardcoding it, and check via a server-side rule. This makes the gate harder to bypass for demonstrations where bypassing is a concern.

---

## Acknowledgments

- **grassknoted/asl-alphabet** dataset on Kaggle for the training images
- **TensorFlow and Keras** for the CNN framework
- **Streamlit** for the web application framework
- **OpenCV** for image processing and skin-color detection
- **Ngrok** for public URL tunneling from Colab
- **kagglehub** for dataset download management

---
<img width="1366" height="589" alt="image" src="https://github.com/user-attachments/assets/07bba44a-e18d-416f-86ac-9960d29dcab7" />

## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each dependency carries its own license, which must be respected separately:

- The ASL Alphabet dataset on Kaggle is licensed for academic use. Check the dataset page for current terms.
- TensorFlow and Keras are licensed under Apache 2.0
- Streamlit is licensed under Apache 2.0
- OpenCV is licensed under Apache 2.0
- Ngrok requires an account and is subject to their terms of service

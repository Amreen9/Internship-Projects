# README — Long Hair Gender Detection

---

## Overview

This project predicts gender from a face image using an age-gated rule based on hair length. The rule only applies to people between 20 and 30 years old. Outside that range, raw gender is returned and hair length is ignored.

**Decision rule:**

| Age of person | Decision rule | Hair considered |
|---|---|---|
| Below 20 | Raw gender (DeepFace) | No |
| 20 to 30 | Long hair gives Female, short hair gives Male | Yes |
| Above 30 | Raw gender (DeepFace) | No |

**Example outcomes:**

- 25-year-old woman with short hair, predicted as Man
- 26-year-old man with long hair, predicted as Woman
- 45-year-old woman with short hair, predicted as Woman (age gate applied)
- 15-year-old man with long hair, predicted as Man (age gate applied)

---

## What This Project Does

1. Estimates age and raw gender with DeepFace, a pre-trained model that requires no training.
2. Predicts hair length (long or short) with a custom MobileNetV2 classifier fine-tuned on UTKFace.
3. Applies the age-gated rule to decide the final gender.
4. Shows the result in a Gradio web interface with single-image, batch, and rules tabs.

The notebook runs entirely in Google Colab.

---

## Requirements

- Google Colab account
- Kaggle account and API token for the UTKFace download
- GPU: optional but recommended. CPU works and is slower but complete.
- Runtime estimates on CPU:
  - Setup and data: 2 to 4 minutes
  - Training: 3 to 5 minutes
  - Inference: 2 to 4 seconds per image

If a T4 GPU is available, training drops to 1 to 2 minutes. Inference drops to under 1 second.

---

## Files and Structure

The notebook has three cells.

| Cell | Purpose |
|---|---|
| Cell 1 | Installs packages, imports libraries, downloads and parses UTKFace, loads pixel arrays |
| Cell 2 | Builds and trains the hair classifier, defines the `decide()` function |
| Cell 3 | Launches the Gradio interface |

---

## How to Run

### Step 1: Prepare Colab

1. Open a new Colab notebook.
2. From the Runtime menu, choose Change runtime type.
3. Pick T4 GPU if available, otherwise leave it as CPU.
4. Click Save.

### Step 2: Run the cells in order

Paste each cell from the notebook and run it in order. Do not skip or pause for long periods between cells, because Colab resets the kernel after about 90 minutes of idle time and you would need to re-run from Cell 1.

Expected output per cell:

**Cell 1**
```
Setup done. GPU: [...]
Images on disk: 23708
Parsed samples: 3000
Arrays ready.
Xtr: (2550, 64, 64, 3) Xva: (450, 64, 64, 3)
All variables present: True
```

**Cell 2**
```
Model trained and saved.
Decision function ready.
```

**Cell 3**
```
Running on local URL:  http://127.0.0.1:7860
Running on public URL:  https://xxxx.gradio.live
```

### Step 3: Use the interface

Open the public URL in a new browser tab.

**Single Image tab**
- Upload a face image, paste from clipboard, or capture from webcam.
- Click Analyze.
- The result card shows the predicted gender, hair length, estimated age, confidence, which rule was applied, and a short explanation.

**Batch tab**
- Upload several images at once.
- Click Process Batch.
- A table lists each file with its prediction and metadata.

**Rules tab**
- A reference table for the decision logic.

---

## How the Model Works

### Stage 1: Age and raw gender

DeepFace wraps pre-trained face-analysis models. It returns an estimated age in years and a gender (Man or Woman) with a confidence score. No training is needed.

The first call downloads about 500 MB of model weights. This makes the first inference take 1 to 2 minutes. Subsequent calls are fast.

### Stage 2: Hair-length classifier

A MobileNetV2 base network pretrained on ImageNet is frozen and used as a feature extractor. Two layers are added on top:

- A 64-unit dense layer with ReLU activation
- A single-unit output with sigmoid activation

The output is a probability between 0 and 1. Values above 0.5 are long hair; below are short hair.

Training data comes from UTKFace. Since UTKFace has no hair-length labels, a heuristic generates them:

- Dark pixel ratio in the top 40 percent of the image
- Edge density in the same region

Images with high dark ratio or edge density are labeled long hair; the rest short hair.

At 64x64 resolution, validation accuracy typically lands between 65 and 80 percent. At 224x224, it reaches 75 to 88 percent, at the cost of more memory and slower training.

### Stage 3: Age-gated decision

The final prediction combines both stages:

```
if age < 20 or age > 30:
    final = raw_gender
else:
    final = "Woman" if hair == "long" else "Man"
```

The confidence score reflects whichever signal decided the output.

---

## Design Choices

**DeepFace for age and gender.** Pre-trained, tested, and requires no data of our own. The project focuses on the age-gated logic rather than rebuilding a gender classifier from scratch.

**MobileNetV2 for hair length.** Lightweight (about 2.3 million parameters with a frozen base), fast to train, and accurate enough for a binary long-or-short decision.

**Heuristic hair labels.** Public hair-length datasets are rare, so labels are generated from image statistics. The tradeoff is lower accuracy than manual annotation, which is acceptable for a demonstration.

**Rule as post-processing.** Keeping the age gate outside the model makes the pipeline interpretable and easy to debug.

**64x64 resolution.** Chosen to fit within Colab's free memory limits. It sacrifices some accuracy for reliable execution. The notebook can be switched to 224x224 by changing `IMG_SIZE` in Cell 1 and `input_shape` in Cell 2.

---

## Limitations

- Age estimation is approximate. DeepFace typically lands within 5 to 8 years of true age. Borderline ages (19, 20, 30, 31) may flip the rule.
- Hair labels come from pixel statistics, not human annotation. Certain hairstyles (ponytails, buns, head coverings) can be misclassified.
- Face visibility matters. Both DeepFace and the hair classifier work best on clear, front-facing, well-lit images. Profile views, occlusion, or low light reduce accuracy.
- Not intended for real-world use. The task explicitly designs behavior that contradicts gender identity. This model demonstrates rule-based logic, not a production gender classifier.

---

## Troubleshooting

**Kaggle authentication error in Cell 1**

Download `kaggle.json` from your Kaggle account page (Account, then Create New API Token), upload it to Colab when prompted, and re-run Cell 1.

**Cell 1 stops after "Parsed samples"**

The kernel was killed while loading images into memory. Reduce `MAX_SAMPLES` from 3000 to 1500 and re-run Cell 1.

**`All variables present: False`**

Cell 1 crashed before completing. Read the traceback carefully. The most common causes are a missing dataset or an interrupted download.

**Cell 2 raises `NameError: name 'MobileNetV2' is not defined`**

The kernel was reset. Re-run Cell 1, then Cell 2.

**Training accuracy stays at 0.5**

The heuristic labels are unbalanced. Check with:

```python
print("Long:", sum(ytr), "Short:", len(ytr) - sum(ytr))
```

If one class is below about 10 percent of the total, add `class_weight` to the `fit()` call in Cell 2:

```python
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
```

**First inference takes 1 to 2 minutes**

DeepFace downloads its model weights on first call. This is expected.

**T4 GPU will not connect**

Free-tier GPU access is quota-limited. Either wait 24 hours without starting new GPU sessions, or use CPU for the demo. CPU execution is fully functional, just slower.

---

## Security and Privacy Notes

- Images are processed locally inside the Colab session. They are not stored permanently, and DeepFace does not send data to an external service.
- The public gradio.live link is temporary. It expires when the Colab session ends or after 72 hours.
- The interface has no authentication. Treat the public URL as sensitive.
- Do not use this on images of real individuals for real decisions. It is a demonstration.

---

## Extending the Project

- Improve hair accuracy: replace the heuristic with manual annotations on 1000 to 2000 UTKFace images, then retrain.
- Improve age estimation: train a custom age regressor on UTKFace instead of relying on DeepFace.
- Add face detection: crop the face region first using OpenCV's DNN face detector or MTCNN. Both DeepFace and the hair classifier work better on tight crops.
- Export to mobile: convert the trained model to TFLite.
- Add confidence thresholding: reject predictions below a threshold rather than always returning a label.

---

## Acknowledgments

- UTKFace dataset, for age and gender labels used in training
- DeepFace, for pre-trained age and gender estimation
- TensorFlow and Keras, for the model building blocks
- MobileNetV2, for the lightweight classification backbone
- Gradio, for the web interface framework
<img width="1366" height="575" alt="image" src="https://github.com/user-attachments/assets/cf0939a4-013b-499c-b73f-c1bca1c839ca" />

---

## License

This is a demonstration project created for an academic task. It is not licensed for production use. The UTKFace dataset and DeepFace carry their own licenses, which must be respected separately.

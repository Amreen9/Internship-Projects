# README — Voice Age and Emotion Detection

---

## Overview

This project detects a speaker's age from a voice recording and applies rules based on gender and age. It only accepts male voices. If a female or child voice is detected, the input is rejected with the message "Upload male voice." If the estimated age is above 60, the speaker is marked as a senior citizen and their emotion is also detected. For speakers below 60, only the age is reported.

**Decision rules:**

| Condition | Action | Output |
|---|---|---|
| Gender is female or child | Reject input | "Upload male voice." |
| Gender is male, age ≤ 60 | Accept, report age only | Estimated age |
| Gender is male, age > 60 | Accept, report age and emotion | Estimated age, Senior Citizen, Emotion |

---

## What This Project Does

1. Loads the audio and resamples it to 16 kHz mono.
2. Estimates age and gender using a pre-trained Wav2Vec2 model from audeering.
3. Gates on gender: male passes, female and child are rejected.
4. Gates on age: if 60 or below, returns the age only.
5. If above 60, runs a second model to detect the emotion and returns age, senior status, and emotion.

The notebook runs entirely in Google Colab with a Gradio interface.

---

## Requirements

- Google Colab account with internet access
- Approximately 2 GB of free disk space for model weights
- CPU works; GPU speeds up inference but is not required
- Approximate first-run time:
  - Model download: 1 to 2 minutes
  - Inference per audio clip: 1 to 3 seconds on CPU

---

## Files and Structure

The notebook has two cells.

| Cell | Purpose |
|---|---|
| Cell 1 | Installs dependencies |
| Cell 2 | Loads models, defines inference logic, launches the Gradio interface |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. GPU is optional. If you have access to a T4, switch to it via Runtime, then Change runtime type, then T4 GPU. If T4 will not connect, continue on CPU; everything works, just slower.

### Step 2: Run Cell 1

```python
!pip install -q gradio transformers torch torchaudio librosa soundfile accelerate
```

This takes about one minute. Warnings about pip dependency conflicts are usually harmless.

### Step 3: Run Cell 2

Paste the full Cell 2 code. It downloads two pre-trained models on first run:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` (about 1.2 GB)
- `prithivMLmods/Speech-Emotion-Classification` (about 300 MB)

Wait for the line `Running on public URL: https://xxxx.gradio.live`. Open that URL in a new tab.

### Step 4: Use the interface

- Upload a voice file or record directly from the microphone.
- Click Analyze.
- Read the four output boxes: Status, Age, Emotion or Info, Message.

**Expected outputs:**

Male, age 35:
```
Status:      Male voice accepted.
Age:         Estimated age: 35.2 years
Emotion/Info: Below 60. Age-only report (no emotion analysis required).
Message:     (empty)
```

Female voice:
```
Status:      Upload male voice.
Age:         Detected gender: female (confidence 0.91)
Emotion/Info: (empty)
Message:     Please provide a male voice recording.
```

Male, age 67:
```
Status:      Male voice accepted.
Age:         Estimated age: 67.4 years (Senior Citizen)
Emotion/Info: Emotion detected: Happy (confidence 0.78)
Message:     (empty)
```

---

## How the Model Works

### Stage 1: Age and gender estimation

The audeering Wav2Vec2 model is fine-tuned for age regression and gender classification. Its output is:

- A single regression value for age, multiplied by 100 to get years
- A 3-class softmax over `child`, `female`, `male`

The model is loaded through a custom class named `AgeGenderModel` that must call `self.post_init()` at the end of `__init__`. This is required by `transformers` 5.x to set the `all_tied_weights_keys` attribute; without it, `from_pretrained()` raises an `AttributeError`. The class also accepts a manual `forward` that returns the pooled hidden states, the age logit, and the gender probabilities.

### Stage 2: Gender gate

If the top gender class is not `male`, the function returns the rejection message immediately. Female and child voices are both blocked.

### Stage 3: Age gate

If the estimated age is 60 or below, the function returns the age and a note that no emotion analysis is required. This keeps inference fast for most inputs.

### Stage 4: Emotion detection

If the age is above 60, the function runs `prithivMLmods/Speech-Emotion-Classification`, a Wav2Vec2 model fine-tuned on 8 emotion classes: anger, calm, disgust, fear, happy, neutral, sad, surprised. The top class and its confidence are returned alongside the age and senior status.

---

## Design Choices

**Pre-trained models, no fine-tuning.** Both models are ready to use. Fine-tuning was outside scope; audeering's gender and age models are trained on tens of thousands of hours across multiple datasets and perform well out of the box.

**Two-model pipeline.** Age and gender come from one model; emotion from another. Splitting them keeps each stage simple and allows the emotion model to run only when needed, saving compute on inputs below 60.

**Age gate before emotion gate.** Checking age first avoids running the emotion model on every input. This matters on CPU where each model call takes 1 to 2 seconds.

**Rejection message as a first-class output.** The gender rejection is not an error; it is a designed outcome. The interface returns it in the Status box so the user sees exactly what happened.

---

## Limitations

- **Age estimation is approximate.** Expected error is roughly ±5 to 10 years. Near the 60-year threshold, borderline cases may flip between "age only" and "senior citizen."
- **Gender classification can err on atypical voices.** Voices with high pitch, whispering, or heavy background noise may be misclassified as female or child even for male speakers.
- **Audio quality matters.** The model works best on clear, front-facing speech with low background noise. Phone recordings, music in the background, or multiple speakers reduce accuracy.
- **Emotion classes are coarse.** The 8 classes are broad. Mixed or subtle emotions may land in `neutral` or `calm` by default.
- **Not for production use.** This is a demonstration for an academic task. Do not deploy it to make real decisions about people.

---

## Troubleshooting

**`AttributeError: 'AgeGenderModel' object has no attribute 'all_tied_weights_keys'`**

The `transformers` version is 5.x and the custom class is missing `self.post_init()`. The provided Cell 2 already includes this call. If you copied older code, add `self.post_init()` after `self.init_weights()` in `AgeGenderModel.__init__`.

**`ImportError: cannot import name 'Wav2Vec2FeatureExtractor'`**

Run Cell 1 again. If the error persists, restart the runtime and re-run from Cell 1.

**Model download stalls**

Hugging Face rate-limits unauthenticated downloads. If downloads stall or fail, create a free account, generate a read token at huggingface.co/settings/tokens, then add this before Cell 2:

```python
import os
os.environ["HF_TOKEN"] = "hf_xxxxxxxxxxxxxxxx"
```

**Out of memory on GPU**

Run on CPU instead. From Runtime, Change runtime type, then set accelerator to None. Inference slows to 2 to 4 seconds per clip but works without error.

**Gradio public URL does not appear**

Check that `demo.launch(share=True)` ran without error. If your network blocks outbound connections, switch to a personal hotspot or disable any VPN or proxy.

---

## Security and Privacy Notes

- Audio is processed inside the Colab session only. It is not uploaded to any external server beyond the initial model download from Hugging Face.
- The public Gradio link is temporary. It expires when the Colab session ends or after 72 hours, whichever is sooner.
- The interface has no authentication. Treat the public URL as sensitive; anyone with it can upload audio.
- Do not upload recordings of real individuals for real decisions. This is a demonstration project.

---

## Extending the Project

- **Improve age accuracy near 60.** Collect 20 to 30 labeled recordings per age decade and fine-tune the age head on top of the frozen Wav2Vec2 encoder. This can narrow the ±10-year error to ±5.
- **Add noise robustness.** Apply light noise reduction (for example, `noisereduce` or `demucs` speech enhancement) before feature extraction.
- **Extend emotion classes.** Swap `prithivMLmods/Speech-Emotion-Classification` for a model trained on a larger emotion corpus, such as `superb/wav2vec2-base-superb-er`, to add classes like `boredom` or `frustration`.
- **Export to mobile.** Convert the age and gender model to ONNX or TFLite for on-device inference.
- **Batch mode.** Add a tab that accepts a folder of clips and returns a table of results.

---

## Acknowledgments

- **audeering** for `wav2vec2-large-robust-24-ft-age-gender`, trained on aGender, CommonVoice, TIMIT, and VoxCeleb2
- **prithivMLmods** for `Speech-Emotion-Classification`
- **Hugging Face** for the Wav2Vec2 implementation and model hub
- **Gradio** for the interface framework

---
# README — Voice Age and Emotion Detection

---

## Overview

This project detects a speaker's age from a voice recording and applies rules based on gender and age. It only accepts male voices. If a female or child voice is detected, the input is rejected with the message "Upload male voice." If the estimated age is above 60, the speaker is marked as a senior citizen and their emotion is also detected. For speakers below 60, only the age is reported.

**Decision rules:**

| Condition | Action | Output |
|---|---|---|
| Gender is female or child | Reject input | "Upload male voice." |
| Gender is male, age ≤ 60 | Accept, report age only | Estimated age |
| Gender is male, age > 60 | Accept, report age and emotion | Estimated age, Senior Citizen, Emotion |

---

## What This Project Does

1. Loads the audio and resamples it to 16 kHz mono.
2. Estimates age and gender using a pre-trained Wav2Vec2 model from audeering.
3. Gates on gender: male passes, female and child are rejected.
4. Gates on age: if 60 or below, returns the age only.
5. If above 60, runs a second model to detect the emotion and returns age, senior status, and emotion.

The notebook runs entirely in Google Colab with a Gradio interface.

---

## Requirements

- Google Colab account with internet access
- Approximately 2 GB of free disk space for model weights
- CPU works; GPU speeds up inference but is not required
- Approximate first-run time:
  - Model download: 1 to 2 minutes
  - Inference per audio clip: 1 to 3 seconds on CPU

---

## Files and Structure

The notebook has two cells.

| Cell | Purpose |
|---|---|
| Cell 1 | Installs dependencies |
| Cell 2 | Loads models, defines inference logic, launches the Gradio interface |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. GPU is optional. If you have access to a T4, switch to it via Runtime, then Change runtime type, then T4 GPU. If T4 will not connect, continue on CPU; everything works, just slower.

### Step 2: Run Cell 1

```python
!pip install -q gradio transformers torch torchaudio librosa soundfile accelerate
```

This takes about one minute. Warnings about pip dependency conflicts are usually harmless.

### Step 3: Run Cell 2

Paste the full Cell 2 code. It downloads two pre-trained models on first run:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` (about 1.2 GB)
- `prithivMLmods/Speech-Emotion-Classification` (about 300 MB)

Wait for the line `Running on public URL: https://xxxx.gradio.live`. Open that URL in a new tab.

### Step 4: Use the interface

- Upload a voice file or record directly from the microphone.
- Click Analyze.
- Read the four output boxes: Status, Age, Emotion or Info, Message.

**Expected outputs:**

Male, age 35:
```
Status:      Male voice accepted.
Age:         Estimated age: 35.2 years
Emotion/Info: Below 60. Age-only report (no emotion analysis required).
Message:     (empty)
```

Female voice:
```
Status:      Upload male voice.
Age:         Detected gender: female (confidence 0.91)
Emotion/Info: (empty)
Message:     Please provide a male voice recording.
```

Male, age 67:
```
Status:      Male voice accepted.
Age:         Estimated age: 67.4 years (Senior Citizen)
Emotion/Info: Emotion detected: Happy (confidence 0.78)
Message:     (empty)
```

---

## How the Model Works

### Stage 1: Age and gender estimation

The audeering Wav2Vec2 model is fine-tuned for age regression and gender classification. Its output is:

- A single regression value for age, multiplied by 100 to get years
- A 3-class softmax over `child`, `female`, `male`

The model is loaded through a custom class named `AgeGenderModel` that must call `self.post_init()` at the end of `__init__`. This is required by `transformers` 5.x to set the `all_tied_weights_keys` attribute; without it, `from_pretrained()` raises an `AttributeError`. The class also accepts a manual `forward` that returns the pooled hidden states, the age logit, and the gender probabilities.

### Stage 2: Gender gate

If the top gender class is not `male`, the function returns the rejection message immediately. Female and child voices are both blocked.

### Stage 3: Age gate

If the estimated age is 60 or below, the function returns the age and a note that no emotion analysis is required. This keeps inference fast for most inputs.

### Stage 4: Emotion detection

If the age is above 60, the function runs `prithivMLmods/Speech-Emotion-Classification`, a Wav2Vec2 model fine-tuned on 8 emotion classes: anger, calm, disgust, fear, happy, neutral, sad, surprised. The top class and its confidence are returned alongside the age and senior status.

---

## Design Choices

**Pre-trained models, no fine-tuning.** Both models are ready to use. Fine-tuning was outside scope; audeering's gender and age models are trained on tens of thousands of hours across multiple datasets and perform well out of the box.

**Two-model pipeline.** Age and gender come from one model; emotion from another. Splitting them keeps each stage simple and allows the emotion model to run only when needed, saving compute on inputs below 60.

**Age gate before emotion gate.** Checking age first avoids running the emotion model on every input. This matters on CPU where each model call takes 1 to 2 seconds.

**Rejection message as a first-class output.** The gender rejection is not an error; it is a designed outcome. The interface returns it in the Status box so the user sees exactly what happened.

---

## Limitations

- **Age estimation is approximate.** Expected error is roughly ±5 to 10 years. Near the 60-year threshold, borderline cases may flip between "age only" and "senior citizen."
- **Gender classification can err on atypical voices.** Voices with high pitch, whispering, or heavy background noise may be misclassified as female or child even for male speakers.
- **Audio quality matters.** The model works best on clear, front-facing speech with low background noise. Phone recordings, music in the background, or multiple speakers reduce accuracy.
- **Emotion classes are coarse.** The 8 classes are broad. Mixed or subtle emotions may land in `neutral` or `calm` by default.
- **Not for production use.** This is a demonstration for an academic task. Do not deploy it to make real decisions about people.

---

## Troubleshooting

**`AttributeError: 'AgeGenderModel' object has no attribute 'all_tied_weights_keys'`**

The `transformers` version is 5.x and the custom class is missing `self.post_init()`. The provided Cell 2 already includes this call. If you copied older code, add `self.post_init()` after `self.init_weights()` in `AgeGenderModel.__init__`.

**`ImportError: cannot import name 'Wav2Vec2FeatureExtractor'`**

Run Cell 1 again. If the error persists, restart the runtime and re-run from Cell 1.

**Model download stalls**

Hugging Face rate-limits unauthenticated downloads. If downloads stall or fail, create a free account, generate a read token at huggingface.co/settings/tokens, then add this before Cell 2:

```python
import os
os.environ["HF_TOKEN"] = "hf_xxxxxxxxxxxxxxxx"
```

**Out of memory on GPU**

Run on CPU instead. From Runtime, Change runtime type, then set accelerator to None. Inference slows to 2 to 4 seconds per clip but works without error.

**Gradio public URL does not appear**

Check that `demo.launch(share=True)` ran without error. If your network blocks outbound connections, switch to a personal hotspot or disable any VPN or proxy.

---

## Security and Privacy Notes

- Audio is processed inside the Colab session only. It is not uploaded to any external server beyond the initial model download from Hugging Face.
- The public Gradio link is temporary. It expires when the Colab session ends or after 72 hours, whichever is sooner.
- The interface has no authentication. Treat the public URL as sensitive; anyone with it can upload audio.
- Do not upload recordings of real individuals for real decisions. This is a demonstration project.

---

## Extending the Project

- **Improve age accuracy near 60.** Collect 20 to 30 labeled recordings per age decade and fine-tune the age head on top of the frozen Wav2Vec2 encoder. This can narrow the ±10-year error to ±5.
- **Add noise robustness.** Apply light noise reduction (for example, `noisereduce` or `demucs` speech enhancement) before feature extraction.
- **Extend emotion classes.** Swap `prithivMLmods/Speech-Emotion-Classification` for a model trained on a larger emotion corpus, such as `superb/wav2vec2-base-superb-er`, to add classes like `boredom` or `frustration`.
- **Export to mobile.** Convert the age and gender model to ONNX or TFLite for on-device inference.
- **Batch mode.** Add a tab that accepts a folder of clips and returns a table of results.

---

## Acknowledgments

- **audeering** for `wav2vec2-large-robust-24-ft-age-gender`, trained on aGender, CommonVoice, TIMIT, and VoxCeleb2
- **prithivMLmods** for `Speech-Emotion-Classification`
- **Hugging Face** for the Wav2Vec2 implementation and model hub
- **Gradio** for the interface framework

---
# README — Voice Age and Emotion Detection

---

## Overview

This project detects a speaker's age from a voice recording and applies rules based on gender and age. It only accepts male voices. If a female or child voice is detected, the input is rejected with the message "Upload male voice." If the estimated age is above 60, the speaker is marked as a senior citizen and their emotion is also detected. For speakers below 60, only the age is reported.

**Decision rules:**

| Condition | Action | Output |
|---|---|---|
| Gender is female or child | Reject input | "Upload male voice." |
| Gender is male, age ≤ 60 | Accept, report age only | Estimated age |
| Gender is male, age > 60 | Accept, report age and emotion | Estimated age, Senior Citizen, Emotion |

---

## What This Project Does

1. Loads the audio and resamples it to 16 kHz mono.
2. Estimates age and gender using a pre-trained Wav2Vec2 model from audeering.
3. Gates on gender: male passes, female and child are rejected.
4. Gates on age: if 60 or below, returns the age only.
5. If above 60, runs a second model to detect the emotion and returns age, senior status, and emotion.

The notebook runs entirely in Google Colab with a Gradio interface.

---

## Requirements

- Google Colab account with internet access
- Approximately 2 GB of free disk space for model weights
- CPU works; GPU speeds up inference but is not required
- Approximate first-run time:
  - Model download: 1 to 2 minutes
  - Inference per audio clip: 1 to 3 seconds on CPU

---

## Files and Structure

The notebook has two cells.

| Cell | Purpose |
|---|---|
| Cell 1 | Installs dependencies |
| Cell 2 | Loads models, defines inference logic, launches the Gradio interface |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. GPU is optional. If you have access to a T4, switch to it via Runtime, then Change runtime type, then T4 GPU. If T4 will not connect, continue on CPU; everything works, just slower.

### Step 2: Run Cell 1

```python
!pip install -q gradio transformers torch torchaudio librosa soundfile accelerate
```

This takes about one minute. Warnings about pip dependency conflicts are usually harmless.

### Step 3: Run Cell 2

Paste the full Cell 2 code. It downloads two pre-trained models on first run:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` (about 1.2 GB)
- `prithivMLmods/Speech-Emotion-Classification` (about 300 MB)

Wait for the line `Running on public URL: https://xxxx.gradio.live`. Open that URL in a new tab.

### Step 4: Use the interface

- Upload a voice file or record directly from the microphone.
- Click Analyze.
- Read the four output boxes: Status, Age, Emotion or Info, Message.

**Expected outputs:**

Male, age 35:
```
Status:      Male voice accepted.
Age:         Estimated age: 35.2 years
Emotion/Info: Below 60. Age-only report (no emotion analysis required).
Message:     (empty)
```

Female voice:
```
Status:      Upload male voice.
Age:         Detected gender: female (confidence 0.91)
Emotion/Info: (empty)
Message:     Please provide a male voice recording.
```

Male, age 67:
```
Status:      Male voice accepted.
Age:         Estimated age: 67.4 years (Senior Citizen)
Emotion/Info: Emotion detected: Happy (confidence 0.78)
Message:     (empty)
```

---

## How the Model Works

### Stage 1: Age and gender estimation

The audeering Wav2Vec2 model is fine-tuned for age regression and gender classification. Its output is:

- A single regression value for age, multiplied by 100 to get years
- A 3-class softmax over `child`, `female`, `male`

The model is loaded through a custom class named `AgeGenderModel` that must call `self.post_init()` at the end of `__init__`. This is required by `transformers` 5.x to set the `all_tied_weights_keys` attribute; without it, `from_pretrained()` raises an `AttributeError`. The class also accepts a manual `forward` that returns the pooled hidden states, the age logit, and the gender probabilities.

### Stage 2: Gender gate

If the top gender class is not `male`, the function returns the rejection message immediately. Female and child voices are both blocked.

### Stage 3: Age gate

If the estimated age is 60 or below, the function returns the age and a note that no emotion analysis is required. This keeps inference fast for most inputs.

### Stage 4: Emotion detection

If the age is above 60, the function runs `prithivMLmods/Speech-Emotion-Classification`, a Wav2Vec2 model fine-tuned on 8 emotion classes: anger, calm, disgust, fear, happy, neutral, sad, surprised. The top class and its confidence are returned alongside the age and senior status.

---

## Design Choices

**Pre-trained models, no fine-tuning.** Both models are ready to use. Fine-tuning was outside scope; audeering's gender and age models are trained on tens of thousands of hours across multiple datasets and perform well out of the box.

**Two-model pipeline.** Age and gender come from one model; emotion from another. Splitting them keeps each stage simple and allows the emotion model to run only when needed, saving compute on inputs below 60.

**Age gate before emotion gate.** Checking age first avoids running the emotion model on every input. This matters on CPU where each model call takes 1 to 2 seconds.

**Rejection message as a first-class output.** The gender rejection is not an error; it is a designed outcome. The interface returns it in the Status box so the user sees exactly what happened.

---

## Limitations

- **Age estimation is approximate.** Expected error is roughly ±5 to 10 years. Near the 60-year threshold, borderline cases may flip between "age only" and "senior citizen."
- **Gender classification can err on atypical voices.** Voices with high pitch, whispering, or heavy background noise may be misclassified as female or child even for male speakers.
- **Audio quality matters.** The model works best on clear, front-facing speech with low background noise. Phone recordings, music in the background, or multiple speakers reduce accuracy.
- **Emotion classes are coarse.** The 8 classes are broad. Mixed or subtle emotions may land in `neutral` or `calm` by default.
- **Not for production use.** This is a demonstration for an academic task. Do not deploy it to make real decisions about people.

---

## Troubleshooting

**`AttributeError: 'AgeGenderModel' object has no attribute 'all_tied_weights_keys'`**

The `transformers` version is 5.x and the custom class is missing `self.post_init()`. The provided Cell 2 already includes this call. If you copied older code, add `self.post_init()` after `self.init_weights()` in `AgeGenderModel.__init__`.

**`ImportError: cannot import name 'Wav2Vec2FeatureExtractor'`**

Run Cell 1 again. If the error persists, restart the runtime and re-run from Cell 1.

**Model download stalls**

Hugging Face rate-limits unauthenticated downloads. If downloads stall or fail, create a free account, generate a read token at huggingface.co/settings/tokens, then add this before Cell 2:

```python
import os
os.environ["HF_TOKEN"] = "hf_xxxxxxxxxxxxxxxx"
```

**Out of memory on GPU**

Run on CPU instead. From Runtime, Change runtime type, then set accelerator to None. Inference slows to 2 to 4 seconds per clip but works without error.

**Gradio public URL does not appear**

Check that `demo.launch(share=True)` ran without error. If your network blocks outbound connections, switch to a personal hotspot or disable any VPN or proxy.

---

## Security and Privacy Notes

- Audio is processed inside the Colab session only. It is not uploaded to any external server beyond the initial model download from Hugging Face.
- The public Gradio link is temporary. It expires when the Colab session ends or after 72 hours, whichever is sooner.
- The interface has no authentication. Treat the public URL as sensitive; anyone with it can upload audio.
- Do not upload recordings of real individuals for real decisions. This is a demonstration project.

---

## Extending the Project

- **Improve age accuracy near 60.** Collect 20 to 30 labeled recordings per age decade and fine-tune the age head on top of the frozen Wav2Vec2 encoder. This can narrow the ±10-year error to ±5.
- **Add noise robustness.** Apply light noise reduction (for example, `noisereduce` or `demucs` speech enhancement) before feature extraction.
- **Extend emotion classes.** Swap `prithivMLmods/Speech-Emotion-Classification` for a model trained on a larger emotion corpus, such as `superb/wav2vec2-base-superb-er`, to add classes like `boredom` or `frustration`.
- **Export to mobile.** Convert the age and gender model to ONNX or TFLite for on-device inference.
- **Batch mode.** Add a tab that accepts a folder of clips and returns a table of results.

---

## Acknowledgments

- **audeering** for `wav2vec2-large-robust-24-ft-age-gender`, trained on aGender, CommonVoice, TIMIT, and VoxCeleb2
- **prithivMLmods** for `Speech-Emotion-Classification`
- **Hugging Face** for the Wav2Vec2 implementation and model hub
- **Gradio** for the interface framework

---
# README — Voice Age and Emotion Detection

---

## Overview

This project detects a speaker's age from a voice recording and applies rules based on gender and age. It only accepts male voices. If a female or child voice is detected, the input is rejected with the message "Upload male voice." If the estimated age is above 60, the speaker is marked as a senior citizen and their emotion is also detected. For speakers below 60, only the age is reported.

**Decision rules:**

| Condition | Action | Output |
|---|---|---|
| Gender is female or child | Reject input | "Upload male voice." |
| Gender is male, age ≤ 60 | Accept, report age only | Estimated age |
| Gender is male, age > 60 | Accept, report age and emotion | Estimated age, Senior Citizen, Emotion |

---

## What This Project Does

1. Loads the audio and resamples it to 16 kHz mono.
2. Estimates age and gender using a pre-trained Wav2Vec2 model from audeering.
3. Gates on gender: male passes, female and child are rejected.
4. Gates on age: if 60 or below, returns the age only.
5. If above 60, runs a second model to detect the emotion and returns age, senior status, and emotion.

The notebook runs entirely in Google Colab with a Gradio interface.

---

## Requirements

- Google Colab account with internet access
- Approximately 2 GB of free disk space for model weights
- CPU works; GPU speeds up inference but is not required
- Approximate first-run time:
  - Model download: 1 to 2 minutes
  - Inference per audio clip: 1 to 3 seconds on CPU

---

## Files and Structure

The notebook has two cells.

| Cell | Purpose |
|---|---|
| Cell 1 | Installs dependencies |
| Cell 2 | Loads models, defines inference logic, launches the Gradio interface |

---

## How to Run

### Step 1: Open Colab

Create a new notebook at colab.research.google.com. GPU is optional. If you have access to a T4, switch to it via Runtime, then Change runtime type, then T4 GPU. If T4 will not connect, continue on CPU; everything works, just slower.

### Step 2: Run Cell 1

```python
!pip install -q gradio transformers torch torchaudio librosa soundfile accelerate
```

This takes about one minute. Warnings about pip dependency conflicts are usually harmless.

### Step 3: Run Cell 2

Paste the full Cell 2 code. It downloads two pre-trained models on first run:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` (about 1.2 GB)
- `prithivMLmods/Speech-Emotion-Classification` (about 300 MB)

Wait for the line `Running on public URL: https://xxxx.gradio.live`. Open that URL in a new tab.

### Step 4: Use the interface

- Upload a voice file or record directly from the microphone.
- Click Analyze.
- Read the four output boxes: Status, Age, Emotion or Info, Message.

**Expected outputs:**

Male, age 35:
```
Status:      Male voice accepted.
Age:         Estimated age: 35.2 years
Emotion/Info: Below 60. Age-only report (no emotion analysis required).
Message:     (empty)
```

Female voice:
```
Status:      Upload male voice.
Age:         Detected gender: female (confidence 0.91)
Emotion/Info: (empty)
Message:     Please provide a male voice recording.
```

Male, age 67:
```
Status:      Male voice accepted.
Age:         Estimated age: 67.4 years (Senior Citizen)
Emotion/Info: Emotion detected: Happy (confidence 0.78)
Message:     (empty)
```

---

## How the Model Works

### Stage 1: Age and gender estimation

The audeering Wav2Vec2 model is fine-tuned for age regression and gender classification. Its output is:

- A single regression value for age, multiplied by 100 to get years
- A 3-class softmax over `child`, `female`, `male`

The model is loaded through a custom class named `AgeGenderModel` that must call `self.post_init()` at the end of `__init__`. This is required by `transformers` 5.x to set the `all_tied_weights_keys` attribute; without it, `from_pretrained()` raises an `AttributeError`. The class also accepts a manual `forward` that returns the pooled hidden states, the age logit, and the gender probabilities.

### Stage 2: Gender gate

If the top gender class is not `male`, the function returns the rejection message immediately. Female and child voices are both blocked.

### Stage 3: Age gate

If the estimated age is 60 or below, the function returns the age and a note that no emotion analysis is required. This keeps inference fast for most inputs.

### Stage 4: Emotion detection

If the age is above 60, the function runs `prithivMLmods/Speech-Emotion-Classification`, a Wav2Vec2 model fine-tuned on 8 emotion classes: anger, calm, disgust, fear, happy, neutral, sad, surprised. The top class and its confidence are returned alongside the age and senior status.

---

## Design Choices

**Pre-trained models, no fine-tuning.** Both models are ready to use. Fine-tuning was outside scope; audeering's gender and age models are trained on tens of thousands of hours across multiple datasets and perform well out of the box.

**Two-model pipeline.** Age and gender come from one model; emotion from another. Splitting them keeps each stage simple and allows the emotion model to run only when needed, saving compute on inputs below 60.

**Age gate before emotion gate.** Checking age first avoids running the emotion model on every input. This matters on CPU where each model call takes 1 to 2 seconds.

**Rejection message as a first-class output.** The gender rejection is not an error; it is a designed outcome. The interface returns it in the Status box so the user sees exactly what happened.

---

## Limitations

- **Age estimation is approximate.** Expected error is roughly ±5 to 10 years. Near the 60-year threshold, borderline cases may flip between "age only" and "senior citizen."
- **Gender classification can err on atypical voices.** Voices with high pitch, whispering, or heavy background noise may be misclassified as female or child even for male speakers.
- **Audio quality matters.** The model works best on clear, front-facing speech with low background noise. Phone recordings, music in the background, or multiple speakers reduce accuracy.
- **Emotion classes are coarse.** The 8 classes are broad. Mixed or subtle emotions may land in `neutral` or `calm` by default.
- **Not for production use.** This is a demonstration for an academic task. Do not deploy it to make real decisions about people.

---

## Troubleshooting

**`AttributeError: 'AgeGenderModel' object has no attribute 'all_tied_weights_keys'`**

The `transformers` version is 5.x and the custom class is missing `self.post_init()`. The provided Cell 2 already includes this call. If you copied older code, add `self.post_init()` after `self.init_weights()` in `AgeGenderModel.__init__`.

**`ImportError: cannot import name 'Wav2Vec2FeatureExtractor'`**

Run Cell 1 again. If the error persists, restart the runtime and re-run from Cell 1.

**Model download stalls**

Hugging Face rate-limits unauthenticated downloads. If downloads stall or fail, create a free account, generate a read token at huggingface.co/settings/tokens, then add this before Cell 2:

```python
import os
os.environ["HF_TOKEN"] = "hf_xxxxxxxxxxxxxxxx"
```

**Out of memory on GPU**

Run on CPU instead. From Runtime, Change runtime type, then set accelerator to None. Inference slows to 2 to 4 seconds per clip but works without error.

**Gradio public URL does not appear**

Check that `demo.launch(share=True)` ran without error. If your network blocks outbound connections, switch to a personal hotspot or disable any VPN or proxy.

---

## Security and Privacy Notes

- Audio is processed inside the Colab session only. It is not uploaded to any external server beyond the initial model download from Hugging Face.
- The public Gradio link is temporary. It expires when the Colab session ends or after 72 hours, whichever is sooner.
- The interface has no authentication. Treat the public URL as sensitive; anyone with it can upload audio.
- Do not upload recordings of real individuals for real decisions. This is a demonstration project.

---

## Extending the Project

- **Improve age accuracy near 60.** Collect 20 to 30 labeled recordings per age decade and fine-tune the age head on top of the frozen Wav2Vec2 encoder. This can narrow the ±10-year error to ±5.
- **Add noise robustness.** Apply light noise reduction (for example, `noisereduce` or `demucs` speech enhancement) before feature extraction.
- **Extend emotion classes.** Swap `prithivMLmods/Speech-Emotion-Classification` for a model trained on a larger emotion corpus, such as `superb/wav2vec2-base-superb-er`, to add classes like `boredom` or `frustration`.
- **Export to mobile.** Convert the age and gender model to ONNX or TFLite for on-device inference.
- **Batch mode.** Add a tab that accepts a folder of clips and returns a table of results.

---

## Acknowledgments

- **audeering** for `wav2vec2-large-robust-24-ft-age-gender`, trained on aGender, CommonVoice, TIMIT, and VoxCeleb2
- **prithivMLmods** for `Speech-Emotion-Classification`
- **Hugging Face** for the Wav2Vec2 implementation and model hub
- **Gradio** for the interface framework

---
<img width="1366" height="566" alt="Screenshot (57)" src="https://github.com/user-attachments/assets/560f7d1b-1e6d-4bd6-bc7b-52505f3d8647" />

## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each pre-trained model carries its own license, which must be respected separately:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` is released for non-commercial research. Check the model card for current terms.
- `prithivMLmods/Speech-Emotion-Classification` is distributed under the terms listed on its Hugging Face model card.
- Wav2Vec2 and the `transformers` library are licensed by Hugging Face under Apache 2.0.
## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each pre-trained model carries its own license, which must be respected separately:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` is released for non-commercial research. Check the model card for current terms.
- `prithivMLmods/Speech-Emotion-Classification` is distributed under the terms listed on its Hugging Face model card.
- Wav2Vec2 and the `transformers` library are licensed by Hugging Face under Apache 2.0.
## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each pre-trained model carries its own license, which must be respected separately:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` is released for non-commercial research. Check the model card for current terms.
- `prithivMLmods/Speech-Emotion-Classification` is distributed under the terms listed on its Hugging Face model card.
- Wav2Vec2 and the `transformers` library are licensed by Hugging Face under Apache 2.0.
## License

This is a demonstration project created for an academic task. It is not licensed for production use. Each pre-trained model carries its own license, which must be respected separately:

- `audeering/wav2vec2-large-robust-24-ft-age-gender` is released for non-commercial research. Check the model card for current terms.
- `prithivMLmods/Speech-Emotion-Classification` is distributed under the terms listed on its Hugging Face model card.
- Wav2Vec2 and the `transformers` library are licensed by Hugging Face under Apache 2.0.

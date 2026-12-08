# # \ud83c\udf10 Nationality & Face Attribute Detection System

This project is an interactive, web-based AI application built with **Streamlit** and **DeepFace** that analyzes facial features to predict nationality/ethnicity, emotion, age, and dress color based on dynamic, conditional requirements.

---

## \ud83d\ude80 Features

*   **Face Analysis**: Powered by the DeepFace library for accurate facial attribute prediction.
*   **Nationality & Ethnicity Mapping**: Maps predicted genetic races to standard cultural nationalities.
*   **Smart Dress Color Detection**: Auto-detects the dominant clothing color from the area below the face using **K-Means Clustering** in OpenCV.
*   **Conditional Processing Logic**:
    *   \ud83c\uddee\ud83c\uddf3 **Indian**: Predicts **Age**, **Emotion**, and **Dress Color**.
    *   \ud83c\uddfa\ud83c\dfdf **US (White)**: Predicts **Age** and **Emotion**.
    *   \ud83c\udde6\ud83c\uddfb **African**: Predicts **Emotion** and **Dress Color**.
    *   \ud83c\udf0e **Others**: Predicts **Nationality** and **Emotion**.
*   **Detailed Analytics**: Expandable charts displaying the probability breakdown for both emotions and races.

---

## \ud83d\udee0\ufe0f Tech Stack

*   **Frontend**: Streamlit
*   **AI/Computer Vision**: DeepFace (backed by TensorFlow), OpenCV
*   **Machine Learning**: Scikit-learn (K-Means)
*   **Deployment**: Pyngrok (for secure tunneling on Google Colab)

---

## \ud83d\udcbd Project Structure

```bash
.
└── nationality_detection_app.py  # Main Streamlit application source code
```

---

## \ud83d\udc68\u200d\ud83d\udcbb How to Set Up and Run

### 1. Install Requirements
Ensure you install all the necessary Python packages:
```bash
pip install deepface opencv-python numpy pillow matplotlib streamlit pyngrok scikit-learn
```

### 2. Configure Ngrok Tunneling
To expose the Streamlit server directly from your environment (or Colab), replace the `NGROK_TOKEN` placeholder with your token from [ngrok](https://dashboard.ngrok.com/):
```python
NGROK_TOKEN = "YOUR_NGROK_AUTHTOKEN"
```

### 3. Launch the Application
Run the deployment cells to launch the Streamlit server and build the secure public URL. Click the provided URL to launch the app directly in your browser!

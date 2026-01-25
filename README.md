# Face Recognition with ArcFace ONNX and 5-Point Alignment

This project implements a **CPU-first face recognition pipeline** using:
- **OpenCV** for camera access and Haar face detection
- **MediaPipe FaceMesh** for 5-point facial landmarks
- **ArcFace ONNX** for deep face embeddings
- **SciPy** for similarity metrics
- **NumPy** for numerical operations

The pipeline is modular, explainable, and reproducible across macOS, Linux, and Windows.

---

## 📂 Project Structure

face-recognition-5pt/
├── data/
│   ├── enroll/        # Saved aligned crops (debugging only)
│   └── db/            # Face embeddings database
├── models/
│   └── embedder_arcface.onnx  # ArcFace ONNX model
├── src/
│   ├── camera.py       # Webcam test
│   ├── detect.py       # Haar face detection
│   ├── landmarks.py    # 5-point landmark extraction
│   ├── align.py        # Face alignment
│   ├── embed.py        # Embedding extraction
│   ├── enroll.py       # Enrollment pipeline
│   ├── evaluate.py     # Threshold evaluation
│   ├── recognize.py    # Live recognition
│   └── haar_5pt.py    # Haar + FaceMesh integration
└── README.md

---

## ⚙️ Environment Setup

1. Create a virtual environment:
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   .venv\Scripts\Activate.ps1  # Windows PowerShell
python -m pip install --upgrade pip
pip install opencv-python numpy onnxruntime scipy tqdm mediapipe

python -m src.camera
python -m src.detect
python -m src.landmarks
python -m src.align
python -m src.embed
python -m src.enroll
python -m src.evaluate
python -m src.recognize

📖 References
ArcFace: Additive Angular Margin Loss for Deep Face Recognition (CVPR 2019)

InsightFace Project (github.com in Bing)

ONNX Runtime

OpenCV Documentation

MediaPipe FaceMesh (developers.google.com in Bing)

✅ Outcome
By the end of setup, you’ll have:

A CPU-only, real-time face recognition system

Modular stages for detection, alignment, embedding, and recognition

A reproducible and explainable pipeline suitable for research and deployment
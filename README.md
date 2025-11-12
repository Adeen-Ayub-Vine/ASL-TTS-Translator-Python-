# ASL Alphabet to Text & Speech Translator

A Python application that translates **American Sign Language (ASL) alphabet gestures** into **text** and **speech** in real-time using a webcam.  

This project uses **TensorFlow/Keras** for CNN-based ASL alphabet recognition and **MediaPipe** for hand landmark detection.

---

## Features

- Recognizes ASL **letters A-Z** in real-time.  
- Converts recognized letters to **text** on screen.  
- Converts letters to **speech** using text-to-speech (TTS).  
- Smooth predictions using a **prediction buffer** to reduce flickering.  
- Data augmentation during training for better generalization.

---

## Dataset

- https://www.kaggle.com/datasets/grassknoted/asl-alphabet

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/asl-translator.git
```

2. Create and Activate the Python Virtual Environment

# Windows
```bash
python -m venv venv
venv\Scripts\activate
```

# Mac/Linux
```bash
python -m venv venv
source venv/bin/activate
```

3. Install Dependencies

```bash
pip install numpy opencv-python pyttsx3 mediapipe tensorflow scikit-learn
```

4. Run

```bash
python main.py
```

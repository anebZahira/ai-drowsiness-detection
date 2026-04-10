# Driver Drowsiness Detection — Setup Guide
# Driver Drowsiness Detection — Setup Guide

##  Project Overview

This project detects driver drowsiness in real-time using computer vision.

It includes two versions:

-  **Simple Version** → OpenCV only
-  **Advanced Version** → dlib (EAR, MAR, head pose)

The system detects:
-  Eyes closed for too long  
-  Yawning  
-  Head tilt / distraction  

When drowsiness is detected, an alarm is triggered.

---

# 🟢 Quick Start (Version 1 — Simple, no dlib)

##  Install dependencies

```bash
pip install opencv-python

### Generate a test alarm sound (run once)
```bash
python -c "import wave, struct, math; \
with wave.open('alarm.wav','w') as f: \
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(44100); \
    f.writeframes(b''.join(struct.pack('<h',int(32767*math.sin(2*math.pi*880*t/44100))) for t in range(88200))); \
print('alarm.wav created')"
```

### Run
```bash
python drowsiness_simple.py
```

---

## Advanced Version (with dlib EAR + yawn + head pose)

### Install dependencies
```bash
pip install opencv-python dlib scipy imutils
```
> **Note**: dlib needs CMake. If `pip install dlib` fails:
> - Windows: `pip install cmake` first, then try again
> - Ubuntu: `sudo apt-get install cmake libboost-all-dev`
> - Mac: `brew install cmake`

### Download the 68-point landmark model
```bash
python -c "import urllib.request, bz2, os; \
url='http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'; \
print('Downloading model...'); \
urllib.request.urlretrieve(url, 'model.dat.bz2'); \
with bz2.open('model.dat.bz2') as f, open('shape_predictor_68_face_landmarks.dat','wb') as o: \
    o.write(f.read()); \
os.remove('model.dat.bz2'); \
print('Done!')"
```

### Run
```bash
python drowsiness_advanced.py
```

---

## Troubleshooting

| Problem             | Fix                                          |
| ------------------- | -------------------------------------------- |
| Webcam not opening  | Change `VideoCapture(0)` → `VideoCapture(1)` |
| dlib not installing | Install `cmake` first                        |
| model not found     | Ensure `.dat` file is in project folder      |
| alarm not working   | Replace `playsound` with `pygame`            |
| laggy video         | reduce frame size in code                    |
| false alarms        | increase `EAR_CONSEC_FRAMES`                 |
| eyes not detected   | lower `EAR_THRESHOLD`                        |

---

## Tuning the Parameters

```python
# In drowsiness_advanced.py, adjust these at the top:

EAR_THRESHOLD     = 0.25   # Lower = only flags very closed eyes (less sensitive)
                           # Higher = flags even slightly drooping eyes (more sensitive)

EAR_CONSEC_FRAMES = 20     # 20 frames @ 30fps ≈ 0.67 seconds
                           # Increase to avoid false alarms from blinks

MAR_THRESHOLD     = 0.6    # How wide the mouth must open to count as a yawn

ALARM_SOUND = "alarm.wav"  # Replace with any .wav file path
```

---

## Project File Structure

```
project /
├── venv/
├── SETUP_GUIDE.md
├── drowsiness_simple.py
├── drowsiness_advanced.py
├── alarm.wav
├── shape_predictor_68_face_landmarks.dat
```
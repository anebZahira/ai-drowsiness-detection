"""
============================================================
 Driver Drowsiness Detection — Version 1 (Fixed)
 Uses: OpenCV only + Windows sound (winsound)
============================================================
"""

import cv2
import time
import threading
import winsound   # ✅ FIXED: no playsound needed


# ─── CONFIGURATION ─────────────────────────────────────────
EYE_CLOSED_SECONDS = 2.0
# ───────────────────────────────────────────────────────────


def play_alarm():
    """Simple beep alarm (reliable on Windows)."""
    winsound.Beep(1000, 1000)


def load_cascades():
    """Load Haar cascades from OpenCV."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    if face_cascade.empty() or eye_cascade.empty():
        raise RuntimeError("Failed to load Haar cascades")

    return face_cascade, eye_cascade


def draw_status(frame, eyes_detected, closed_duration, alarm_triggered):
    h, w = frame.shape[:2]

    if alarm_triggered:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 6)
        cv2.putText(frame, "⚠ DROWSY! WAKE UP!", (50, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    elif eyes_detected:
        cv2.putText(frame, "Eyes: OPEN", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    else:
        cv2.putText(frame, f"Eyes CLOSED ({closed_duration:.1f}s)", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)

    cv2.putText(frame, "Press Q to quit", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


def main():
    print("Starting system...")

    face_cascade, eye_cascade = load_cascades()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    eyes_closed_since = None
    alarm_playing = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, 1.1, 5, minSize=(80, 80)
        )

        eyes_detected = False

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 200, 0), 2)

            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            eyes = eye_cascade.detectMultiScale(
                roi_gray, 1.1, 10, minSize=(20, 20)
            )

            if len(eyes) >= 2:
                eyes_detected = True
                for (ex, ey, ew, eh) in eyes[:2]:
                    cv2.rectangle(roi_color, (ex, ey),
                                  (ex+ew, ey+eh), (0, 255, 0), 2)

        # ── TIMER LOGIC (FIXED) ─────────────────────────────
        now = time.time()

        if eyes_detected:
            eyes_closed_since = None
            alarm_playing = False
            closed_duration = 0.0
        else:
            if eyes_closed_since is None:
                eyes_closed_since = now

            closed_duration = now - eyes_closed_since

        # ── ALARM ───────────────────────────────────────────
        alarm_triggered = closed_duration >= EYE_CLOSED_SECONDS

        if alarm_triggered and not alarm_playing:
            alarm_playing = True
            threading.Thread(target=play_alarm, daemon=True).start()

        draw_status(frame, eyes_detected, closed_duration, alarm_triggered)

        cv2.imshow("Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")


if __name__ == "__main__":
    main()
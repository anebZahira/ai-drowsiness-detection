import cv2
import numpy as np
import mediapipe as mp
import threading
import time
import winsound

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EYE_CLOSED_TIME_WARNING = 2     # seconds
EYE_CLOSED_TIME_DANGER = 4       # seconds

stop_alarm = False
alarm_state = 0  # 0=off, 1=warning, 2=danger

# ─────────────────────────────────────────────
# MEDIA PIPE SETUP
# ─────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indexes (MediaPipe FaceMesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ─────────────────────────────────────────────
# EYE RATIO FUNCTION (MediaPipe version)
# ─────────────────────────────────────────────
def eye_aspect_ratio(landmarks, eye_points, w, h):
    points = []
    for i in eye_points:
        lm = landmarks[i]
        points.append((int(lm.x * w), int(lm.y * h)))

    # vertical distances
    v1 = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    v2 = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    # horizontal
    h_dist = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    ear = (v1 + v2) / (2.0 * h_dist)
    return ear


# ─────────────────────────────────────────────
# CONTINUOUS ALARM
# ─────────────────────────────────────────────
def alarm_loop(level):
    global stop_alarm

    freq = 1000 if level == 1 else 1500

    while not stop_alarm:
        winsound.Beep(freq, 400)
        time.sleep(0.2)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)

eyes_closed_start = None
alarm_thread = None

print("🚗 MediaPipe Drowsiness System Running...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    ear = 1.0
    eyes_closed = False

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark

        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)

        ear = (left_ear + right_ear) / 2.0

        # ── EYE STATE ──
        if ear < 0.20:
            eyes_closed = True
            if eyes_closed_start is None:
                eyes_closed_start = time.time()
        else:
            eyes_closed_start = None

    # ─────────────────────────────────────────────
    # DROWSINESS LOGIC (LEVEL SYSTEM)
    # ─────────────────────────────────────────────
    alarm_state = 0

    if eyes_closed_start:
        duration = time.time() - eyes_closed_start

        if duration > EYE_CLOSED_TIME_DANGER:
            alarm_state = 2
        elif duration > EYE_CLOSED_TIME_WARNING:
            alarm_state = 1

    # ─────────────────────────────────────────────
    # ALARM CONTROL (CONTINUOUS)
    # ─────────────────────────────────────────────
    if alarm_state > 0 and (alarm_thread is None or not alarm_thread.is_alive()):
        stop_alarm = False
        alarm_thread = threading.Thread(target=alarm_loop, args=(alarm_state,), daemon=True)
        alarm_thread.start()

    if alarm_state == 0:
        stop_alarm = True

    # ─────────────────────────────────────────────
    # UI
    # ─────────────────────────────────────────────
    color = (0, 255, 0)

    if alarm_state == 1:
        color = (0, 165, 255)
        text = "WARNING: Eyes Closed"
    elif alarm_state == 2:
        color = (0, 0, 255)
        text = "DANGER: WAKE UP!"
    else:
        text = "Driver Alert: OK"

    cv2.putText(frame, text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, f"EAR: {ear:.2f}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("MediaPipe Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ─────────────────────────────────────────────
stop_alarm = True
cap.release()
cv2.destroyAllWindows()
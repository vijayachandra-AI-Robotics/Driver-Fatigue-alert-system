import cv2
import mediapipe as mp
import numpy as np
import pygame
import time

# ============================================================
# DRIVER FATIGUE ALERT SYSTEM
# ============================================================

# -------------------- Alarm Setup ---------------------------

pygame.mixer.init()

ALARM_FILE = "alert-alarm.mp3"

# -------------------- MediaPipe Setup ------------------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -------------------- Eye Landmark Points --------------------
# MediaPipe Face Mesh landmark indices

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# -------------------- Fatigue Parameters ---------------------

EAR_THRESHOLD = 0.21
CLOSED_TIME = 2.0

eyes_closed_start = None
alarm_playing = False


# ============================================================
# Calculate Eye Aspect Ratio
# ============================================================

def calculate_ear(eye_points):

    # Vertical distances
    vertical_1 = np.linalg.norm(
        eye_points[1] - eye_points[5]
    )

    vertical_2 = np.linalg.norm(
        eye_points[2] - eye_points[4]
    )

    # Horizontal distance
    horizontal = np.linalg.norm(
        eye_points[0] - eye_points[3]
    )

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear


# ============================================================
# Start Camera
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

print("Driver Fatigue Alert System Started")
print("Press Q to quit.")


# ============================================================
# Main Loop
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    # Flip image horizontally for mirror view
    frame = cv2.flip(frame, 1)

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Process face
    results = face_mesh.process(rgb_frame)

    status = "NORMAL"
    ear = 0.0

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        h, w, _ = frame.shape

        # Convert eye landmarks to pixel coordinates
        left_eye_points = np.array([
            [
                int(face_landmarks.landmark[index].x * w),
                int(face_landmarks.landmark[index].y * h)
            ]
            for index in LEFT_EYE
        ])

        right_eye_points = np.array([
            [
                int(face_landmarks.landmark[index].x * w),
                int(face_landmarks.landmark[index].y * h)
            ]
            for index in RIGHT_EYE
        ])

        # Calculate EAR for both eyes
        left_ear = calculate_ear(left_eye_points)
        right_ear = calculate_ear(right_eye_points)

        ear = (left_ear + right_ear) / 2.0

        # Draw eye landmarks
        for point in left_eye_points:
            cv2.circle(
                frame,
                tuple(point),
                2,
                (0, 255, 0),
                -1
            )

        for point in right_eye_points:
            cv2.circle(
                frame,
                tuple(point),
                2,
                (0, 255, 0),
                -1
            )

        # ----------------------------------------------------
        # Detect prolonged eye closure
        # ----------------------------------------------------

        if ear < EAR_THRESHOLD:

            if eyes_closed_start is None:
                eyes_closed_start = time.time()

            closed_duration = time.time() - eyes_closed_start

            status = "EYES CLOSED"

            if closed_duration >= CLOSED_TIME:

                status = "FATIGUE ALERT"

                if not alarm_playing:

                    pygame.mixer.music.load(ALARM_FILE)
                    pygame.mixer.music.play(-1)

                    alarm_playing = True

        else:

            eyes_closed_start = None

            if alarm_playing:

                pygame.mixer.music.stop()

                alarm_playing = False

    else:

        status = "NO FACE DETECTED"

        eyes_closed_start = None

        if alarm_playing:

            pygame.mixer.music.stop()

            alarm_playing = False


    # ========================================================
    # Display Information
    # ========================================================

    cv2.putText(
        frame,
        f"EAR: {ear:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # Display fatigue warning
    if status == "FATIGUE ALERT":

        cv2.putText(
            frame,
            "WAKE UP! DRIVER FATIGUE DETECTED!",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # Show camera
    cv2.imshow(
        "Driver Fatigue Alert System",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# Cleanup
# ============================================================

if alarm_playing:
    pygame.mixer.music.stop()

cap.release()

cv2.destroyAllWindows()

face_mesh.close()

pygame.mixer.quit()

print("Driver Fatigue Alert System Stopped")
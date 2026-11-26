
import cv2
import mediapipe as mp
import numpy as np
import time
import winsound

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark points
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Settings
EAR_THRESHOLD = 0.23
CLOSED_FRAMES = 20

counter = 0
last_alert = 0

# Calculate Eye Aspect Ratio
def calculate_ear(eye):
    vertical1 = np.linalg.norm(eye[1] - eye[5])
    vertical2 = np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])

    return (vertical1 + vertical2) / (2.0 * horizontal)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Driver Drowsiness Detection Started")
print("Press Q to exit")

while True:

    success, frame = cap.read()

    if not success:
        print("Unable to read webcam")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:

        for face in results.multi_face_landmarks:

            h, w, _ = frame.shape

            # Extract eye coordinates
            left_eye = np.array([
                [int(face.landmark[i].x * w),
                 int(face.landmark[i].y * h)]
                for i in LEFT_EYE
            ])

            right_eye = np.array([
                [int(face.landmark[i].x * w),
                 int(face.landmark[i].y * h)]
                for i in RIGHT_EYE
            ])

            # Calculate EAR
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)

            ear = (left_ear + right_ear) / 2.0

            # Draw eye points
            for point in left_eye:
                cv2.circle(frame, tuple(point), 2,
                           (0, 255, 0), -1)

            for point in right_eye:
                cv2.circle(frame, tuple(point), 2,
                           (0, 255, 0), -1)

            # Check eye closure
            if ear < EAR_THRESHOLD:
                counter += 1
            else:
                counter = 0

            cv2.putText(
                frame,
                f"EAR: {ear:.2f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 2
            )

            if counter >= CLOSED_FRAMES:

                cv2.putText(
                    frame,
                    "DROWSINESS ALERT!",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3
                )

                # Sound alert every 1.5 seconds
                if time.time() - last_alert > 1.5:
                    winsound.Beep(1000, 500)
                    last_alert = time.time()

            else:
                cv2.putText(
                    frame,
                    "STATUS: ACTIVE",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2
                )

    else:
        counter = 0
        cv2.putText(
            frame,
            "Face Not Detected",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    cv2.imshow(
        "Driver Drowsiness Detection System",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
face_mesh.close()
cv2.destroyAllWindows()

print("Project Stopped")

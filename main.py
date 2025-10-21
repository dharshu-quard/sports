import cv2
import mediapipe as mp
import numpy as np
import time

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Start webcam
cap = cv2.VideoCapture(0)

# For jump detection
baseline_y = None
jump_start_time = None
jump_height = 0
best_jump_height = 0

# Strength counter (squats/pushups approx.)
strength_count = 0
in_down_position = False

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Ignoring empty frame.")
            continue

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            landmarks = results.pose_landmarks.landmark

            # Extract key points: hip, shoulder, foot
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
            left_foot = landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value]
            right_foot = landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value]
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

            # Approximate height (shoulder to foot distance in pixels)
            h, w, _ = image.shape
            avg_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            avg_foot_y = (left_foot.y + right_foot.y) / 2
            height_pixels = abs(avg_foot_y - avg_shoulder_y) * h

            cv2.putText(image, f"Height (px): {int(height_pixels)}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # Jump detection using hip Y position
            avg_hip_y = (left_hip.y + right_hip.y) / 2 * h

            if baseline_y is None:
                baseline_y = avg_hip_y

            displacement = baseline_y - avg_hip_y  # how much hips moved upward

            if displacement > 40:  # Threshold for jump
                if jump_start_time is None:
                    jump_start_time = time.time()
                jump_height = displacement
                best_jump_height = max(best_jump_height, jump_height)
                cv2.putText(image, f"Jumping! Height: {int(jump_height)} px",
                            (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                if jump_start_time:
                    jump_duration = time.time() - jump_start_time
                    cv2.putText(image, f"Jump Recorded! Max Height: {int(best_jump_height)} px, Duration: {jump_duration:.2f}s",
                                (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    jump_start_time = None
                    best_jump_height = 0

            # Strength estimation (squat-like movement based on hip position)
            if avg_hip_y > baseline_y + 30:  # Down position
                in_down_position = True
            elif in_down_position and avg_hip_y < baseline_y:
                strength_count += 1
                in_down_position = False

            cv2.putText(image, f"Strength (squats count): {strength_count}",
                        (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        cv2.imshow('Sports Talent Assessment - Long Jump & Strength', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()


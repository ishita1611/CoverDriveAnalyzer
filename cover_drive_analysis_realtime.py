import cv2
import mediapipe as mp
import numpy as np
import time
import json
import argparse
import os

import yt_dlp
import os
import cv2

# ---- Download YouTube video (Short or normal) ----
url = "https://youtube.com/shorts/vSX3IRxGnNY"  # replace with any video/short URL
video_path = os.path.join(os.getcwd(), "input_video.mp4")

if not os.path.exists(video_path):
    ydl_opts = {
        'format': 'mp4',
        'outtmpl': video_path,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    print(f"Video downloaded to {video_path}")
else:
    print(f"Video already exists: {video_path}")

# ---- Then feed the local file to OpenCV ----
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise Exception(f"❌ Could not open video at {video_path}") 
# Pose setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Returns the angle between three points"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
    return angle

def analyze_frame(landmarks, frame_width, frame_height):
    feedback = {}

    # Bat swing angle (using shoulders & wrists)
    left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * frame_width,
                     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * frame_height]
    left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x * frame_width,
                  landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y * frame_height]
    left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * frame_width,
                  landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * frame_height]
    
    bat_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
    feedback["bat_angle"] = bat_angle

    # Head stillness (nose vs shoulder)
    nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x * frame_width,
            landmarks[mp_pose.PoseLandmark.NOSE.value].y * frame_height]
    head_stillness = np.linalg.norm(np.array(nose) - np.array(left_shoulder))
    feedback["head_stillness"] = head_stillness

    # Foot movement (hips vs ankles)
    left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x * frame_width,
                landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y * frame_height]
    left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x * frame_width,
                  landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y * frame_height]
    foot_movement = np.linalg.norm(np.array(left_hip) - np.array(left_ankle))
    feedback["foot_movement"] = foot_movement

    return feedback

def main(video_path, normalize_fps=30, width=720):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: Could not open video.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    out = cv2.VideoWriter(
        os.path.join(output_dir, "annotated_video.mp4"),
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (frame_width, frame_height)
    )

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    feedback_log = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            feedback = analyze_frame(results.pose_landmarks.landmark, frame_width, frame_height)
            feedback_log.append(feedback)

            # Overlay feedback text
            cv2.putText(frame, f"Bat Angle: {feedback['bat_angle']:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame, f"Head Stillness: {feedback['head_stillness']:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame, f"Foot Movement: {feedback['foot_movement']:.2f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Save evaluation to JSON
    with open(os.path.join(output_dir, "evaluation.json"), "w") as f:
        json.dump(feedback_log, f, indent=4)

    print("✅ Processing complete! Results saved in /output")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cricket Cover Drive Analyzer")
    parser.add_argument("--input", type=str, required=True, help="Path to video file or webcam index")
    parser.add_argument("--normalize_fps", type=int, default=30, help="Target FPS")
    parser.add_argument("--width", type=int, default=720, help="Resize width for processing")
    args = parser.parse_args()

    main(args.input, args.normalize_fps, args.width)


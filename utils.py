import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose

def init_pose_model():
    return mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

def get_landmarks(image, pose):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    return results.pose_landmarks

def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)  # First
    b = np.array(b)  # Mid
    c = np.array(c)  # End

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return angle

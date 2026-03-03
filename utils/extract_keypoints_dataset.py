import os
import cv2
import csv
import numpy as np
from tqdm import tqdm
import mediapipe as mp

# -----------------------------
# Config
# -----------------------------
INDEX_CSV = "dataset_index.csv"
OUTPUT_DIR = "keypoints"
SEQ_LEN = 64

os.makedirs(OUTPUT_DIR, exist_ok=True)

mp_holistic = mp.solutions.holistic


# -----------------------------
# Face reduction (53 indices)
# IMPORTANT: must match your training standard
# -----------------------------
FACE_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109,
    151, 9, 8, 168, 6, 197, 195, 5, 4, 1,
    19, 94, 2, 164, 0, 17, 18
]


def pad_or_trim(seq, target_len=64):
    T = len(seq)

    if T == target_len:
        return np.array(seq)

    if T > target_len:
        return np.array(seq[:target_len])

    pad = np.zeros((target_len - T, 128, 3))
    return np.concatenate([np.array(seq), pad], axis=0)


def extract_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        refine_face_landmarks=False
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            pose = np.zeros((33, 3))
            lhand = np.zeros((21, 3))
            rhand = np.zeros((21, 3))
            face = np.zeros((53, 3))

            if results.pose_landmarks:
                for i, lm in enumerate(results.pose_landmarks.landmark):
                    pose[i] = [lm.x, lm.y, lm.z]

            if results.left_hand_landmarks:
                for i, lm in enumerate(results.left_hand_landmarks.landmark):
                    lhand[i] = [lm.x, lm.y, lm.z]

            if results.right_hand_landmarks:
                for i, lm in enumerate(results.right_hand_landmarks.landmark):
                    rhand[i] = [lm.x, lm.y, lm.z]

            if results.face_landmarks:
                for i, idx in enumerate(FACE_INDICES):
                    lm = results.face_landmarks.landmark[idx]
                    face[i] = [lm.x, lm.y, lm.z]

            full = np.concatenate([pose, lhand, rhand, face], axis=0)  # (128,3)
            frames.append(full)

    cap.release()

    return pad_or_trim(frames, SEQ_LEN)


def main():
    with open(INDEX_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in tqdm(reader, desc="Extracting keypoints"):
            uid = row["uid"]
            video_path = row["video_path"]

            out_path = os.path.join(OUTPUT_DIR, f"{uid}.npz")

            if os.path.exists(out_path):
                continue

            kp = extract_from_video(video_path)

            np.savez_compressed(
                out_path,
                pose=kp[:, :33],
                lhand=kp[:, 33:54],
                rhand=kp[:, 54:75],
                face=kp[:, 75:]
            )


if __name__ == "__main__":
    main()
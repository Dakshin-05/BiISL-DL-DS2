# demo_video.py
import cv2
import torch
import numpy as np
import mediapipe as mp

from model import PoseToGloss


# -------------------------
# CONFIG
# -------------------------
MODEL_PATH = "models/pose2gloss.pt"
VIDEO_PATH = "input_video.mov"   # change this
MAX_T = 64


# -------------------------
# Face indices (same as training)
# -------------------------
FACE_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109,
    151, 9, 8, 168, 6, 197, 195, 5, 4, 1,
    19, 94, 2, 164, 0, 17, 18
]


# -------------------------
# Normalization
# -------------------------
def normalize_skeleton(sequence):
    seq = sequence.copy()

    for t in range(seq.shape[0]):
        frame = seq[t]

        left_shoulder = frame[11]
        right_shoulder = frame[12]

        center = (left_shoulder + right_shoulder) / 2.0
        frame = frame - center

        scale = np.linalg.norm(left_shoulder - right_shoulder)
        if scale > 1e-6:
            frame = frame / scale

        seq[t] = frame

    return seq


# -------------------------
# Extract keypoints from video
# -------------------------
def extract_keypoints(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    mp_holistic = mp.solutions.holistic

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

    return np.array(frames)


# -------------------------
# Pad / truncate
# -------------------------
def pad_or_trim(x, max_len=64):
    if x.shape[0] >= max_len:
        return x[:max_len]

    pad = np.zeros((max_len - x.shape[0], x.shape[1], x.shape[2]))
    return np.concatenate([x, pad], axis=0)


# -------------------------
# Load model
# -------------------------
ckpt = torch.load(MODEL_PATH, map_location="cpu")

gloss2id = ckpt["gloss2id"]
id2gloss = {v: k for k, v in gloss2id.items()}

model = PoseToGloss(384, len(gloss2id))
model.load_state_dict(ckpt["model"])
model.eval()


# -------------------------
# Run inference
# -------------------------
print("Extracting keypoints...")
x = extract_keypoints(VIDEO_PATH)

if len(x) == 0:
    print("No landmarks detected.")
    exit()

x = normalize_skeleton(x)
x = pad_or_trim(x, MAX_T)

x = x.reshape(MAX_T, -1)  # (64,384)
x = torch.tensor(x).unsqueeze(0).float()

with torch.no_grad():
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    pred = logits.argmax(dim=1).item()
    confidence = probs[0, pred].item()

print("\nPredicted gloss:", id2gloss[pred])
print("Confidence:", round(confidence, 4))
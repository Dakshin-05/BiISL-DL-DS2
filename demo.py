# demo.py
import torch
import numpy as np

from model import PoseToGloss


# -------------------------
# Normalization (same as training)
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
# Load checkpoint
# -------------------------
ckpt = torch.load("models/pose2glossBest.pt", map_location="cpu")

gloss2id = ckpt["gloss2id"]
id2gloss = {v: k for k, v in gloss2id.items()}

model = PoseToGloss(384, len(gloss2id))
model.load_state_dict(ckpt["model"])
model.eval()


# -------------------------
# Load keypoints file
# -------------------------
data = np.load("keypoints/e3cb85de-8cb8-4118-bcb7-cab3531c40c3.npz")

pose = data["pose"]      # (T,33,3)
lh = data["lhand"]       # (T,21,3)
rh = data["rhand"]       # (T,21,3)
face = data["face"]      # (T,53,3)

x = np.concatenate([pose, lh, rh, face], axis=1)  # (T,128,3)

# Normalize
x = normalize_skeleton(x)

# Flatten
x = x.reshape(x.shape[0], -1)  # (T,384)


# -------------------------
# Pad / Truncate
# -------------------------
MAX_T = 64

if x.shape[0] >= MAX_T:
    x = x[:MAX_T]
else:
    pad = np.zeros((MAX_T - x.shape[0], x.shape[1]))
    x = np.concatenate([x, pad], axis=0)

x = torch.tensor(x).unsqueeze(0).float()  # (1,64,384)


# -------------------------
# Inference
# -------------------------
with torch.no_grad():
    logits = model(x)
    pred = logits.argmax(dim=1).item()
    probs = torch.softmax(logits, dim=1)
    confidence = probs[0, pred].item()

print("Predicted gloss:", id2gloss[pred])
print("Confidence:", round(confidence, 4))

print("Predicted gloss:", id2gloss[pred])
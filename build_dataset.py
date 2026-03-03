import os
import csv
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

INDEX_CSV = "dataset_index.csv"
KEYPOINT_DIR = "keypoints"
TEST_SPLIT = 0.2
BATCH_SIZE = 16

# -----------------------------
# Helper Functions
# -----------------------------
def normalize_skeleton(sequence):
    """
    sequence: (T, 128, 3)
    Returns normalized skeleton.
    """

    seq = sequence.copy()

    for t in range(seq.shape[0]):

        frame = seq[t]

        # Shoulders (MediaPipe pose indices)
        left_shoulder = frame[11]
        right_shoulder = frame[12]

        # Center = midpoint of shoulders
        center = (left_shoulder + right_shoulder) / 2.0

        # Translate
        frame = frame - center

        # Scale by shoulder distance
        scale = np.linalg.norm(left_shoulder - right_shoulder)

        if scale > 1e-6:
            frame = frame / scale

        seq[t] = frame

    return seq

def augment_sequence(sequence, noise_std=0.01, mask_prob=0.1):
    """
    sequence: (T, 128, 3)
    """

    seq = sequence.copy()

    # Gaussian noise
    noise = np.random.normal(0, noise_std, seq.shape)
    seq += noise

    # Temporal frame masking
    T = seq.shape[0]
    for t in range(T):
        if np.random.rand() < mask_prob:
            seq[t] = 0

    return seq

# -----------------------------
# Step 1: Read dataset index
# -----------------------------
def load_index():
    samples = []
    gloss_set = set()

    with open(INDEX_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = row["uid"]
            gloss = row["gloss"]
            samples.append((uid, gloss))
            gloss_set.add(gloss)

    gloss_list = sorted(list(gloss_set))
    gloss_to_id = {g: i for i, g in enumerate(gloss_list)}

    print("Total samples:", len(samples))
    print("Total gloss classes:", len(gloss_list))

    return samples, gloss_to_id


# -----------------------------
# Step 2: Train/Test split
# -----------------------------
def split_dataset(samples, test_ratio=0.2):
    random.shuffle(samples)

    split_idx = int(len(samples) * (1 - test_ratio))
    train_samples = samples[:split_idx]
    test_samples = samples[split_idx:]

    print("Train samples:", len(train_samples))
    print("Test samples :", len(test_samples))

    return train_samples, test_samples


# -----------------------------
# Step 3: Dataset class
# -----------------------------
class PoseGlossDataset(Dataset):
    def __init__(self, samples, gloss_to_id, training=True):
        self.samples = samples
        self.gloss_to_id = gloss_to_id
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        uid, gloss = self.samples[idx]
        label = self.gloss_to_id[gloss]

        path = os.path.join(KEYPOINT_DIR, f"{uid}.npz")
        data = np.load(path)

        pose = data["pose"]      # (64,33,3)
        lhand = data["lhand"]    # (64,21,3)
        rhand = data["rhand"]    # (64,21,3)
        face = data["face"]      # (64,53,3)

        # Reconstruct full tensor
        x = np.concatenate([pose, lhand, rhand, face], axis=1)  # (64,128,3)

        x = normalize_skeleton(x)

        # Apply augmentation ONLY during training
        if self.training:
            x = augment_sequence(x)

        x = x.reshape(64, -1)

        x = torch.tensor(x, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        return x, label


# -----------------------------
# Step 4: Build DataLoaders
# -----------------------------
def build_dataloaders():
    samples, gloss_to_id = load_index()
    train_samples, test_samples = split_dataset(samples, TEST_SPLIT)

    train_dataset = PoseGlossDataset(train_samples, gloss_to_id, training=True)
    test_dataset = PoseGlossDataset(test_samples, gloss_to_id, training=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    return train_loader, test_loader, len(gloss_to_id)


if __name__ == "__main__":
    train_loader, test_loader, num_classes = build_dataloaders()

    print("Number of classes:", num_classes)

    for x, y in train_loader:
        print("Batch X shape:", x.shape)
        print("Batch Y shape:", y.shape)
        break
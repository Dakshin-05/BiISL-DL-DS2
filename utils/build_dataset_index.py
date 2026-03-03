import os
import csv
import uuid

DATASET_ROOT = "Dataset"
OUTPUT_CSV = "dataset_index.csv"


def build_index():
    rows = []

    for gloss in sorted(os.listdir(DATASET_ROOT)):
        gloss_path = os.path.join(DATASET_ROOT, gloss)

        if not os.path.isdir(gloss_path):
            continue

        for fname in os.listdir(gloss_path):
            if fname.lower().endswith(".mov"):
                video_path = os.path.join(gloss_path, fname)

                uid = str(uuid.uuid4())

                rows.append({
                    "uid": uid,
                    "gloss": gloss,
                    "video_path": video_path
                })

    return rows


def save_csv(rows):
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["uid", "gloss", "video_path"]
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows = build_index()
    save_csv(rows)

    print(f"Saved {len(rows)} samples to {OUTPUT_CSV}")
# Pose‑to‑Gloss Recognition

This repository contains a small PyTorch pipeline for training a
sign‑language gloss recogniser from Mediapipe key‑points.

## Repository layout

```
.gitignore
best_model.pth
build_dataset.py
dataset_index.csv
demo_video.py
demo.py
model.py
temp.py
train.py
__pycache__/
Dataset/             # raw video files organised by gloss
keypoints/           # extracted npz key‑point sequences
models/              # saved checkpoints
utils/               # helper scripts (index builder, key‑point extractor)
```

## Requirements

Create a Python 3.x virtual environment and install the dependencies:

```sh
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows

pip install --upgrade pip
pip install torch torchvision      # or `torch==<version>` for your CUDA
pip install numpy opencv-python mediapipe tqdm scikit-learn matplotlib seaborn
```

Alternatively, if you prefer, create a `requirements.txt` with

```
torch
torchvision
numpy
opencv-python
mediapipe
tqdm
scikit-learn
matplotlib
seaborn
```

and run `pip install -r requirements.txt`.

> **GPU support:**  
> install a CUDA‑enabled build of `torch` as appropriate for your
> device; the code will automatically choose `"cuda"` if available.

## High‑level workflow

1. **(Optional) Build the index**  
   `utils/build_dataset_index.py` traverses the `Dataset/` tree and
   writes `dataset_index.csv` with a UUID, gloss label and video path.

   ```sh
   python utils/build_dataset_index.py
   ```

2. **Extract keypoints from videos**  
   The `utils/extract_keypoints_dataset.py` script reads
   `dataset_index.csv`, processes each `.MOV` file with Mediapipe and
   saves the result as `.npz` in the `keypoints/` directory.

   ```sh
   python utils/extract_keypoints_dataset.py
   ```

   (Make sure `KEYPOINT_DIR = "keypoints"` is writable.)

3. **Build dataloaders & train**  
   Training is orchestrated by `train.py`, which uses
   `build_dataset.build_dataloaders()` to load the key‑point data,
   constructs the `PoseToGloss` model defined in `model.py` and runs
   epochs with early stopping.  
   A checkpoint is saved to `models/pose2gloss.pt`.

   ```sh
   python train.py
   ```

   – adjust constants at the top of `train.py` (e.g. `EPOCHS`,
   `BATCH_SIZE`) as needed.

4. **Inference on single key‑point file**

   Use `demo.py` to load a saved checkpoint and run inference on an
   existing `.npz` file in `keypoints/`:

   ```sh
   python demo.py
   # edits in demo.py: point `data = np.load("keypoints/…")` at the file you want
   ```

5. **Inference from video**

   `demo_video.py` performs the same processing as the dataset
   extraction script on a single video and prints the predicted gloss
   and confidence. Edit the `VIDEO_PATH` constant, then:

   ```sh
   python demo_video.py
   ```

## Helper functions

- `build_dataset.normalize_skeleton` / `demo.normalize_skeleton`  
  translate & scale skeletons to shoulder‑centre normalization.

- `build_dataset.augment_sequence`  
  adds noise/masking during training.

- `build_dataset.pad_or_trim` / `demo_video.pad_or_trim`  
  ensures sequences have length 64.

## Notes

* `dataset_index.csv` is already included; if you re‑run
  `build_dataset_index.py` make sure you don’t overwrite existing UUIDs
  unless intended.
* The best model observed during training is also written to
  `best_model.pth` by some workflow (not shown in code).
* You can inspect `model.py` for the network architecture.

---

Feel free to add further usage examples or configuration details as the
project evolves.# Pose‑to‑Gloss Recognition

This repository contains a small PyTorch pipeline for training a
sign‑language gloss recogniser from Mediapipe key‑points.

## Repository layout

```
.gitignore
best_model.pth
build_dataset.py
dataset_index.csv
demo_video.py
demo.py
model.py
temp.py
train.py
__pycache__/
Dataset/             # raw video files organised by gloss
keypoints/           # extracted npz key‑point sequences
models/              # saved checkpoints
utils/               # helper scripts (index builder, key‑point extractor)
```

## Requirements

Create a Python 3.x virtual environment and install the dependencies:

```sh
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows

pip install --upgrade pip
pip install torch torchvision      # or `torch==<version>` for your CUDA
pip install numpy opencv-python mediapipe tqdm scikit-learn matplotlib seaborn
```

Alternatively, if you prefer, create a `requirements.txt` with

```
torch
torchvision
numpy
opencv-python
mediapipe
tqdm
scikit-learn
matplotlib
seaborn
```

and run `pip install -r requirements.txt`.

> **GPU support:**  
> install a CUDA‑enabled build of `torch` as appropriate for your
> device; the code will automatically choose `"cuda"` if available.

## High‑level workflow

1. **(Optional) Build the index**  
   `utils/build_dataset_index.py` traverses the `Dataset/` tree and
   writes `dataset_index.csv` with a UUID, gloss label and video path.

   ```sh
   python utils/build_dataset_index.py
   ```

2. **Extract keypoints from videos**  
   The `utils/extract_keypoints_dataset.py` script reads
   `dataset_index.csv`, processes each `.MOV` file with Mediapipe and
   saves the result as `.npz` in the `keypoints/` directory.

   ```sh
   python utils/extract_keypoints_dataset.py
   ```

   (Make sure `KEYPOINT_DIR = "keypoints"` is writable.)

3. **Build dataloaders & train**  
   Training is orchestrated by `train.py`, which uses
   `build_dataset.build_dataloaders()` to load the key‑point data,
   constructs the `PoseToGloss` model defined in `model.py` and runs
   epochs with early stopping.  
   A checkpoint is saved to `models/pose2gloss.pt`.

   ```sh
   python train.py
   ```

   – adjust constants at the top of `train.py` (e.g. `EPOCHS`,
   `BATCH_SIZE`) as needed.

4. **Inference on single key‑point file**

   Use `demo.py` to load a saved checkpoint and run inference on an
   existing `.npz` file in `keypoints/`:

   ```sh
   python demo.py
   # edits in demo.py: point `data = np.load("keypoints/…")` at the file you want
   ```

5. **Inference from video**

   `demo_video.py` performs the same processing as the dataset
   extraction script on a single video and prints the predicted gloss
   and confidence. Edit the `VIDEO_PATH` constant, then:

   ```sh
   python demo_video.py
   ```

## Helper functions

- `build_dataset.normalize_skeleton` / `demo.normalize_skeleton`  
  translate & scale skeletons to shoulder‑centre normalization.

- `build_dataset.augment_sequence`  
  adds noise/masking during training.

- `build_dataset.pad_or_trim` / `demo_video.pad_or_trim`  
  ensures sequences have length 64.

## Notes

* `dataset_index.csv` is already included; if you re‑run
  `build_dataset_index.py` make sure you don’t overwrite existing UUIDs
  unless intended.
* The best model observed during training is also written to
  `best_model.pth` by some workflow (not shown in code).
* You can inspect `model.py` for the network architecture.

---

Feel free to add further usage examples or configuration details as the
project evolves.
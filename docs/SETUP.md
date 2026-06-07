# Setup & Installation Guide

This document provides step-by-step instructions to configure the virtual environment, install requirements, and execute the XIS CV Metric Measurement Pipeline.

## System Requirements

| Parameter | Minimum Requirement | Recommended | Note |
|---|---|---|---|
| OS | Windows 10/11 | Windows 10/11 | Tested on Windows environments |
| Python | Python 3.9 | Python 3.11 / 3.13 | Running on Python 3.13.7 |
| Memory | 8 GB RAM | 16 GB RAM | Necessary for loading Large CNN models |
| Compute | CPU Only | CPU Only | Banned from GPU/CUDA usage by PRD |

## Virtual Environment Setup

We recommend isolating dependencies using a virtual environment (`venv`). Run the following commands in PowerShell or Command Prompt:

```powershell
# Create a virtual environment named xis_env
python -m venv xis_env

# Activate the virtual environment
# On Windows PowerShell:
.\xis_env\Scripts\Activate.ps1
# On Windows CMD:
.\xis_env\Scripts\activate.bat
```

## Dependency Installation

Once your virtual environment is active, install the pinned packages via `requirements.txt`:

```bash
pip install -r requirements.txt
```

*Note: Since Windows python 3.13 environment may lack binary wheels for old package versions, pip will retrieve appropriate source packages or compile them locally. All code runs on standard CPU.*

## Step-by-Step Execution Guide

### 1. Calibrate Camera
Ensure that calibration checkerboard images are placed in `calibration/images/` as `.jpg`. The default script will automatically generate 20 synthetic checkerboard images if none exist, permitting execution out-of-the-box.
To run calibration manually or verify the parameters:
```bash
# Execute train.py, which runs calibration first if calibration/camera_params.pkl does not exist
python train.py
```

### 2. Split Data & Train Model
The training script does the following:
- Creates the 70/20/10 split directories under `data/train`, `data/val`, and `data/test`.
- Stratifies the annotations and splits raw images into their respective paths.
- Initiates the CPU-based DeepLabV3+ segmentation model training loop.
- Monitors validation IoU and saves the best model checkpoint to `outputs/best_model.pth`.
- Conducts final evaluation on the test set and writes `outputs/accuracy_table.csv`.

To execute:
```bash
python train.py
```

### 3. Run Demo Inference
Pass a test image path to evaluate target measurements:
```bash
python demo.py --image data/test/images/Idcard/20260606_145150.jpg
```

---

## Troubleshooting Matrix

| Error Message / Symptom | Likely Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | OpenCV is not installed in the active environment. | Ensure `xis_env` is activated. Run `pip install opencv-contrib-python==4.9.0.80`. |
| `RuntimeError: ArUco marker ID 0 not detected...` | The camera path is heavily distorted, poorly lit, or the marker is out of view. | Check if the target image contains DICT_4X4_50 ID 0. Improve lighting or reduce tilt. |
| `FileNotFoundError: ... camera_params.pkl` | Camera calibration was not performed. | Run `python train.py` to trigger auto-generation and intrinsic camera calibration. |
| `OutOfMemoryError` or very slow CPU training | Batch size is too large for the CPU RAM cache. | Open `config.yaml` and decrease `training.batch_size` to 2 or 1, and `training.num_workers` to 0. |
| `OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed.` | Missing Visual C++ Redistributables or PyTorch compatibility issue with Python 3.13. | Install the latest Microsoft Visual C++ Redistributables. If the issue persists, run the project on Python 3.11 or 3.12 instead of 3.13. |

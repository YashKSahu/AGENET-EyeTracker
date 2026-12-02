# AGENet Webcam Eye Tracker

Move the mouse with your eyes using an ordinary webcam. Windows 10/11, 64-bit.

This repository contains the eye-tracking implementation of the CVPR 2021 Workshops paper [*Appearance-Based Gaze Estimation Using Attention and Difference Mechanism*](https://openaccess.thecvf.com/content/CVPR2021W/GAZE/html/D_Appearance-Based_Gaze_Estimation_Using_Attention_and_Difference_Mechanism_CVPRW_2021_paper.html).

## Source code

The C# application logic is in [`source/source_logic.cs`](source/source_logic.cs). It covers webcam capture and face tracking (OpenFace), gaze estimation with the AGENet model, the nine-point calibration, gaze-to-screen mapping, cursor control with dwell click, and session logging. The header of that file explains the flow in plain words.

> **Coming soon:** the complete build project (solution, XAML and everything needed to build and develop the app from source) will be added. For now, the prebuilt application is downloaded separately (see Setup) and only this logic file is provided as source.

## Setup

The repository holds the scripts and source only. The prebuilt application (about 800 MB: model weights, OpenFace models, DLLs) is hosted on Google Drive, so Git LFS is not needed.

**1. Clone the repository**

```bash
git clone https://github.com/YashKSahu/AGENET-EyeTracker.git
cd AGENET-EyeTracker
```

**2. Download the application files**

Download **`AGENet-app.zip`** from this Google Drive folder: <https://drive.google.com/drive/folders/1SbH47wvnuzf-oh-DgjzmEpMmZKfmlP2V?usp=drive_link>

**3. Extract it into the repository folder**

Extract so that the folder `app\` sits next to `Start.bat` and `settings.json`:

```
AGENET-EyeTracker\
  app\            <- from the zip
  source\
  Start.bat
  settings.json
  ...
```

## Dataset
 
**PARKS-Gaze** is an in-the-wild dataset for appearance-based gaze estimation: 300,961 face and eye images of 28 subjects, recorded indoors and outdoors with varied head poses, lighting and appearance, and meant for training and evaluating gaze estimation models (including their precision).
 
It is released separately: <https://github.com/lrdmurthy/PARKS-Gaze>. Access is by email request, for academic and research use only (CC BY-NC-SA 4.0); see that repository for the request template and dataset details.


## Start in 3 steps

**1. One-time setup**
Install **Python 3.7 (64-bit)** from <https://www.python.org/downloads/release/python-379/>
(*Windows x86-64 executable installer*), then double-click **`setup_python.bat`**
(downloads TensorFlow, about 600 MB, a few minutes).

**2. Edit `settings.json`** (Notepad is fine). Only these need changing:

| Setting | What to put |
|---|---|
| `WidthScreenMm`, `HeightScreenMm` | size of your screen's lit area in **millimetres** (ruler) |
| `CameraNumber` | `0` = built-in webcam, `1` = second camera, ... |

Also: Windows display scale **100 %**, and the screen you look at must be the **primary** display.

**3. Double-click `Start.bat`**

* Type a name, or press **Skip and Run**.
* Tick **Run calibration** to calibrate (always ticked on the very first run), untick to reuse the saved one.
* Calibrating: look at each of the 9 red dots (5 s each) and keep your head still.
* Then a translucent **red dot** follows your gaze. **Esc** quits and saves a log to `app\participants\`.

Calibrate again when the person, screen or camera changes.

## All settings (`settings.json`)

| Setting | Default | Meaning |
|---|---|---|
| `WidthScreenMm` / `HeightScreenMm` | 355 / 200 | screen size in mm |
| `CameraNumber` | 0 | webcam index |
| `CameraResolutionWidth` / `Height` | 1280 / 720 | camera capture size |
| `UseExistingModel` | false | `false`: the *Run calibration* box starts ticked; `true`: unticked |
| `CalibPointDurationMs` | 5000 | time each calibration dot is shown |
| `CalibCollectMarginMs` | 1000 | ignore the first/last N ms of each dot |
| `CalibGapMs` | 500 | pause between dots |
| `PolyDegree` | 1 | 1 = linear, 2 = quadratic mapping |
| `MouseMode` | `GazeMouse` | `GazeMouse` cursor follows eyes + dwell click; `GazeOnly` cursor moves only while **Space** is held; `Off` red dot only, mouse untouched |
| `DwellTimeMs` | 1200 | look at one spot this long to click |
| `DwellRadiusPx` | 150 | timer restarts if the gaze moves farther than this |
| `DwellRearmMs` | 0 | `0`: look away before the next click; `>0`: keep looking and click again after this many ms |
| `MouseSmoothWindow` | 5 | cursor smoothing (frames averaged) |
| `GazeDotSize` | 30 | red dot size in pixels |
| `SmoothingAlpha` | 0.2 | 0..1, lower = smoother, laggier dot |
| `GazeTimeoutMs` | 1000 | no face this long = gaze lost |
| `LiveLoopMs` | 30 | update interval (30 ≈ 30 per second) |
| `ShowGazeVector` | false | also open the "Gaze Vectors" window |

## Troubleshooting

* **"Python 3.7 was not found" / "TensorFlow is not installed"** - do step 1 again.
* **Nothing happens after Skip and Run for a minute** - the first start loads TensorFlow (about 30-60 s) and then needs your face in view of the camera. Close other apps using the webcam.
* **Dot is far off** - check the two screen sizes in `settings.json`, then recalibrate with your head still and your face well lit.
* **Mouse jumps around** - set `"MouseMode": "Off"`.

## Good to know

* `app\R_MSI_Rag.npy` / `app\T_MSI_Rag.npy` describe the camera-to-screen geometry of the original test laptop; on other computers accuracy depends more on calibration.
* Files created at run time (`calibration_model.json`, `calibration_map_*.png`, `participants\`) are in `app\`.
* Credits and licenses: see `NOTICE.md` and `licenses\`. The OpenFace parts are **academic / non-commercial only**.

## Citation
  
If you use this work, please cite:

```bibtex
@InProceedings{Murthy_2021_CVPR,
  author    = {Murthy, L R D and Biswas, Pradipta},
  title     = {Appearance-Based Gaze Estimation Using Attention and Difference Mechanism},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  month     = {June},
  year      = {2021}
}
```

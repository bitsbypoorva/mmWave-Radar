# Human Activity Recognition from mmWave Radar Point Clouds

Classifying five human activities (boxing, jumping jacks, jumping, squats, walking) from **real point clouds recorded by a TI mmWave radar**, using radar-signal features and classical ML.

The data comes from the public **RadHAR** dataset (Singh et al., *mmNets 2019*, UCLA NESL). I did **not** collect the radar data myself. This repo contains my own parsing, feature-extraction and evaluation code, plus a small radar-signal-processing simulation that I built to understand how such point clouds are produced (see `simulation/`).

![real data](images/real_pointcloud_velocity.png)

*Real radar data: 2 s of detected points per activity. Top: front view, coloured by radial (Doppler) velocity. Bottom: radial velocity over time. The radar reports Doppler in discrete bins, which is why velocities cluster near 0, ±0.6 and ±1.2 m/s.*

## Pipeline
1. **Parse** the raw ROS text dumps (`src/parse_radhar.py`): 200 recordings, 3.6 M points, 30 fps. Parsed durations match the dataset's published 71.5 min train / 21.4 min test.
2. **Window**: 2 s windows (60 frames) with a 10-frame stride, giving 12,150 train and 3,565 test windows.
3. **Frame features** (`src/features.py`): point count, position mean/spread (x, y, z), radial-velocity mean/std/max, intensity.
4. **Window features**: statistics of each frame-level series (mean, std, min, max, frame-to-frame change) plus **FFT features** (dominant frequency and its energy fraction) that capture how periodic the motion is, e.g. squats and jumping jacks. 82 features in total.
5. **Classify** with SVM, Random Forest and Gradient Boosting, evaluated two ways (below).

## Results
The official split keeps train and test **recordings** separate, so overlapping windows cannot leak between them.

| Model | Official test split | Train set, whole recordings held out (5-fold) |
|---|---|---|
| SVM (RBF) | 95.8% | 85.0% |
| **Random Forest** (headline, chosen by the CV column) | **96.5%** | **86.7%** |
| Gradient Boosting | 97.0% | 86.5% |

Random Forest on the test set: precision 0.94 to 1.00 and recall 0.88 to 1.00 per class. The weakest class is **jump** (recall 0.88): of 734 jump windows, 44 were predicted as jumping jacks and 35 as walking.

![confusion](images/confusion_matrix.png)

### What I checked, and what I found
- **The two numbers differ for a reason.** When whole recordings are held out of training, accuracy falls to about 87% (with large variation: 7 of 142 recordings score below 70%, one squats recording scores 0%). The official test split is likely easier because its recordings probably come from the same people and setup as training; the dataset does not expose subject IDs, so I cannot verify this. Treat ~87% as the more conservative estimate of how this would generalise.
- **Shortcut check.** Absolute position (x, y) and mean intensity describe *where* someone stands, not *how* they move. Removing them (63 features left) leaves held-out-recording accuracy unchanged (86.8%) and costs about 1 point on the test split (95.7%), so the model is mostly using motion features, not position.
- **No test-set selection.** The headline model was chosen by cross-validation on the training set only.
- **Context.** The RadHAR authors report about 90% (Bi-LSTM) and about 92% (time-distributed CNN + Bi-LSTM) on the same train/test partition, per their README. My results are not a like-for-like comparison, because they use deep models on voxelised input and I use hand-crafted features, but they show that careful features can be competitive.

Most informative features: spread of radial velocity (`v_std_*`, `v_abs_max_*`) and periodicity of the body position (`x_mean_domfreq`). See `images/feature_importance.png` and `images/periodicity.png`.

## Reproduce
```
./run_all.sh        # downloads RadHAR (~1 GB), parses, trains, evaluates, plots
```
or step by step: see `run_all.sh`.

## Limitations
- Evaluation uses the official split of one dataset; no cross-subject or cross-environment test is possible without subject metadata.
- Point clouds are sparse (about 21 points per frame), so fine motion like arm vs. leg movement is hard to separate.
- I did not train deep sequence models (LSTM / CNN-LSTM). That is the natural next step, along with real-time inference on an edge device.

## `simulation/`
A from-scratch simulation of a 77 GHz FMCW radar: range FFT, Doppler FFT, micro-Doppler spectrograms, CA-CFAR detection and angle estimation, which produce a point cloud like the one in the real data. It uses synthetic signals only and exists to demonstrate the signal chain behind the dataset. See `simulation/README.md`.

## Credits
Dataset and paper: A. D. Singh, S. S. Sandha, L. Garcia, M. Srivastava, *RadHAR: Human Activity Recognition from Point Clouds Generated through a Millimeter-wave Radar*, ACM mmNets 2019. https://github.com/nesl/RadHAR (BSD 3-Clause). The dataset is not redistributed here.

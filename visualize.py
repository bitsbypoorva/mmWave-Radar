"""Plots of real RadHAR data: 2-second point-cloud views and radial velocity over time, per activity."""
import glob
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from features import CLASSES, WIN

ROOT = Path(__file__).resolve().parent.parent
fig, ax = plt.subplots(2, 5, figsize=(17, 6.2))
for j, c in enumerate(CLASSES):
    path = sorted(glob.glob(str(ROOT / f"data_cache/Test/{c}/*.npy")))[0]
    a = np.load(path)
    f0 = 300                                          # start 10 s into the recording
    w = a[(a[:, 0] > f0) & (a[:, 0] <= f0 + WIN)]
    t = w[:, 1] - w[:, 1].min()
    sc = ax[0, j].scatter(w[:, 3], w[:, 4], c=w[:, 5], cmap="coolwarm", vmin=-1.2, vmax=1.2, s=9)
    ax[0, j].set_title(c, fontsize=13); ax[0, j].set_xlabel("y: left/right (m)"); ax[0, j].set_xlim(-1.5, 1.5); ax[0, j].set_ylim(-1.5, 1.5)
    ax[1, j].scatter(t, w[:, 5], c=w[:, 4], cmap="viridis", s=8)
    ax[1, j].set_xlabel("time (s)"); ax[1, j].set_ylim(-1.3, 1.3); ax[1, j].grid(alpha=.3)
ax[0, 0].set_ylabel("z: height (m)"); ax[1, 0].set_ylabel("radial velocity (m/s)")
fig.suptitle("Real TI mmWave radar data (RadHAR): 2 s of points per activity. Top: front view coloured by radial velocity. Bottom: radial velocity over time, coloured by height", y=1.0)
fig.colorbar(sc, ax=ax[0, :].tolist(), label="radial velocity (m/s)", fraction=0.015, pad=0.01)
fig.subplots_adjust(hspace=0.45)
plt.savefig(ROOT / "images/real_pointcloud_velocity.png", dpi=120, bbox_inches="tight")

# frame-level periodicity: height spread over time + spectrum
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
from features import frame_features, spectral, FRAME_FEATS, FPS
for c in ["squats", "jack", "walk"]:
    a = np.load(sorted(glob.glob(str(ROOT / f"data_cache/Test/{c}/*.npy")))[0])
    F = frame_features(a)[300:300 + 150]
    s = F[:, FRAME_FEATS.index("z_mean")]
    ax[0].plot(np.arange(len(s)) / FPS, s, label=c)
    sp = np.abs(np.fft.rfft((s - s.mean()) * np.hanning(len(s)))) ** 2
    ax[1].plot(np.fft.rfftfreq(len(s), 1 / FPS)[1:], sp[1:], label=c)
ax[0].set_title("Mean point height over time"); ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("z mean (m)"); ax[0].legend()
ax[1].set_title("Its spectrum (FFT)"); ax[1].set_xlabel("frequency (Hz)"); ax[1].set_xlim(0, 5); ax[1].legend()
ax[2].axis("off")
plt.tight_layout(); plt.savefig(ROOT / "images/periodicity.png", dpi=120)

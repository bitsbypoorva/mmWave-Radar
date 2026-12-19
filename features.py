"""Windowed feature extraction from radar point-cloud recordings.

A recording is split into 2 s windows (60 frames @ 30 fps) with a 10-frame stride.
Each frame is summarised with point-cloud statistics (position spread, radial velocity,
intensity), and each window is summarised with statistics of those frame-level series plus
spectral (FFT) features that capture how periodic the motion is (e.g. jumping jacks, squats).
"""
import glob, os
import numpy as np

CLASSES = ["boxing", "jack", "jump", "squats", "walk"]
WIN, STRIDE, FPS = 60, 10, 30.0

FRAME_FEATS = ["n_pts", "x_mean", "y_mean", "z_mean", "x_std", "y_std", "z_std",
               "z_max", "z_min", "v_mean", "v_abs_mean", "v_std", "v_abs_max", "int_mean"]


def frame_features(a):
    """a: (N, 7) [frame, t, x, y, z, velocity, intensity] -> (n_frames, len(FRAME_FEATS))"""
    f = a[:, 0].astype(int) - 1
    nf = f.max() + 1
    cnt = np.bincount(f, minlength=nf).astype(float)
    safe = np.maximum(cnt, 1)

    def mean(v): return np.bincount(f, weights=v, minlength=nf) / safe

    def std(v): return np.sqrt(np.maximum(mean(v * v) - mean(v) ** 2, 0))

    x, y, z, v, i = a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    zmax = np.full(nf, -np.inf); np.maximum.at(zmax, f, z)
    zmin = np.full(nf, np.inf); np.minimum.at(zmin, f, z)
    vmax = np.zeros(nf); np.maximum.at(vmax, f, np.abs(v))
    return np.column_stack([cnt, mean(x), mean(y), mean(z), std(x), std(y), std(z), zmax, zmin,
                            mean(v), mean(np.abs(v)), std(v), vmax, mean(i)])


def spectral(sig):
    """Dominant frequency (Hz) and fraction of energy in it, ignoring DC."""
    s = sig - sig.mean()
    sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    fr = np.fft.rfftfreq(len(s), 1 / FPS)
    sp[0] = 0
    k = np.argmax(sp)
    return fr[k], sp[k] / (sp.sum() + 1e-12)


def window_features(F):
    """F: (WIN, n_frame_feats) -> 1D feature vector."""
    out = [F.mean(0), F.std(0), F.min(0), F.max(0), np.abs(np.diff(F, axis=0)).mean(0)]
    names = ([f"{n}_mean" for n in FRAME_FEATS] + [f"{n}_std" for n in FRAME_FEATS] +
             [f"{n}_min" for n in FRAME_FEATS] + [f"{n}_max" for n in FRAME_FEATS] +
             [f"{n}_absdiff" for n in FRAME_FEATS])
    extra = []
    for n in ["z_mean", "y_mean", "x_mean", "v_abs_mean", "z_std", "n_pts"]:
        fq, frac = spectral(F[:, FRAME_FEATS.index(n)])
        extra += [fq, frac]; names += [f"{n}_domfreq", f"{n}_domfrac"]
    return np.concatenate(out + [np.array(extra)]), names


def build_split(cache_dir, split):
    X, y, groups = [], [], []
    names = None
    for ci, c in enumerate(CLASSES):
        for fi, path in enumerate(sorted(glob.glob(os.path.join(cache_dir, split, c, "*.npy")))):
            F = frame_features(np.load(path))
            for s in range(0, len(F) - WIN + 1, STRIDE):
                v, names = window_features(F[s:s + WIN])
                X.append(v); y.append(ci); groups.append(f"{c}/{os.path.basename(path)}")
    return np.array(X), np.array(y), np.array(groups), names

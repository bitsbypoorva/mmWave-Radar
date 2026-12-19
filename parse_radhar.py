"""Parse the RadHAR raw ROS text dumps (TI mmWave point clouds) into compact numpy arrays.

Usage: python src/parse_radhar.py /path/to/RadHAR/Data data_cache/
Writes one .npz per recording with columns: frame, t, x, y, z, velocity, intensity.
"""
import sys, os, glob
import numpy as np
from multiprocessing import Pool

CLASSES = ["boxing", "jack", "jump", "squats", "walk"]
FIELDS = {"secs:": 0, "nsecs:": 1, "point_id:": 2, "x:": 3, "y:": 4, "z:": 5,
          "velocity:": 6, "intensity:": 7}


def parse_file(path):
    rows, cur = [], [0.0] * 8
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s == "---":
                rows.append(cur); cur = [0.0] * 8
                continue
            k, _, v = s.partition(" ")
            i = FIELDS.get(k)
            if i is not None:
                cur[i] = float(v)
    a = np.array(rows, dtype=np.float64)
    if a.size == 0:
        return None
    t = a[:, 0] + a[:, 1] * 1e-9
    frame = np.cumsum(a[:, 2] == 0)          # every radar frame restarts at point_id 0
    return np.column_stack([frame, t, a[:, 3:8]]).astype(np.float64)


def work(args):
    path, out = args
    arr = parse_file(path)
    if arr is not None:
        np.save(out, arr)
    return path, None if arr is None else arr.shape


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    jobs = []
    for split in ["Train", "Test"]:
        for c in CLASSES:
            os.makedirs(os.path.join(dst, split, c), exist_ok=True)
            for p in sorted(glob.glob(os.path.join(src, split, c, "*.txt"))):
                jobs.append((p, os.path.join(dst, split, c, os.path.basename(p)[:-4] + ".npy")))
    with Pool() as pool:
        for p, shp in pool.imap_unordered(work, jobs):
            print(os.path.relpath(p, src), shp)

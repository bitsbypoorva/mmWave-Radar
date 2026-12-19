"""Ablation: does the model rely on features that describe WHERE the person stands / how strongly
they reflect (absolute x, y position and mean intensity) rather than HOW they move?"""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score
from features import build_split

ROOT = Path(__file__).resolve().parent.parent
Xtr, ytr, gtr, names = build_split(str(ROOT / "data_cache"), "Train")
Xte, yte, _, _ = build_split(str(ROOT / "data_cache"), "Test")

position_like = lambda n: n.startswith(("x_mean", "y_mean", "int_mean"))
sets = {
    "all 82 features": np.ones(len(names), bool),
    "without absolute position / intensity": np.array([not position_like(n) for n in names]),
}
out = {}
for label, mask in sets.items():
    m = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    oof = cross_val_predict(m, Xtr[:, mask], ytr, groups=gtr, cv=GroupKFold(5))
    m.fit(Xtr[:, mask], ytr)
    out[label] = dict(n_features=int(mask.sum()), recording_heldout_cv_acc=float(accuracy_score(ytr, oof)),
                      official_test_acc=float(accuracy_score(yte, m.predict(Xte[:, mask]))))
    print(f"{label:42s} n={mask.sum():3d}  CV {out[label]['recording_heldout_cv_acc']:.3f}  TEST {out[label]['official_test_acc']:.3f}")
json.dump(out, open(ROOT / "results/ablation.json", "w"), indent=2)

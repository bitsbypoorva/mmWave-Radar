"""Train and evaluate classifiers on RadHAR using the dataset's official Train/Test split."""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True); (ROOT / "images").mkdir(exist_ok=True)
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from features import build_split, CLASSES

cache = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data_cache")
t0 = time.time()
Xtr, ytr, gtr, names = build_split(cache, "Train")
Xte, yte, gte, _ = build_split(cache, "Test")
print(f"Train windows: {Xtr.shape}  Test windows: {Xte.shape}  features: {len(names)}  ({time.time()-t0:.0f}s)")
print("Train class counts:", dict(zip(CLASSES, np.bincount(ytr))))
print("Test  class counts:", dict(zip(CLASSES, np.bincount(yte))))

models = {
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0),
}
res, fitted = {}, {}
for name, m in models.items():
    oof = cross_val_predict(m, Xtr, ytr, groups=gtr, cv=GroupKFold(5))      # whole recordings held out
    cv_acc = accuracy_score(ytr, oof)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    acc = accuracy_score(yte, pred)
    res[name] = dict(recording_heldout_cv_acc=float(cv_acc), official_test_acc=float(acc))
    fitted[name] = (m, pred, oof)
    print(f"{name:22s} recording-held-out CV (train) {cv_acc:.3f}   official TEST {acc:.3f}")

# headline model is chosen by recording-held-out CV on the TRAIN set only (never by test accuracy)
best = max(res, key=lambda k: res[k]["recording_heldout_cv_acc"])
m, pred, oof = fitted[best]
print("\nHeadline model (selected by CV on train):", best)
print(classification_report(yte, pred, target_names=CLASSES, digits=3))
res["_headline_model"] = best
json.dump(res, open(ROOT / "results/metrics.json", "w"), indent=2)
open(ROOT / "results/classification_report.txt", "w").write(f"Model: {best}\n" + classification_report(yte, pred, target_names=CLASSES, digits=3))

# per-recording accuracy under held-out-recording CV (where does generalisation fail?)
per = {}
for g in np.unique(gtr):
    k = gtr == g
    per[g] = float((oof[k] == ytr[k]).mean())
worst = sorted(per.items(), key=lambda kv: kv[1])[:8]
print("Worst recordings under held-out CV:", [(g, round(a, 2)) for g, a in worst])
print("Recordings with CV acc < 0.7:", sum(a < 0.7 for a in per.values()), "of", len(per))
json.dump(per, open(ROOT / "results/per_recording_cv_acc.json", "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=CLASSES, cmap="Blues", xticks_rotation=30, ax=ax[0], colorbar=False)
ax[0].set_title(f"Official test set ({best})")
ConfusionMatrixDisplay.from_predictions(ytr, oof, display_labels=CLASSES, cmap="Oranges", xticks_rotation=30, ax=ax[1], colorbar=False)
ax[1].set_title("Train set, whole recordings held out (5-fold)")
plt.tight_layout(); plt.savefig(ROOT / "images/confusion_matrix.png", dpi=130); plt.close()

rf = fitted["Random Forest"][0]
imp = rf.feature_importances_; idx = np.argsort(imp)[::-1][:15]
plt.figure(figsize=(7, 4.5)); plt.barh([names[i] for i in idx][::-1], imp[idx][::-1], color="#3b6fb6")
plt.xlabel("Random Forest importance"); plt.title("Top 15 features"); plt.tight_layout()
plt.savefig(ROOT / "images/feature_importance.png", dpi=130)
print("Top features:", [names[i] for i in idx[:8]])

import numpy as np
import joblib
from pathlib import Path

BASE     = Path(r"C:\Users\kiunf\Downloads")
TEST_DIR = BASE / "Test Data_preprocessed"

clf        = joblib.load(BASE / "clf_model.joblib")
vectorizer = joblib.load(BASE / "clf_vectorizer.joblib")

PT_THRESH  = 0.65
G0_THRESH  = 0.35

def label(p):
    if p >= PT_THRESH:   return "Petersburg"
    elif p <= G0_THRESH: return "General"
    else:                return "불확실"

files  = sorted(TEST_DIR.glob("*.txt"))
texts  = [fp.read_text(encoding="utf-8").strip() for fp in files]
X      = vectorizer.transform(texts)
probas = clf.predict_proba(X)

results = [(fp, probas[i][1]) for i, fp in enumerate(files)]
results.sort(key=lambda x: x[1], reverse=True)

pt  = [(f, p) for f, p in results if p >= PT_THRESH]
unc = [(f, p) for f, p in results if G0_THRESH < p < PT_THRESH]
g0  = [(f, p) for f, p in results if p <= G0_THRESH]

out = BASE / "판정결과.txt"
with open(out, "w", encoding="utf-8") as f:
    f.write(f"판정 기준: PT확률 ≥ {PT_THRESH} → Petersburg  |  ≤ {G0_THRESH} → General  |  그 외 → 불확실\n")
    f.write(f"총 {len(results)}개 텍스트\n\n")

    f.write(f"{'='*65}\n")
    f.write(f"[Petersburg]  {len(pt)}개  (PT확률 ≥ 0.65)\n")
    f.write(f"{'='*65}\n")
    for fp, p in pt:
        f.write(f"  {fp.stem:<52}  {p:.3f}\n")

    f.write(f"\n{'='*65}\n")
    f.write(f"[불확실]  {len(unc)}개  (0.35 < PT확률 < 0.65)\n")
    f.write(f"{'='*65}\n")
    for fp, p in unc:
        f.write(f"  {fp.stem:<52}  {p:.3f}\n")

    f.write(f"\n{'='*65}\n")
    f.write(f"[General]  {len(g0)}개  (PT확률 ≤ 0.35)\n")
    f.write(f"{'='*65}\n")
    for fp, p in g0:
        f.write(f"  {fp.stem:<52}  {p:.3f}\n")

print("저장 완료: 판정결과.txt")

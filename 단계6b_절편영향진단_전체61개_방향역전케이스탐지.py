import numpy as np
import joblib
from pathlib import Path
from scipy.special import expit

BASE     = Path(r"C:\Users\kiunf\Downloads")
TEST_DIR = BASE / "Test Data_preprocessed"

clf        = joblib.load(BASE / "clf_model.joblib")
vectorizer = joblib.load(BASE / "clf_vectorizer.joblib")

coefs     = clf.coef_[0]
intercept = clf.intercept_[0]

PT_THRESH = 0.65
G0_THRESH = 0.35

files = sorted(TEST_DIR.glob("*.txt"))
rows  = []

for fp in files:
    text  = fp.read_text(encoding="utf-8").strip()
    X     = vectorizer.transform([text])
    x_arr = X.toarray()[0]
    contrib = x_arr * coefs

    pt_sum  = float(contrib[contrib > 0].sum())
    g0_sum  = float(contrib[contrib < 0].sum())
    dot     = pt_sum + g0_sum
    total   = dot + intercept
    prob    = float(expit(total))
    prob_no_intercept = float(expit(dot))

    if prob >= PT_THRESH:
        cat = "Petersburg"
    elif prob <= G0_THRESH:
        cat = "General"
    else:
        cat = "불확실"

    rows.append({
        "name": fp.stem,
        "prob": prob,
        "prob_no_b": prob_no_intercept,
        "dot": dot,
        "intercept": intercept,
        "pt_sum": pt_sum,
        "g0_sum": g0_sum,
        "cat": cat,
    })

rows.sort(key=lambda r: r["prob"], reverse=True)

out = BASE / "진단결과.txt"
with open(out, "w", encoding="utf-8") as f:
    f.write(f"절편(intercept) = {intercept:+.4f}\n")
    f.write(f"판정: 절편 포함 확률 vs 절편 제외 확률 비교\n\n")
    f.write(f"{'파일명':<50} {'판정':^8} {'확률(절편포함)':>14} {'확률(절편제외)':>14} {'피처합':>8}  비고\n")
    f.write("-" * 115 + "\n")

    for r in rows:
        diff = r["prob"] - r["prob_no_b"]
        # 절편 영향이 클 경우: 절편 제외시 확률이 크게 달라지고, 특히 방향이 바뀌는 경우
        flip = (r["prob"] >= 0.5) != (r["prob_no_b"] >= 0.5)
        note = "★ 절편으로 방향 역전" if flip else ""
        f.write(f"  {r['name']:<49} {r['cat']:^8} {r['prob']:>14.3f} {r['prob_no_b']:>14.3f} {r['dot']:>8.3f}  {note}\n")

    # 역전 케이스만 따로
    flipped = [r for r in rows if (r["prob"] >= 0.5) != (r["prob_no_b"] >= 0.5)]
    f.write(f"\n\n{'='*70}\n")
    f.write(f"절편으로 인해 판정 방향이 역전된 텍스트: {len(flipped)}개\n")
    f.write(f"{'='*70}\n")
    for r in flipped:
        true_dir = "General이어야 함" if r["prob_no_b"] < 0.5 else "Petersburg이어야 함"
        f.write(f"  {r['name']}\n")
        f.write(f"    절편 포함 확률: {r['prob']:.3f} ({r['cat']}) | 절편 제외 확률: {r['prob_no_b']:.3f} → {true_dir}\n")
        f.write(f"    PT 기여 합: {r['pt_sum']:+.4f}  |  일반 기여 합: {r['g0_sum']:+.4f}  |  피처 합계: {r['dot']:+.4f}\n\n")

print(f"저장 완료: 진단결과.txt  (역전 케이스: {len(flipped)}개)")

"""
predict_and_explain-woDos.py
woDos 모델로 테스트 61개 판별 + 판정근거 + 절편진단
방법A(balanced) / 방법B(비가중) / 방법C(피처기반순위)
"""

import numpy as np
import joblib
from pathlib import Path
from scipy.special import expit

BASE     = Path(r"C:\Users\kiunf\Downloads")
OUT_DIR  = BASE / "분류기재학습-woDos"
TEST_DIR = BASE / "Test Data_preprocessed"

clf_A     = joblib.load(OUT_DIR / "clf_model-woDos-balanced.joblib")
clf_B     = joblib.load(OUT_DIR / "clf_model-woDos-unweighted.joblib")
vec       = joblib.load(OUT_DIR / "clf_vectorizer-woDos.joblib")

feat_names  = vec.get_feature_names_out()
coefs_A     = clf_A.coef_[0]
coefs_B     = clf_B.coef_[0]
intercept_A = float(clf_A.intercept_[0])
intercept_B = float(clf_B.intercept_[0])

PT_TH = 0.65; G0_TH = 0.35
def cat(p):
    return "Petersburg" if p >= PT_TH else ("General" if p <= G0_TH else "불확실")

test_files = sorted(TEST_DIR.glob("*.txt"))
test_texts = [fp.read_text(encoding="utf-8").strip() for fp in test_files]
X_test     = vec.transform(test_texts)

# ── 각 문서별 계산 ────────────────────────────────────────────
rows = []
for i, fp in enumerate(test_files):
    x_arr = X_test.toarray()[i]

    for coefs, intercept, method in [
        (coefs_A, intercept_A, "A"),
        (coefs_B, intercept_B, "B"),
    ]:
        contrib  = x_arr * coefs
        pt_sum   = float(contrib[contrib > 0].sum())
        g0_sum   = float(contrib[contrib < 0].sum())
        dot      = pt_sum + g0_sum
        prob     = float(expit(dot + intercept))
        prob_feat = float(expit(dot))
        rows.append({
            "name": fp.stem, "method": method,
            "prob": prob, "prob_feat": prob_feat,
            "pt_sum": pt_sum, "g0_sum": g0_sum, "dot": dot,
            "intercept": intercept, "x_arr": x_arr, "contrib": contrib,
        })

# ════════════════════════════════════════════════════════════════
# 1. 판정결과-woDos.txt  (A·B·C 세 방법 나란히)
# ════════════════════════════════════════════════════════════════
rows_A = {r["name"]: r for r in rows if r["method"] == "A"}
rows_B = {r["name"]: r for r in rows if r["method"] == "B"}

names_sorted_A = sorted(rows_A.keys(), key=lambda n: rows_A[n]["prob"], reverse=True)

with open(OUT_DIR / "판정결과-woDos.txt", "w", encoding="utf-8") as f:
    f.write("woDos 모델 테스트 61개 판정 결과\n")
    f.write(f"방법A 절편: {intercept_A:+.4f}  |  방법B 절편: {intercept_B:+.4f}\n")
    f.write(f"임계값: ≥{PT_TH} Petersburg | ≤{G0_TH} General | 그 외 불확실\n\n")

    for method_label, method_key, key_rows in [
        ("방법A balanced", "A", rows_A),
        ("방법B 비가중",   "B", rows_B),
    ]:
        ordered = sorted(key_rows.values(), key=lambda r: r["prob"], reverse=True)
        f.write(f"{'='*65}\n[{method_label}] 절편={key_rows[list(key_rows.keys())[0]]['intercept']:+.4f}\n{'='*65}\n")
        for label, fn in [
            (f"Petersburg (≥{PT_TH})", lambda r: r["prob"] >= PT_TH),
            ("불확실",                   lambda r: G0_TH < r["prob"] < PT_TH),
            (f"General (≤{G0_TH})",     lambda r: r["prob"] <= G0_TH),
        ]:
            subset = [r for r in ordered if fn(r)]
            f.write(f"  [{label}] {len(subset)}개\n")
            f.write(f"  {'파일명':<50} {'확률':>6}  {'절편제외':>8}  역전?\n")
            f.write(f"  {'-'*72}\n")
            for r in subset:
                flip = "★" if (r["prob"] >= 0.5) != (r["prob_feat"] >= 0.5) else " "
                f.write(f"  {flip} {r['name']:<49} {r['prob']:>6.3f}  {r['prob_feat']:>8.3f}\n")
            f.write("\n")

    # 방법C: 피처 기반 순위 (방법A 모델, 절편 제거)
    feat_order = sorted(rows_A.values(), key=lambda r: r["prob_feat"], reverse=True)
    thresh_pt = np.percentile([r["prob_feat"] for r in feat_order], 75)
    thresh_g0 = np.percentile([r["prob_feat"] for r in feat_order], 25)
    f.write(f"{'='*65}\n[방법C 피처기반순위] 절편 완전 제거 (woDos balanced 모델 계수 사용)\n{'='*65}\n")
    f.write(f"  상위25% 기준값: {thresh_pt:.3f}  |  하위25% 기준값: {thresh_g0:.3f}\n\n")
    f.write(f"  {'#':>3}  {'파일명':<52} {'피처확률':>8}  {'PT기여':>8}  {'일반기여':>9}\n")
    f.write(f"  {'-'*88}\n")
    for rank, r in enumerate(feat_order, 1):
        if r["prob_feat"] >= thresh_pt:     mark = "▲PT"
        elif r["prob_feat"] <= thresh_g0:   mark = "▼일반"
        else:                               mark = "   "
        f.write(f"  {rank:3d}. {r['name']:<52} {r['prob_feat']:>8.3f}  {r['pt_sum']:>+8.3f}  {r['g0_sum']:>+9.3f}  {mark}\n")

# ════════════════════════════════════════════════════════════════
# 2. 판정근거-woDos.txt  (방법A·B 각 61개, 특징어 기여도 상위 100)
# ════════════════════════════════════════════════════════════════
with open(OUT_DIR / "판정근거-woDos.txt", "w", encoding="utf-8") as f:
    for method_label, method_key, coefs in [
        ("방법A balanced", "A", coefs_A),
        ("방법B 비가중",   "B", coefs_B),
    ]:
        f.write(f"\n\n{'#'*70}\n{method_label} 판정근거 (특징어 기여도 상위 100개)\n{'#'*70}\n")
        method_rows = sorted([r for r in rows if r["method"] == method_key],
                              key=lambda r: r["prob"], reverse=True)
        for r in method_rows:
            contrib = r["contrib"]
            present = np.where(r["x_arr"] > 0)[0]
            top100  = present[np.argsort(np.abs(contrib[present]))[::-1]][:100]

            f.write(f"\n{'='*65}\n")
            f.write(f"파일: {r['name']}\n")
            f.write(f"판정: {cat(r['prob'])}  확률={r['prob']:.3f}  |  절편제외={r['prob_feat']:.3f}\n")
            flip = "★ 절편으로 방향 역전" if (r["prob"] >= 0.5) != (r["prob_feat"] >= 0.5) else ""
            if flip: f.write(f"{flip}\n")
            f.write(f"PT기여합: {r['pt_sum']:+.4f}  |  일반기여합: {r['g0_sum']:+.4f}\n")
            f.write(f"  {'단어/구':<33} {'기여도':>9}  방향\n")
            f.write("-" * 50 + "\n")
            for i in top100:
                d = "→ PT" if contrib[i] > 0 else "→ 일반"
                f.write(f"  {feat_names[i]:<31} {contrib[i]:>+9.4f}  {d}\n")

# ════════════════════════════════════════════════════════════════
# 3. 절편진단-woDos.txt  (방법A 기준 역전 케이스)
# ════════════════════════════════════════════════════════════════
with open(OUT_DIR / "절편진단-woDos.txt", "w", encoding="utf-8") as f:
    f.write(f"woDos 모델 절편 영향 진단 (방법A balanced, 절편={intercept_A:+.4f})\n\n")
    f.write(f"  {'파일명':<50} {'판정':^8} {'확률':>6}  {'절편제외':>8}  비고\n")
    f.write("-" * 85 + "\n")
    for r in sorted(rows_A.values(), key=lambda r: r["prob"], reverse=True):
        flip = "★ 역전" if (r["prob"] >= 0.5) != (r["prob_feat"] >= 0.5) else ""
        f.write(f"  {r['name']:<50} {cat(r['prob']):^8} {r['prob']:>6.3f}  {r['prob_feat']:>8.3f}  {flip}\n")

    flipped = [r for r in rows_A.values() if (r["prob"] >= 0.5) != (r["prob_feat"] >= 0.5)]
    f.write(f"\n역전 케이스 총 {len(flipped)}개\n")

print("저장 완료:", OUT_DIR)
print("  판정결과-woDos.txt")
print("  판정근거-woDos.txt")
print("  절편진단-woDos.txt")

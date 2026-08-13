"""
reanalyze.py
1번: class_weight 없이 재학습
3번: 절편 제외 피처 기여 합계 기반 순위
결과는 재분석결과/ 폴더에 저장
"""

import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib
from scipy.special import expit

BASE       = Path(r"C:\Users\kiunf\Downloads")
OUT_DIR    = BASE / "재분석결과"
PT_DIR     = BASE / "Petersburg_preprocessed"
G0_DIR     = BASE / "general0_preprocessed"
TEST_DIR   = BASE / "Test Data_preprocessed"

OUT_DIR.mkdir(exist_ok=True)

# ── 학습 데이터 로딩 ──────────────────────────────────────────
def load_corpus(folder, label):
    texts, labels = [], []
    for fp in sorted(folder.glob("*.txt")):
        t = fp.read_text(encoding="utf-8").strip()
        if t:
            texts.append(t); labels.append(label)
    return texts, labels

pt_texts,  pt_labels  = load_corpus(PT_DIR, 1)
g0_texts,  g0_labels  = load_corpus(G0_DIR, 0)
train_texts = pt_texts + g0_texts
train_labels = np.array(pt_labels + g0_labels)

# 테스트 데이터
test_files = sorted(TEST_DIR.glob("*.txt"))
test_texts = [fp.read_text(encoding="utf-8").strip() for fp in test_files]

print(f"학습: PT {len(pt_texts)}개, G0 {len(g0_texts)}개")
print(f"테스트: {len(test_files)}개\n")

# ════════════════════════════════════════════════════════════════
# 1번: class_weight 없이 재학습
# ════════════════════════════════════════════════════════════════
print("=== 1번: 비가중 재학습 ===")
vec_uw = TfidfVectorizer(
    ngram_range=(1, 2), min_df=3, max_df=0.95,
    sublinear_tf=True, max_features=50000,
)
X_train = vec_uw.fit_transform(train_texts)

clf_uw = LogisticRegression(
    C=1.0, max_iter=1000, solver='lbfgs', random_state=42
    # class_weight 없음
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_res = cross_validate(clf_uw, X_train, train_labels, cv=cv,
                        scoring=['accuracy','f1','precision','recall'])
clf_uw.fit(X_train, train_labels)

intercept_uw = clf_uw.intercept_[0]
print(f"절편: {intercept_uw:+.4f}  (기존: +2.3480)")
for m in ['accuracy','f1','precision','recall']:
    s = cv_res[f'test_{m}']
    print(f"  {m:10s}: {s.mean():.4f} ± {s.std():.4f}")

joblib.dump(clf_uw, OUT_DIR / "clf_model_unweighted.joblib")
joblib.dump(vec_uw, OUT_DIR / "clf_vectorizer_unweighted.joblib")

# 비가중 모델로 테스트 예측
X_test_uw = vec_uw.transform(test_texts)
probas_uw  = clf_uw.predict_proba(X_test_uw)
coefs_uw   = clf_uw.coef_[0]

# 비가중 모델 피처 합 계산
uw_rows = []
for i, fp in enumerate(test_files):
    x_arr   = X_test_uw.toarray()[i]
    contrib = x_arr * coefs_uw
    dot     = float(contrib.sum())
    prob    = float(probas_uw[i][1])
    prob_no_b = float(expit(dot))
    uw_rows.append((fp.stem, prob, prob_no_b, dot))

uw_rows.sort(key=lambda r: r[1], reverse=True)

PT_TH = 0.65; G0_TH = 0.35
def cat(p):
    return "Petersburg" if p >= PT_TH else ("General" if p <= G0_TH else "불확실")

with open(OUT_DIR / "판정결과_비가중.txt", "w", encoding="utf-8") as f:
    f.write(f"[1번] class_weight 없이 재학습한 분류기\n")
    f.write(f"절편: {intercept_uw:+.4f}  (기존 balanced 모델: +2.3480)\n")
    f.write(f"판정 기준: ≥0.65 Petersburg | ≤0.35 General | 그 외 불확실\n\n")

    for label, threshold_fn in [("Petersburg (≥0.65)", lambda r: r[1] >= PT_TH),
                                  ("불확실",              lambda r: G0_TH < r[1] < PT_TH),
                                  ("General (≤0.35)",    lambda r: r[1] <= G0_TH)]:
        subset = [r for r in uw_rows if threshold_fn(r)]
        f.write(f"{'='*65}\n[{label}]  {len(subset)}개\n{'='*65}\n")
        f.write(f"  {'파일명':<50} {'확률':>6}  {'절편제외확률':>10}\n")
        f.write(f"  {'-'*70}\n")
        for name, prob, prob_nb, dot in subset:
            flip = "★" if (prob >= 0.5) != (prob_nb >= 0.5) else " "
            f.write(f"  {flip} {name:<49} {prob:>6.3f}  {prob_nb:>10.3f}\n")
        f.write("\n")

    # 역전 케이스
    flipped = [(n,p,pn,d) for n,p,pn,d in uw_rows if (p>=0.5) != (pn>=0.5)]
    f.write(f"\n절편으로 방향 역전된 케이스: {len(flipped)}개\n")
    for n,p,pn,d in flipped:
        f.write(f"  {n}  확률={p:.3f} / 절편제외={pn:.3f}\n")

# 비가중 상위 피처
feat_uw = vec_uw.get_feature_names_out()
coef_uw = clf_uw.coef_[0]
pt_idx  = np.argsort(coef_uw)[::-1][:150]
g0_idx  = np.argsort(coef_uw)[:150]
with open(OUT_DIR / "clf_features_unweighted.txt", "w", encoding="utf-8") as f:
    f.write("=== Petersburg 특징어 상위 150 (비가중 모델) ===\n\n")
    for rank, i in enumerate(pt_idx, 1):
        f.write(f"{rank:3d}.  {feat_uw[i]:<35}  {coef_uw[i]:+.4f}\n")
    f.write("\n=== General 특징어 상위 150 (비가중 모델) ===\n\n")
    for rank, i in enumerate(g0_idx, 1):
        f.write(f"{rank:3d}.  {feat_uw[i]:<35}  {coef_uw[i]:+.4f}\n")

print("비가중 결과 저장 완료\n")

# ════════════════════════════════════════════════════════════════
# 3번: 원본 모델의 절편 제외 피처 기여만으로 순위
# ════════════════════════════════════════════════════════════════
print("=== 3번: 피처 기여 기반 순위 ===")
orig_clf = joblib.load(BASE / "clf_model.joblib")
orig_vec = joblib.load(BASE / "clf_vectorizer.joblib")
coefs_orig    = orig_clf.coef_[0]
intercept_orig = orig_clf.intercept_[0]
X_test_orig   = orig_vec.transform(test_texts)

feat_rows = []
for i, fp in enumerate(test_files):
    x_arr   = X_test_orig.toarray()[i]
    contrib = x_arr * coefs_orig
    dot     = float(contrib.sum())
    pt_sum  = float(contrib[contrib > 0].sum())
    g0_sum  = float(contrib[contrib < 0].sum())
    prob_feat = float(expit(dot))
    feat_rows.append((fp.stem, prob_feat, dot, pt_sum, g0_sum))

feat_rows.sort(key=lambda r: r[1], reverse=True)

# 피처 기반 임계값: 분포 상위 25%를 PT 판정 기준으로 설정
probs_feat = [r[1] for r in feat_rows]
thresh_pt_feat  = np.percentile(probs_feat, 75)   # 상위 25%
thresh_g0_feat  = np.percentile(probs_feat, 25)   # 하위 25%

with open(OUT_DIR / "판정결과_피처기반.txt", "w", encoding="utf-8") as f:
    f.write("[3번] 절편 제거 — 피처 기여 합계만으로 순위\n")
    f.write(f"원본 모델 절편: {intercept_orig:+.4f} (이 값을 완전히 제거)\n")
    f.write(f"피처 기여 확률 = sigmoid(단어기여합계)  — 0.5 기준 아님, 상대 순위로 해석\n")
    f.write(f"상위 25% 임계값: {thresh_pt_feat:.3f}  |  하위 25% 임계값: {thresh_g0_feat:.3f}\n\n")

    f.write(f"  {'#':>3}  {'파일명':<52} {'피처확률':>8}  {'PT기여합':>8}  {'일반기여합':>10}\n")
    f.write(f"  {'-'*90}\n")
    for rank, (name, pf, dot, pts, g0s) in enumerate(feat_rows, 1):
        if pf >= thresh_pt_feat:
            marker = "▲ PT"
        elif pf <= thresh_g0_feat:
            marker = "▼ 일반"
        else:
            marker = "   "
        f.write(f"  {rank:3d}. {name:<52} {pf:>8.3f}  {pts:>+8.3f}  {g0s:>+10.3f}  {marker}\n")

    f.write(f"\n\n상위 15개 (Petersburg 유사도 높음):\n")
    for rank, (name, pf, dot, pts, g0s) in enumerate(feat_rows[:15], 1):
        f.write(f"  {rank:2d}. {name}  (피처확률: {pf:.3f})\n")

    f.write(f"\n하위 15개 (General 유사도 높음):\n")
    for rank, (name, pf, dot, pts, g0s) in enumerate(reversed(feat_rows[-15:]), 1):
        f.write(f"  {rank:2d}. {name}  (피처확률: {pf:.3f})\n")

print(f"피처 기반 결과 저장 완료")
print(f"\n모든 결과: {OUT_DIR}")

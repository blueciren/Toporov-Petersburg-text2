"""
classifier_train-woDos.py
Petersburg (도스토옙스키 4편 제외) vs General0 분류기 학습
제외: Бобок / Подросток / Преступление и наказание / Униженные и оскорблённые

방법 A: class_weight='balanced'
방법 B: class_weight 없음 (비가중)
→ 방법 C(피처 기반 순위)는 별도 예측 단계에서 절편 제거로 구현
"""

import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib

BASE     = Path(r"C:\Users\kiunf\Downloads")
PT_DIR   = BASE / "Petersburg_preprocessed"
G0_DIR   = BASE / "general0_preprocessed"
OUT_DIR  = BASE / "분류기재학습-woDos"
OUT_DIR.mkdir(exist_ok=True)

EXCLUDE = {
    "Бобок.txt",
    "Подросток.txt",
    "Преступление и наказание.txt",
    "Униженные и оскорблённые.txt",
}

# ── 데이터 로딩 ───────────────────────────────────────────────
def load_corpus(folder, label, exclude=set()):
    texts, labels, names = [], [], []
    for fp in sorted(folder.glob("*.txt")):
        if fp.name in exclude:
            print(f"  제외: {fp.name}")
            continue
        t = fp.read_text(encoding="utf-8").strip()
        if t:
            texts.append(t); labels.append(label); names.append(fp.name)
    return texts, labels, names

print("=== 학습 데이터 로딩 ===")
pt_texts, pt_labels, pt_names = load_corpus(PT_DIR, 1, EXCLUDE)
g0_texts, g0_labels, g0_names = load_corpus(G0_DIR, 0)

train_texts  = pt_texts + g0_texts
train_labels = np.array(pt_labels + g0_labels)

print(f"Petersburg (제외 후): {len(pt_texts)}개  (기존 147 → {len(pt_texts)})")
print(f"General0: {len(g0_texts)}개")
print(f"총 학습 문서: {len(train_texts)}개\n")

# ── TF-IDF (두 모델 공용) ─────────────────────────────────────
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    max_features=50000,
)
X = vectorizer.fit_transform(train_texts)
print(f"어휘 크기: {len(vectorizer.get_feature_names_out())}개\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ════════════════════════════════════════════════════════════════
# 방법 A: class_weight='balanced'
# ════════════════════════════════════════════════════════════════
print("=== 방법 A: balanced 가중 ===")
clf_A = LogisticRegression(
    class_weight="balanced", C=1.0, max_iter=1000,
    solver="lbfgs", random_state=42,
)
cv_A = cross_validate(clf_A, X, train_labels, cv=cv,
                      scoring=["accuracy","f1","precision","recall"])
clf_A.fit(X, train_labels)

print(f"절편: {clf_A.intercept_[0]:+.4f}")
for m in ["accuracy","f1","precision","recall"]:
    s = cv_A[f"test_{m}"]
    print(f"  {m:10s}: {s.mean():.4f} ± {s.std():.4f}")

joblib.dump(clf_A, OUT_DIR / "clf_model-woDos-balanced.joblib")
joblib.dump(vectorizer, OUT_DIR / "clf_vectorizer-woDos.joblib")

# ════════════════════════════════════════════════════════════════
# 방법 B: 비가중
# ════════════════════════════════════════════════════════════════
print("\n=== 방법 B: 비가중 ===")
clf_B = LogisticRegression(
    C=1.0, max_iter=1000, solver="lbfgs", random_state=42,
)
cv_B = cross_validate(clf_B, X, train_labels, cv=cv,
                      scoring=["accuracy","f1","precision","recall"])
clf_B.fit(X, train_labels)

print(f"절편: {clf_B.intercept_[0]:+.4f}")
for m in ["accuracy","f1","precision","recall"]:
    s = cv_B[f"test_{m}"]
    print(f"  {m:10s}: {s.mean():.4f} ± {s.std():.4f}")

joblib.dump(clf_B, OUT_DIR / "clf_model-woDos-unweighted.joblib")

# ════════════════════════════════════════════════════════════════
# 특징어 추출 (A·B 각각 상위 150개)
# ════════════════════════════════════════════════════════════════
feat_names = vectorizer.get_feature_names_out()

def save_features(clf, path, label):
    coefs   = clf.coef_[0]
    pt_idx  = np.argsort(coefs)[::-1][:150]
    g0_idx  = np.argsort(coefs)[:150]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"=== {label} — Petersburg 특징어 상위 150 ===\n\n")
        for rank, i in enumerate(pt_idx, 1):
            f.write(f"{rank:3d}.  {feat_names[i]:<35}  {coefs[i]:+.4f}\n")
        f.write(f"\n=== {label} — General 특징어 상위 150 ===\n\n")
        for rank, i in enumerate(g0_idx, 1):
            f.write(f"{rank:3d}.  {feat_names[i]:<35}  {coefs[i]:+.4f}\n")

save_features(clf_A, OUT_DIR / "clf_features-woDos-balanced.txt",   "방법A balanced")
save_features(clf_B, OUT_DIR / "clf_features-woDos-unweighted.txt", "방법B 비가중")

# ════════════════════════════════════════════════════════════════
# 교차검증 결과 비교 저장
# ════════════════════════════════════════════════════════════════
with open(OUT_DIR / "CV결과비교-woDos.txt", "w", encoding="utf-8") as f:
    f.write("도스토옙스키 4편 제외 재학습 — 교차검증 결과 비교\n")
    f.write(f"제외 파일: {sorted(EXCLUDE)}\n")
    f.write(f"Petersburg 학습 수: 147 → {len(pt_texts)}편\n\n")

    f.write(f"{'지표':<12} {'방법A balanced':>16} {'방법B 비가중':>14}\n")
    f.write("-" * 46 + "\n")
    for m in ["accuracy","f1","precision","recall"]:
        a = cv_A[f"test_{m}"]
        b = cv_B[f"test_{m}"]
        f.write(f"  {m:<10} {a.mean():.4f}±{a.std():.4f}   {b.mean():.4f}±{b.std():.4f}\n")
    f.write(f"\n절편\n")
    f.write(f"  방법A balanced : {clf_A.intercept_[0]:+.4f}\n")
    f.write(f"  방법B 비가중   : {clf_B.intercept_[0]:+.4f}\n")

print("\n모든 파일 저장 완료 →", OUT_DIR)

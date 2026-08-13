"""
classifier_train.py
Petersburg vs General0 TF-IDF + Logistic Regression 분류기
"""

import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib

BASE   = Path(r"C:\Users\kiunf\Downloads")
PT_DIR = BASE / "Petersburg_preprocessed"
G0_DIR = BASE / "general0_preprocessed"

# ── 데이터 로딩 ───────────────────────────────────────────────
def load_corpus(folder, label):
    texts, labels, names = [], [], []
    for fp in sorted(folder.glob("*.txt")):
        text = fp.read_text(encoding="utf-8").strip()
        if text:
            texts.append(text)
            labels.append(label)
            names.append(fp.name)
    return texts, labels, names

pt_texts, pt_labels, pt_names = load_corpus(PT_DIR, 1)
g0_texts, g0_labels, g0_names = load_corpus(G0_DIR, 0)

texts  = pt_texts + g0_texts
labels = np.array(pt_labels + g0_labels)

print(f"Petersburg: {len(pt_texts)}개,  General0: {len(g0_texts)}개")
print(f"총 {len(texts)}개 문서\n")

# ── TF-IDF ────────────────────────────────────────────────────
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    max_features=50000,
)
X = vectorizer.fit_transform(texts)
print(f"어휘 크기: {len(vectorizer.get_feature_names_out())}개\n")

# ── Logistic Regression ───────────────────────────────────────
clf = LogisticRegression(
    class_weight="balanced",
    C=1.0,
    max_iter=1000,
    solver="lbfgs",
    random_state=42,
)

# ── 5-Fold 교차 검증 ──────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    clf, X, labels, cv=cv,
    scoring=["accuracy", "f1", "precision", "recall"],
)

print("=== 5-Fold 교차 검증 결과 (Petersburg=양성) ===")
for metric in ["accuracy", "f1", "precision", "recall"]:
    scores = cv_results[f"test_{metric}"]
    print(f"  {metric:10s}: {scores.mean():.4f} ± {scores.std():.4f}  {np.round(scores, 4)}")

# ── 전체 데이터로 최종 모델 학습 ──────────────────────────────
clf.fit(X, labels)

# ── 모델 저장 ─────────────────────────────────────────────────
joblib.dump(clf,        BASE / "clf_model.joblib")
joblib.dump(vectorizer, BASE / "clf_vectorizer.joblib")
print("\n모델 저장: clf_model.joblib, clf_vectorizer.joblib")

# ── 상위 피처 추출 ────────────────────────────────────────────
feature_names = vectorizer.get_feature_names_out()
coefs         = clf.coef_[0]

pt_idx  = np.argsort(coefs)[::-1][:150]   # Petersburg 방향 상위 150
g0_idx  = np.argsort(coefs)[:150]         # General 방향 상위 150

with open(BASE / "clf_features.txt", "w", encoding="utf-8") as f:
    f.write("=== Petersburg 특징 단어/구 (상위 150, 로지스틱 회귀 계수 내림차순) ===\n\n")
    for rank, i in enumerate(pt_idx, 1):
        f.write(f"{rank:3d}.  {feature_names[i]:<35s}  {coefs[i]:+.4f}\n")

    f.write("\n\n=== General0 특징 단어/구 (상위 150, 로지스틱 회귀 계수 오름차순) ===\n\n")
    for rank, i in enumerate(g0_idx, 1):
        f.write(f"{rank:3d}.  {feature_names[i]:<35s}  {coefs[i]:+.4f}\n")

print("피처 저장: clf_features.txt")
print("\n완료!")

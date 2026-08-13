import numpy as np
import joblib
from pathlib import Path

BASE     = Path(r"C:\Users\kiunf\Downloads")
TEST_DIR = BASE / "Test Data_preprocessed"
OUT_DIR  = BASE / "재분석결과"

clf        = joblib.load(BASE / "clf_model.joblib")
vectorizer = joblib.load(BASE / "clf_vectorizer.joblib")
feature_names = vectorizer.get_feature_names_out()
coefs         = clf.coef_[0]

TARGETS = [
    "Байрон_тургенев_тьма",
    "Белинский_Петербургская литература",
    "Белинский_Александрийский театр",
]

from scipy.special import expit

with open(OUT_DIR / "특징어_추가분석.txt", "w", encoding="utf-8") as f:
    for stem in TARGETS:
        fp = TEST_DIR / (stem + ".txt")
        if not fp.exists():
            f.write(f"[파일 없음: {stem}]\n\n"); continue

        text  = fp.read_text(encoding="utf-8").strip()
        X     = vectorizer.transform([text])
        x_arr = X.toarray()[0]
        contrib = x_arr * coefs

        pt_sum = float(contrib[contrib > 0].sum())
        g0_sum = float(contrib[contrib < 0].sum())
        dot    = pt_sum + g0_sum
        intercept = float(clf.intercept_[0])
        prob_full = float(expit(dot + intercept))
        prob_feat = float(expit(dot))

        present  = np.where(x_arr > 0)[0]
        top100   = present[np.argsort(np.abs(contrib[present]))[::-1]][:100]

        f.write("=" * 70 + "\n")
        f.write(f"파일: {stem}\n")
        f.write(f"판정 확률: {prob_full:.3f}  |  절편 제외 피처 확률: {prob_feat:.3f}\n")
        f.write(f"PT 기여 합: {pt_sum:+.4f}  |  일반 기여 합: {g0_sum:+.4f}  |  피처 합계: {dot:+.4f}\n\n")
        f.write(f"  {'단어/구':<35} {'기여도':>9}  방향\n")
        f.write("-" * 55 + "\n")
        for i in top100:
            d = "→ PT" if contrib[i] > 0 else "→ 일반"
            f.write(f"  {feature_names[i]:<33} {contrib[i]:>+9.4f}  {d}\n")
        f.write("\n")

print("저장 완료: 특징어_추가분석.txt")

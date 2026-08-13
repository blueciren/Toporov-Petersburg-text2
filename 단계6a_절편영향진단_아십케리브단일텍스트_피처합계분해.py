import numpy as np
import joblib
from pathlib import Path

BASE     = Path(r"C:\Users\kiunf\Downloads")
TEST_DIR = BASE / "Test Data_preprocessed"

clf        = joblib.load(BASE / "clf_model.joblib")
vectorizer = joblib.load(BASE / "clf_vectorizer.joblib")

fp   = TEST_DIR / "Лермонтов_Ашик-Кериб.txt"
text = fp.read_text(encoding="utf-8").strip()
X    = vectorizer.transform([text])

coefs   = clf.coef_[0]
intercept = clf.intercept_[0]
x_arr   = X.toarray()[0]
contrib = x_arr * coefs

pt_sum  = contrib[contrib > 0].sum()
g0_sum  = contrib[contrib < 0].sum()
dot     = contrib.sum()
total   = dot + intercept

from scipy.special import expit
prob = expit(total)

print(f"절편 (intercept)     : {intercept:+.4f}")
print(f"PT 방향 기여 합계     : {pt_sum:+.4f}  (등장 피처 중 양수 계수 전체)")
print(f"일반 방향 기여 합계   : {g0_sum:+.4f}  (등장 피처 중 음수 계수 전체)")
print(f"피처 기여 총합 (dot)  : {dot:+.4f}")
print(f"최종 점수 (dot+b)     : {total:+.4f}")
print(f"확률 sigmoid(total)  : {prob:.4f}")
print()
print(f"→ 절편이 없다면 확률: {expit(dot):.4f}")
print(f"→ 절편이 PT 방향으로 {intercept:+.4f}만큼 기여하고 있음")
print()
n_pt = (contrib > 0).sum()
n_g0 = (contrib < 0).sum()
print(f"문서 내 등장 피처 수: {(x_arr>0).sum()}개")
print(f"  그 중 PT 방향: {n_pt}개  합계 {pt_sum:+.4f}")
print(f"  그 중 일반 방향: {n_g0}개  합계 {g0_sum:+.4f}")

import numpy as np
import joblib
from pathlib import Path

BASE     = Path(r"C:\Users\kiunf\Downloads")
TEST_DIR = BASE / "Test Data_preprocessed"

clf        = joblib.load(BASE / "clf_model.joblib")
vectorizer = joblib.load(BASE / "clf_vectorizer.joblib")

TARGET_STEMS = [
    "тургенев_Призраки",
    "Солженицын Один день Ивана Денисовича ",
    "Сергей Довлатов. Соло на ундервуде",
    "Набоков. Путеводитель по Берлин",
    "Лермонтов_Штосс",
    "Лермонтов_Ашик-Кериб",
    "кузмин_Крылья",
    "Крестовский_Петербургские трущобы",
    "Достоевский Крокодил",
    "Достоевский Кроткая",
    "Достоевский_Пушкинская_речь",
    "Ерофеев москва петушки",
    "диккенс повесть о двух городах",
    "Григорович_Лотерейный бал",
    "Гончаров_Обыкновенная история",
    "Верн_вечный_адам",
    "Бельский_Сказание о невидимом граде Китеже и деве Февронии",
    "Брюсов_РЕСПУБЛИКА ЮЖНОГО КРЕСТА",
    "Байрон_тургенев_тьма",
]

feature_names = vectorizer.get_feature_names_out()
coefs         = clf.coef_[0]

out_path = BASE / "판정근거.txt"
with open(out_path, "w", encoding="utf-8") as f:

    for stem in TARGET_STEMS:
        fp = TEST_DIR / (stem + ".txt")
        if not fp.exists():
            f.write(f"[파일 없음: {stem}]\n\n")
            continue

        text  = fp.read_text(encoding="utf-8").strip()
        X     = vectorizer.transform([text])
        pred  = clf.predict(X)[0]
        prob  = clf.predict_proba(X)[0][1]
        label = "Petersburg" if pred == 1 else "General"

        # 각 피처의 기여도 = tfidf값 × 회귀계수
        x_arr   = X.toarray()[0]
        contrib = x_arr * coefs          # 양수=Petersburg 방향, 음수=General 방향

        # 실제 문서에 등장한 피처만 (tfidf > 0)
        present = np.where(x_arr > 0)[0]
        present_sorted = present[np.argsort(np.abs(contrib[present]))[::-1]][:100]

        f.write("=" * 70 + "\n")
        f.write(f"파일: {stem}\n")
        f.write(f"판정: {label}  (PT 확률: {prob:.3f})\n")
        f.write(f"{'단어/구':<35} {'기여도':>9}  방향\n")
        f.write("-" * 55 + "\n")
        for i in present_sorted:
            direction = "→ PT" if contrib[i] > 0 else "→ 일반"
            f.write(f"  {feature_names[i]:<33} {contrib[i]:>+9.4f}  {direction}\n")
        f.write("\n")

print("저장 완료: 판정근거.txt")

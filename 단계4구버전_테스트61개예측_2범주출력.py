import joblib
from pathlib import Path

BASE     = Path(r"C:\Users\kiunf\Downloads")
TEST_DIR = BASE / "Test Data_preprocessed"

clf        = joblib.load(BASE / "clf_model.joblib")
vectorizer = joblib.load(BASE / "clf_vectorizer.joblib")

files = sorted(TEST_DIR.glob("*.txt"))
texts = [fp.read_text(encoding="utf-8").strip() for fp in files]

X      = vectorizer.transform(texts)
preds  = clf.predict(X)
probas = clf.predict_proba(X)

out_path = BASE / "predict_results.txt"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(f"{'파일명':<50} {'예측':^12} {'PT확률':>8}\n")
    f.write("-" * 75 + "\n")
    for fp, pred, prob in zip(files, preds, probas):
        label = "Petersburg" if pred == 1 else "General"
        pt_prob = prob[1]
        f.write(f"{fp.stem:<50} {label:^12} {pt_prob:>8.3f}\n")
    pt_count = int(sum(preds))
    f.write(f"\n총 {len(files)}개 중 Petersburg: {pt_count}개,  General: {len(files)-pt_count}개\n")

print("저장 완료: predict_results.txt")

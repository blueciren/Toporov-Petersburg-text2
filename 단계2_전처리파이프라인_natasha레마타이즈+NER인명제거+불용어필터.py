"""
전처리 파이프라인 (preprocess_all.py)

순서:
  1. 텍스트 추출  (XML: <text>태그 / TXT: 전문)
  2. 시 텍스트 판별 → 행두 대문자 소문자화 (NER 오탐 방지)
  3. Natasha 실행 (원문 대소문자 유지):
       분절 → 형태소+레마 → NER
  4. PER 스팬 토큰 제거 (+ XML은 <author> 토큰도 제거)
  5. 불용어 필터 (lemma.lower() in stopwords — 소문자 변환 전)
  6. 비키릴·구두점·숫자 제거
  7. 소문자 변환
  8. TXT 저장
"""

import re, io, time, sys, traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from natasha import (Segmenter, MorphVocab, NewsEmbedding,
                     NewsMorphTagger, NewsNERTagger, Doc)

# 로그 파일에 직접 기록 (PowerShell 인코딩 문제 우회)
LOG = open(r"C:\Users\kiunf\Downloads\preprocess_log.txt", "w", encoding="utf-8")
ERR = open(r"C:\Users\kiunf\Downloads\preprocess_err.txt", "w", encoding="utf-8")

def log(msg):
    print(msg)
    LOG.write(msg + "\n")
    LOG.flush()

def err(msg):
    ERR.write(msg + "\n")
    ERR.flush()

# ── 경로 설정 ─────────────────────────────────────────────────
BASE = Path(r"C:\Users\kiunf\Downloads")
STOPWORDS_FILE = BASE / "stopwords_filtered.txt"

TD_OUTER = BASE / "Test Data-필요한작품-페테르배경인데PT가 아닌것, 아포칼립스인데 페테르배경이 아닌것-20260616T064613Z-3-001"
TD_INNER = TD_OUTER / "Test Data-필요한작품-페테르배경인데PT가 아닌것, 아포칼립스인데 페테르배경이 아닌것"

PT_OUTER = BASE / "Petersburg (toporov)-20260616T065731Z-3-001"
PT_INNER = PT_OUTER / "Petersburg (toporov)"

G0_INNER = BASE / "general0" / "texts"

FOLDERS = [
    {"name": "testdata",  "input": TD_INNER,  "output": BASE / "Test Data_전처리됐음",              "format": "txt"},
    {"name": "toporov",   "input": PT_INNER,  "output": BASE / "Petersburg_전처리됐음",             "format": "xml"},
    {"name": "general0",  "input": G0_INNER,  "output": BASE / "general0_전처리됐음",               "format": "txt"},
]

MIN_WORDS = 30

# ── Natasha 모델 로딩 ──────────────────────────────────────────
log("Natasha 모델 로딩 중...")
segmenter   = Segmenter()
morph_vocab = MorphVocab()
emb         = NewsEmbedding()
morph_tagger = NewsMorphTagger(emb)
ner_tagger   = NewsNERTagger(emb)
log("로딩 완료\n")

# ── 불용어 로딩 ───────────────────────────────────────────────
stopwords = set(
    w.strip().lower()
    for w in STOPWORDS_FILE.read_text(encoding='utf-8').splitlines()
    if w.strip()
)
log(f"불용어: {len(stopwords)}개\n")

# ── 정규식 ────────────────────────────────────────────────────
NON_CYRILLIC_RE = re.compile(r'[^Ѐ-ӿ]')   # 키릴 외 전부 제거
MULTI_SPACE_RE  = re.compile(r'\s+')
SENT_END_RE     = re.compile(r'[.!?…]\s*$')

# ── 시 판별 + 행두 대문자 처리 ─────────────────────────────────
def prepare_for_ner(raw: str) -> str:
    lines = raw.split('\n')
    nonempty = [l.strip() for l in lines if l.strip()]
    if not nonempty:
        return raw
    avg_len = sum(len(l) for l in nonempty) / len(nonempty)
    is_poetry = (avg_len < 65) and (len(nonempty) >= 4)
    if not is_poetry:
        return raw
    result, prev_sent_end = [], True
    for line in lines:
        s = line.strip()
        if not s:
            result.append('')
            continue
        if not prev_sent_end and s[0].isupper():
            s = s[0].lower() + s[1:]
        result.append(s)
        prev_sent_end = bool(SENT_END_RE.search(s))
    return '\n'.join(result)

# ── XML 텍스트 추출 ───────────────────────────────────────────
def extract_xml(path: Path):
    raw = path.read_text(encoding='utf-8', errors='replace')
    raw = re.sub(r'&(?!(amp|lt|gt|quot|apos);)', '&amp;', raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        err(f"XML 파싱 오류 ({path.name}): {e}")
        return '', set()

    # 저자명 토큰
    author_tokens = set()
    author_el = root.find('.//author')
    if author_el is not None and author_el.text:
        for tok in author_el.text.split():
            clean = re.sub(r'[^Ѐ-ӿ]', '', tok).lower()
            if len(clean) >= 2:
                author_tokens.add(clean)

    # <text> 내용
    text_el = root.find('.//text')
    if text_el is None:
        return '', author_tokens
    parts = []
    if text_el.text:
        parts.append(text_el.text)
    for child in text_el:
        if child.text:  parts.append(child.text)
        if child.tail:  parts.append(child.tail)
    return '\n'.join(p for p in parts if p), author_tokens

# ── TXT 텍스트 추출 ───────────────────────────────────────────
def extract_txt(path: Path):
    for enc in ('utf-8', 'utf-8-sig', 'cp1251'):
        try:
            return path.read_text(encoding=enc), set()
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding='utf-8', errors='replace'), set()

# ── 메인 처리 ─────────────────────────────────────────────────
def process_text(raw: str, author_tokens: set) -> str:
    if not raw.strip():
        return ''

    prepared = prepare_for_ner(raw)

    # Natasha 실행
    doc = Doc(prepared)
    doc.segment(segmenter)
    doc.tag_morph(morph_tagger)
    for token in doc.tokens:
        token.lemmatize(morph_vocab)
    doc.tag_ner(ner_tagger)

    # PER 스팬 위치 집합
    per_pos = set()
    for span in doc.spans:
        if span.type == 'PER':
            for i in range(span.start, span.stop):
                per_pos.add(i)

    # 레마 수집 및 필터
    out = []
    for token in doc.tokens:
        # PER 스팬 토큰 제거
        if token.start in per_pos:
            continue
        lemma = token.lemma if token.lemma else token.text

        # 저자명 제거 (XML)
        if lemma.lower() in author_tokens:
            continue

        # 불용어 제거 (소문자 변환 전 — 대소문자 구분 유지 상태에서 비교)
        if lemma.lower() in stopwords:
            continue

        # 비키릴·구두점·숫자·라틴 제거
        clean = NON_CYRILLIC_RE.sub('', lemma)
        if len(clean) < 2:
            continue

        # 소문자 변환
        out.append(clean.lower())

    result = MULTI_SPACE_RE.sub(' ', ' '.join(out)).strip()
    return result

# ── 폴더 처리 루프 ────────────────────────────────────────────
for folder in FOLDERS:
    in_dir  = folder["input"]
    out_dir = folder["output"]
    fmt     = folder["format"]
    name    = folder["name"]

    out_dir.mkdir(exist_ok=True)
    files = sorted(in_dir.glob(f"*.{fmt}"))
    log(f"[{name}] {len(files)}개 파일 처리 시작 → {out_dir.name}")

    ok = skip = error = 0
    t0 = time.time()

    for i, fp in enumerate(files, 1):
        try:
            if fmt == "xml":
                raw, author_tokens = extract_xml(fp)
            else:
                raw, author_tokens = extract_txt(fp)

            result = process_text(raw, author_tokens)

            if len(result.split()) < MIN_WORDS:
                skip += 1
                log(f"  SKIP (짧음): {fp.name}")
                continue

            (out_dir / (fp.stem + ".txt")).write_text(result, encoding='utf-8')
            ok += 1

        except Exception as e:
            error += 1
            err(f"ERROR [{fp.name}]: {e}\n{traceback.format_exc()}")
            log(f"  ERROR: {fp.name} — {e}")

        if i % 20 == 0 or i == len(files):
            elapsed = time.time() - t0
            log(f"  {i}/{len(files)}  ({elapsed:.0f}s)  저장:{ok}  스킵:{skip}  오류:{error}")

    log(f"  완료 → {ok}개 저장, {skip}개 스킵, {error}개 오류\n")

log("전체 전처리 완료!")
LOG.close()
ERR.close()

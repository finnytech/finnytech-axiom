"""
FinnyTech Axiom-14B Binary Dataset Packer
Packs processed text records into a compact binary corpus with
3x upsampling for CoT and code samples.
"""

import os, json, struct, glob, time, re

ROOT = r"D:\FinnyTech_Axiom_14B"
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "data", "tokenized")
TMP_DIR = os.path.join(ROOT, ".cache", "tmp")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

BINARY_PATH = os.path.join(OUT_DIR, "axiom_mega_corpus.bin")
INDEX_PATH = os.path.join(OUT_DIR, "axiom_mega_corpus.idx")
REPORT_PATH = os.path.join(OUT_DIR, "pack_report.json")
UPSAMPLE_FACTOR = 3

COT_MARKERS = ("<thought>", "####", "\\boxed{", "step-by-step", "reasoning:")
CODE_MARKERS = ("```", "def ", "class ", "import ", "### Instruction:", "### Output:")

def is_cot(text):
    low = text.lower()
    return any(m.lower() in low for m in COT_MARKERS)

def is_code(text):
    low = text.lower()
    return any(m.lower() in low for m in CODE_MARKERS)

def classify(text):
    if is_code(text): return "code"
    if is_cot(text): return "cot"
    return "prose"

def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(PROC_DIR, "*.jsonl")))
    records = []
    stats = {"prose": 0, "cot": 0, "code": 0}
    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = rec.get("text", "")
                if not text or len(text) < 20: continue
                cat = classify(text)
                records.append((text, cat))
    expanded = []
    for text, cat in records:
        if cat in ("cot", "code"):
            for _ in range(UPSAMPLE_FACTOR):
                expanded.append((text, cat))
        else:
            expanded.append((text, "prose"))
    with open(BINARY_PATH, "wb") as out, open(INDEX_PATH, "wb") as idx:
        offset = 0
        for text, cat in expanded:
            b = text.encode("utf-8")
            tag = 0 if cat == "prose" else (1 if cat == "cot" else 2)
            out.write(struct.pack("<I", len(b)))
            out.write(struct.pack("<B", tag))
            out.write(b)
            idx.write(struct.pack("<QI", offset, len(b)))
            offset += 5 + len(b)
            stats[cat] += 1
    report = {
        "source_records": len(records),
        "packed_records": len(expanded),
        "upsample_factor": UPSAMPLE_FACTOR,
        "by_category": stats,
        "binary_bytes": os.path.getsize(BINARY_PATH) if os.path.exists(BINARY_PATH) else 0,
        "index_bytes": os.path.getsize(INDEX_PATH) if os.path.exists(INDEX_PATH) else 0,
        "duration_sec": round(time.time() - t0, 2),
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

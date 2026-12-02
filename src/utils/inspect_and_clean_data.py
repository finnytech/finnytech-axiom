"""
Axiom Data Inspector & Multi-Schema Preprocessing Engine
FinnyTech Deep Labs - Foundation Model Series
"""

import os
import sys
import glob
import json
import hashlib
import time
from collections import defaultdict

# Enforce UTF-8 encoding on Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

RAW_DIR = r"D:\FinnyTech_Axiom_14B\data\raw"
PROCESSED_DIR = r"D:\FinnyTech_Axiom_14B\data\processed"
TOKENIZER_DIR = r"D:\FinnyTech_Axiom_14B\tokenizer"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TOKENIZER_DIR, exist_ok=True)

def estimate_tokens(text: str) -> int:
    """Rough estimation: ~4 characters per token for multi-lingual/code mix."""
    return max(1, len(text) // 4)

def sanitize_text(text: str) -> str:
    """Remove boilerplate artifacts and normalize whitespace."""
    if not text:
        return ""
    # Strip common web-scraping junk
    boilerplates = [
        "Skip to content",
        "Skip to main content",
        "Accept all cookies",
        "Cookie settings",
        "Privacy Policy",
        "Terms of Service"
    ]
    for bp in boilerplates:
        text = text.replace(bp, " ")
    
    # Normalize multiple whitespace and empty lines
    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)

def run_audit_and_preprocess():
    print("=" * 70)
    print("🚀 FINNYTECH AXIOM - DATASET AUDIT & PREPROCESSING ENGINE")
    print("=" * 70)
    print(f"📂 Quell-Verzeichnis: {RAW_DIR}")
    print(f"🎯 Ziel-Verzeichnis:  {PROCESSED_DIR}")
    
    files = glob.glob(os.path.join(RAW_DIR, "*.jsonl"))
    if not files:
        print("❌ Keine .jsonl Dateien in data/raw gefunden!")
        return

    print(f"📊 Gefundene JSONL-Dateien: {len(files)}")
    
    stats = {
        "categories": defaultdict(lambda: {"files": 0, "lines": 0, "bytes": 0, "tokens": 0}),
        "total_lines_read": 0,
        "corrupt_lines": 0,
        "duplicates_skipped": 0,
        "valid_documents": 0,
        "total_characters": 0,
        "total_estimated_tokens": 0
    }

    # Tracking sets for deduplication
    seen_hashes = set()
    
    # We will write out categorized processed streams:
    # 1. prose_knowledge.jsonl (continuous text, articles, concepts)
    # 2. code_reasoning.jsonl (code snippets, instructions, algorithms)
    # 3. dictionary_lexicon.txt (for tokenizer training vocabulary)
    
    path_prose = os.path.join(PROCESSED_DIR, "axiom_prose_knowledge.jsonl")
    path_code = os.path.join(PROCESSED_DIR, "axiom_code_reasoning.jsonl")
    path_lexicon = os.path.join(PROCESSED_DIR, "axiom_lexicon_corpus.txt")
    
    f_prose = open(path_prose, "w", encoding="utf-8")
    f_code = open(path_code, "w", encoding="utf-8")
    f_lexicon = open(path_lexicon, "w", encoding="utf-8")

    start_time = time.time()
    
    try:
        for idx, file_path in enumerate(files, 1):
            fname = os.path.basename(file_path)
            fsize = os.path.getsize(file_path)
            
            # Determine schema category
            if "omega" in fname.lower():
                cat = "lexicon_omega"
            elif "coding" in fname.lower() or "instruct" in fname.lower():
                cat = "code_reasoning"
            elif "knowledge" in fname.lower():
                cat = "structured_knowledge"
            elif "training_data" in fname.lower():
                cat = "web_prose"
            else:
                cat = "general_jsonl"
                
            stats["categories"][cat]["files"] += 1
            stats["categories"][cat]["bytes"] += fsize
            
            print(f"[{idx}/{len(files)}] Analysiere: {fname} ({fsize / (1024*1024):.1f} MB) -> Schema: [{cat}]")
            
            with open(file_path, "r", encoding="utf-8", errors="ignore") as in_fp:
                for line_no, raw_line in enumerate(in_fp):
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                        
                    stats["total_lines_read"] += 1
                    try:
                        record = json.loads(raw_line)
                    except Exception:
                        stats["corrupt_lines"] += 1
                        continue

                    doc_text = ""
                    doc_type = "prose"

                    # Schema 1: Omega Dictionary Word
                    if "token" in record and "meta" in record:
                        token_str = str(record.get("token", "")).strip()
                        meta = record.get("meta", {})
                        if isinstance(meta, dict):
                            pos = meta.get("type", "")
                            level = meta.get("level", "")
                            desc = meta.get("desc", "")
                            if desc:
                                doc_text = f"{token_str} ({pos}, Stufe {level}): {desc}"
                            else:
                                doc_text = f"{token_str} ({pos}, Stufe {level})"
                        else:
                            doc_text = token_str
                        doc_type = "lexicon"

                    # Schema 2: Code Instruction
                    elif "instruction" in record:
                        inst = record.get("instruction", "").strip()
                        inp = record.get("input", "").strip()
                        out = record.get("output", "").strip()
                        
                        if inp:
                            doc_text = f"### Anweisung:\n{inst}\n\n### Kontext/Eingabe:\n{inp}\n\n### Antwort/Code:\n{out}"
                        else:
                            doc_text = f"### Anweisung:\n{inst}\n\n### Antwort/Code:\n{out}"
                        doc_type = "code"

                    # Schema 3: Knowledge Data Concept
                    elif "concept" in record and "text" in record:
                        concept = record.get("concept", "").strip()
                        body = sanitize_text(record.get("text", ""))
                        if concept and not body.startswith(concept):
                            doc_text = f"# {concept}\n\n{body}"
                        else:
                            doc_text = body
                        doc_type = "prose"

                    # Schema 4: Web Prose / Generic Text
                    elif "text" in record:
                        title = record.get("title", "").strip()
                        body = sanitize_text(record.get("text", ""))
                        if title and not body.startswith(title):
                            doc_text = f"{title}\n\n{body}"
                        else:
                            doc_text = body
                        doc_type = "prose"

                    # Fallback string representation
                    else:
                        values = [str(v) for v in record.values() if isinstance(v, str)]
                        doc_text = sanitize_text("\n".join(values))
                        doc_type = "prose"

                    if len(doc_text) < 3:
                        continue

                    # Deduplication via Content Hash
                    h = hashlib.md5(doc_text.encode("utf-8")).hexdigest()
                    if h in seen_hashes:
                        stats["duplicates_skipped"] += 1
                        continue
                    seen_hashes.add(h)

                    tok_est = estimate_tokens(doc_text)
                    stats["categories"][cat]["lines"] += 1
                    stats["categories"][cat]["tokens"] += tok_est
                    stats["valid_documents"] += 1
                    stats["total_characters"] += len(doc_text)
                    stats["total_estimated_tokens"] += tok_est

                    # Stream write
                    if doc_type == "lexicon":
                        f_lexicon.write(doc_text + "\n")
                    elif doc_type == "code":
                        f_code.write(json.dumps({"text": doc_text}, ensure_ascii=False) + "\n")
                    else:
                        f_prose.write(json.dumps({"text": doc_text}, ensure_ascii=False) + "\n")

    finally:
        f_prose.close()
        f_code.close()
        f_lexicon.close()

    duration = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("✅ AUDIT & BEREINIGUNG VOLLSTÄNDIG ABGESCHLOSSEN")
    print("=" * 70)
    print(f"⏱️ Laufzeit:              {duration:.2f} Sekunden")
    print(f"📄 Zeilen gesamt gelesen: {stats['total_lines_read']:,}")
    print(f"💎 Gültige Dokumente:     {stats['valid_documents']:,}")
    print(f"🚫 Duplikate entfernt:    {stats['duplicates_skipped']:,}")
    print(f"⚠️ Korrupte Zeilen:       {stats['corrupt_lines']:,}")
    print(f"🔤 Zeichen gesamt:        {stats['total_characters']:,}")
    print(f"🧠 Geschätzte Tokens:     ~{stats['total_estimated_tokens']:,} Tokens")
    print("-" * 70)
    print("📦 KATEGORIEN-VERTEILUNG:")
    for cat, data in stats["categories"].items():
        print(f"  • {cat:<24}: {data['lines']:>10,} Einträge | {data['bytes'] / (1024*1024):>8.1f} MB | ~{data['tokens']:>10,} Tokens")
    print("-" * 70)
    print("💾 GENERIERTE BEREINIGTE DATEIEN IN data/processed/:")
    for f in [path_prose, path_code, path_lexicon]:
        if os.path.exists(f):
            print(f"  -> {os.path.basename(f)}: {os.path.getsize(f) / (1024*1024):.2f} MB")
    print("=" * 70)

    # Save summary report
    report_path = os.path.join(PROCESSED_DIR, "audit_report.json")
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(stats, rf, indent=2, ensure_ascii=False)
    print(f"📋 Detaillierter Report gespeichert unter: {report_path}")

if __name__ == "__main__":
    run_audit_and_preprocess()

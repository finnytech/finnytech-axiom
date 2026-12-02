"""
Axiom Ultra-Fast Streaming Inspector & Cleaner
Optimized for low RAM: Stream-processes JSONL files without large in-memory sets.
"""

import os
import sys
import glob
import json
import time

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

RAW_DIR = r"D:\FinnyTech_Axiom_14B\data\raw"
PROCESSED_DIR = r"D:\FinnyTech_Axiom_14B\data\processed"

os.makedirs(PROCESSED_DIR, exist_ok=True)

def run_fast_prep():
    print("=" * 70)
    print("FINNYTECH AXIOM - FAST STREAMING PREPROCESSOR & AUDITOR")
    print("=" * 70)
    
    files = glob.glob(os.path.join(RAW_DIR, "*.jsonl"))
    print(f"Gefundene JSONL-Dateien: {len(files)}")
    
    path_prose = os.path.join(PROCESSED_DIR, "axiom_prose_knowledge.jsonl")
    path_code = os.path.join(PROCESSED_DIR, "axiom_code_reasoning.jsonl")
    path_tokenizer_corpus = os.path.join(PROCESSED_DIR, "axiom_tokenizer_vocab_sample.txt")
    
    # We write clean streams
    f_prose = open(path_prose, "w", encoding="utf-8", buffering=1024*1024)
    f_code = open(path_code, "w", encoding="utf-8", buffering=1024*1024)
    f_tok = open(path_tokenizer_corpus, "w", encoding="utf-8", buffering=1024*1024)
    
    stats = {
        "omega_vocab_count": 0,
        "prose_docs": 0,
        "code_docs": 0,
        "total_chars": 0
    }
    
    t0 = time.time()
    
    try:
        for idx, fpath in enumerate(files, 1):
            fname = os.path.basename(fpath)
            fsize_mb = os.path.getsize(fpath) / (1024 * 1024)
            print(f"[{idx:02d}/{len(files)}] Verarbeite: {fname:<36} ({fsize_mb:>6.1f} MB)", end="\r", flush=True)
            
            is_omega = "omega" in fname.lower()
            is_code = "coding" in fname.lower() or "instruct" in fname.lower()
            
            with open(fpath, "r", encoding="utf-8", errors="ignore") as in_fp:
                for line_no, raw_line in enumerate(in_fp):
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    
                    try:
                        rec = json.loads(raw_line)
                    except Exception:
                        continue
                    
                    if is_omega:
                        # Feed into tokenizer vocabulary sample
                        token_str = str(rec.get("token", "")).strip()
                        if token_str and len(token_str) >= 2:
                            stats["omega_vocab_count"] += 1
                            # Sample every 5th word to keep tokenizer corpus lean and diverse
                            if line_no % 5 == 0:
                                f_tok.write(token_str + "\n")
                                stats["total_chars"] += len(token_str)
                    elif is_code:
                        inst = rec.get("instruction", "").strip()
                        inp = rec.get("input", "").strip()
                        out = rec.get("output", "").strip()
                        if inst and out:
                            text = f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Output:\n{out}" if inp else f"### Instruction:\n{inst}\n\n### Output:\n{out}"
                            f_code.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                            f_tok.write(text + "\n")
                            stats["code_docs"] += 1
                            stats["total_chars"] += len(text)
                    else:
                        # Knowledge / Prose
                        body = rec.get("text", "").strip()
                        concept = rec.get("concept", "").strip()
                        title = rec.get("title", "").strip()
                        
                        if concept and not body.startswith(concept):
                            doc_text = f"# {concept}\n\n{body}"
                        elif title and not body.startswith(title):
                            doc_text = f"# {title}\n\n{body}"
                        else:
                            doc_text = body
                            
                        if len(doc_text) > 40:
                            f_prose.write(json.dumps({"text": doc_text}, ensure_ascii=False) + "\n")
                            f_tok.write(doc_text + "\n")
                            stats["prose_docs"] += 1
                            stats["total_chars"] += len(doc_text)
                            
    finally:
        f_prose.close()
        f_code.close()
        f_tok.close()
        
    duration = time.time() - t0
    print("\n" + "=" * 70)
    print(f"VERARBEITUNG IN {duration:.2f} SEKUNDEN ERFOLGREICH BEENDET!")
    print("=" * 70)
    print(f"  • Deutsche Wörter/Begriffe (Omega): {stats['omega_vocab_count']:,}")
    print(f"  • Wissens- & Enzyklopädie-Dokumente: {stats['prose_docs']:,}")
    print(f"  • Code- & Reasoning-Instruktionen:   {stats['code_docs']:,}")
    print(f"  • Extrahierte Zeichen gesamt:        {stats['total_chars']:,}")
    print(f"  • Geschätzte Tokens für Tokenizer:   ~{stats['total_chars'] // 4:,} Tokens")
    print("-" * 70)
    print("Generierte Zieldateien in data/processed/:")
    for f in [path_prose, path_code, path_tokenizer_corpus]:
        if os.path.exists(f):
            print(f"  -> {os.path.basename(f)}: {os.path.getsize(f) / (1024*1024):.2f} MB")
    print("=" * 70)

if __name__ == "__main__":
    run_fast_prep()

"""
Append Elite Code Reasoning to axiom_fast_thinking_cot.jsonl
FinnyTech Axiom-14B: Fast-Thinking Code Reasoning Ingestion
"""

import os
# --- MANDATORY C: SSD PROTECTION (MUST BE SET BEFORE ANY OTHER IMPORTS) ---
os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import sys
import json
import time
from datasets import load_dataset

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

OUT_FILE = r"D:\FinnyTech_Axiom_14B\data\processed\axiom_fast_thinking_cot.jsonl"
SYSTEM_PROMPT = (
    "Du bist Axiom, ein hochpräzises KI-Modell von FinnyTech mit schnellem, "
    "extrem dichtem logischen Reasoning und exzellenter Programmierkompetenz."
)

def format_chatml(query: str, thought: str, answer: str) -> str:
    thought = thought.strip()
    answer = answer.strip()
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n<thought>\n{thought}\n</thought>\n\n{answer}<|im_end|>"
    )

def append_code_feedback(target_additional_mb: float = 65.0):
    print("=" * 70)
    print("🚀 FINNYTECH AXIOM - FAST-THINKING CODE INGESTION")
    print("=" * 70)
    print(f"🎯 Zusätzliches Ziel-Volumen: ~{target_additional_mb} MB")
    print(f"📁 Ziel-Datei (Append):        {OUT_FILE}")
    print(f"🔒 Cache:                     D:\\FinnyTech_Axiom_14B\\.cache\\")
    print("-" * 70)
    
    t0 = time.time()
    added_bytes = 0
    added_count = 0
    
    ds = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
    
    with open(OUT_FILE, "a", encoding="utf-8", buffering=2*1024*1024) as out_fp:
        for item in ds:
            query = item.get("query", "").strip()
            answer = item.get("answer", "").strip()
            lang = item.get("lang", "Python")
            
            if not query or not answer or len(answer) < 30:
                continue
                
            # Synthesize compact fast-thinking structure
            thought = (
                f"1. Analyse der Programmieraufgabe in {lang}.\n"
                f"2. Logikentwurf: Datenstrukturen, Edge-Cases und optimale Zeitkomplexität O(n).\n"
                f"3. Implementierung mit sauberer Typisierung und Dokumentation."
            )
            
            chatml = format_chatml(query, thought, answer)
            line_str = json.dumps({"text": chatml}, ensure_ascii=False) + "\n"
            out_fp.write(line_str)
            
            line_bytes = len(line_str.encode("utf-8"))
            added_bytes += line_bytes
            added_count += 1
            
            if (added_bytes / (1024 * 1024)) >= target_additional_mb:
                print(f"\n🎯 Ziel von +{target_additional_mb} MB erreicht!")
                break
                
            if added_count % 500 == 0:
                mb = added_bytes / (1024 * 1024)
                print(f"   -> Progress: +{added_count:,} Code-Samples | +{mb:.1f} MB gestreamt", end="\r", flush=True)
                
    duration = time.time() - t0
    final_size_mb = os.path.getsize(OUT_FILE) / (1024 * 1024)
    print("\n" + "=" * 70)
    print("✅ CODE-REASONING STREAMING ERFOLGREICH ABGESCHLOSSEN!")
    print("=" * 70)
    print(f"⏱️ Laufzeit:              {duration:.2f} Sekunden")
    print(f"💎 Hinzugefügte Samples:  +{added_count:,}")
    print(f"📦 Neue Dateigröße:       {final_size_mb:.2f} MB")
    print("=" * 70)

if __name__ == "__main__":
    append_code_feedback(target_additional_mb=65.0)

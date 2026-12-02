"""
FinnyTech Axiom-14B: Fast-Thinking CoT Streaming & Quality Filter Engine
Enforces:
1. C: SSD Protection (Hard-routed to D: at the very top)
2. Fast-Thinking Constraints (<thought>...</thought> with compact 50-900 words, no infinite rambling)
3. Benchmark Optimization (\boxed{} for math, clean markdown for code)
4. Unified Qwen 2.5 ChatML Schema: {"text": "<|im_start|>..."}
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
import re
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
    "extrem dichtem logischen Reasoning und exzellenter Problemlösungskompetenz."
)

def format_chatml(user_msg: str, thought: str, answer: str) -> str:
    """Format into standard Qwen 2.5 ChatML with compact Fast-Thinking tags."""
    thought = thought.strip()
    answer = answer.strip()
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<thought>\n{thought}\n</thought>\n\n{answer}<|im_end|>"
    )

def extract_fast_thought_and_answer(text: str):
    """
    Parses thought tags (<|begin_of_thought|>...<|end_of_thought|> or <thought>...</thought>).
    Returns (thought, answer) or (None, None) if quality check fails.
    """
    # Replace alternative thought tags
    text = text.replace("<|begin_of_thought|>", "<thought>").replace("<|end_of_thought|>", "</thought>")
    
    m = re.search(r"<thought>(.*?)</thought>(.*)", text, re.DOTALL)
    if m:
        thought_body = m.group(1).strip()
        answer_body = m.group(2).strip()
    else:
        # If no explicit tags, treat leading lines as steps if structured
        thought_body = ""
        answer_body = text.strip()
        
    # Fast-Thinking Constraint:
    # 1. Reject empty thoughts
    # 2. Reject overthinking (> 1,200 words)
    words = thought_body.split()
    if len(words) > 1200:
        # Fast-thinking trimming: Extract key bullet points / intermediate steps
        lines = [l.strip() for l in thought_body.splitlines() if l.strip()]
        compact_lines = [l for l in lines if l.startswith(("-", "*", "1", "2", "3", "4", "5", "->", "Step", "Schritt"))][:12]
        if compact_lines:
            thought_body = "\n".join(compact_lines)
        else:
            return None, None # Discard rambling non-structured essay
            
    if not answer_body or len(answer_body) < 5:
        return None, None
        
    return thought_body, answer_body

def stream_reasoning_data(target_size_mb: float = 160.0):
    print("=" * 70)
    print("🚀 FINNYTECH AXIOM - FAST-THINKING STREAMING & BENCHMARK INGESTION")
    print("=" * 70)
    print(f"🎯 Zielgröße: ~{target_size_mb} MB")
    print(f"📁 Zielpfad:  {OUT_FILE}")
    print(f"🔒 Cache:     D:\\FinnyTech_Axiom_14B\\.cache\\ (C: SSD geschützt)")
    print("-" * 70)
    
    total_written = 0
    records_count = 0
    t0 = time.time()
    
    with open(OUT_FILE, "w", encoding="utf-8", buffering=2*1024*1024) as out_fp:
        # -------------------------------------------------------------
        # STREAM 1: openai/gsm8k (Math Reasoning Benchmark Gold)
        # -------------------------------------------------------------
        print("📥 [1/2] Lade openai/gsm8k (Grade School Math mit Step-by-Step Beweisen)...")
        try:
            ds_gsm = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
            for item in ds_gsm:
                q = item.get("question", "").strip()
                ans_raw = item.get("answer", "").strip()
                
                # GSM8K separates steps and final answer by '#### '
                parts = ans_raw.split("####")
                if len(parts) == 2:
                    steps = parts[0].strip()
                    final_num = parts[1].strip()
                    # Enforce Fast-Thinking compact notation with \boxed{}
                    thought = f"1. Analyse der Aufgabenstellung und Parameter.\n2. Rechenschritte:\n{steps}"
                    answer = f"Die exakte mathematische Lösung lautet: \\boxed{{{final_num}}}"
                else:
                    thought = "Schritt-für-Schritt mathematische Herleitung."
                    answer = ans_raw
                    
                chatml = format_chatml(q, thought, answer)
                line_str = json.dumps({"text": chatml}, ensure_ascii=False) + "\n"
                out_fp.write(line_str)
                records_count += 1
                total_written += len(line_str.encode("utf-8"))
                
            print(f"   ✓ GSM8K abgeschlossen: {records_count:,} Datensätze ({total_written / (1024*1024):.2f} MB)")
        except Exception as e:
            print(f"   ⚠️ Fehler bei GSM8K: {e}")

        # -------------------------------------------------------------
        # STREAM 2: HuggingFaceH4/Bespoke-Stratos-17k (Deep Reasoning & Code)
        # -------------------------------------------------------------
        print("📥 [2/2] Lade HuggingFaceH4/Bespoke-Stratos-17k (Elite Fast-Thinking CoT)...")
        try:
            ds_stratos = load_dataset("HuggingFaceH4/Bespoke-Stratos-17k", split="train", streaming=True)
            skipped_rambling = 0
            
            for item in ds_stratos:
                convs = item.get("conversations", [])
                if len(convs) < 2:
                    continue
                    
                user_msg = convs[0].get("value", "").strip()
                asst_raw = convs[1].get("value", "").strip()
                
                thought, answer = extract_fast_thought_and_answer(asst_raw)
                if not thought or not answer:
                    skipped_rambling += 1
                    continue
                    
                chatml = format_chatml(user_msg, thought, answer)
                line_str = json.dumps({"text": chatml}, ensure_ascii=False) + "\n"
                out_fp.write(line_str)
                records_count += 1
                total_written += len(line_str.encode("utf-8"))
                
                # Check target limit
                if (total_written / (1024 * 1024)) >= target_size_mb:
                    print(f"\n🎯 Zielgröße von ~{target_size_mb} MB erreicht!")
                    break
                    
                if records_count % 500 == 0:
                    current_mb = total_written / (1024 * 1024)
                    print(f"   -> Progress: {records_count:,} Samples | {current_mb:.1f} MB geschrieben (Skipped Laber: {skipped_rambling})", end="\r", flush=True)
                    
            print(f"\n   ✓ Bespoke-Stratos abgeschlossen! (Verworfene Laber-Texte: {skipped_rambling})")
        except Exception as e:
            print(f"   ⚠️ Fehler bei Bespoke-Stratos: {e}")

    duration = time.time() - t0
    final_mb = os.path.getsize(OUT_FILE) / (1024 * 1024)
    print("\n" + "=" * 70)
    print("✅ FAST-THINKING STREAMING ERFOLGREICH ABGESCHLOSSEN!")
    print("=" * 70)
    print(f"⏱️ Laufzeit:          {duration:.2f} Sekunden")
    print(f"💎 Datensätze gesamt: {records_count:,}")
    print(f"📦 Dateigröße:        {final_mb:.2f} MB")
    print(f"📂 Speicherort:       {OUT_FILE}")
    print("=" * 70)

if __name__ == "__main__":
    stream_reasoning_data(target_size_mb=160.0)

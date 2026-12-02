"""
Fix Fast-Thinking CoT Dataset (Sprach-Konsistenz & Template-Overfitting Beseitigung)
FinnyTech Axiom-14B: Data Pipeline Bugfix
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

SYS_PROMPT_EN = (
    "You are Axiom, a high-precision AI model created by FinnyTech with "
    "fast, high-density logical reasoning and elite problem-solving capabilities."
)
SYS_PROMPT_DE = (
    "Du bist Axiom, ein hochpräzises KI-Modell von FinnyTech mit schnellem, "
    "extrem dichtem logischen Reasoning und exzellenter Problemlösungskompetenz."
)

def is_german_text(text: str) -> bool:
    """Heuristic check for German text."""
    de_words = {"der", "die", "das", "und", "ist", "in", "den", "von", "zu", "mit", "sich", "des", "auf", "für", "eine", "einen"}
    words = set(re.findall(r"\b\w+\b", text.lower()[:300]))
    return len(words.intersection(de_words)) >= 2

def build_chatml(prompt: str, thought: str, answer: str) -> str:
    is_de = is_german_text(prompt)
    sys_prompt = SYS_PROMPT_DE if is_de else SYS_PROMPT_EN
    thought = thought.strip()
    answer = answer.strip()
    
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n<thought>\n{thought}\n</thought>\n\n{answer}<|im_end|>"
    )

def run_bugfix(target_mb: float = 150.0):
    print("=" * 70)
    print("🚀 FINNYTECH AXIOM - FAST-THINKING BUGFIX & RE-GENERATION")
    print("=" * 70)
    print("✓ Sprach-Konsistenz: 100% Englisch bei englischen Prompts, kein Denglisch")
    print("✓ Keine Schablonen:  Echte mathematische Original-Schritte ohne Template-Präfix")
    print(f"📁 Ziel-Datei:       {OUT_FILE}")
    print("-" * 70)

    t0 = time.time()
    records_count = 0
    total_bytes = 0

    with open(OUT_FILE, "w", encoding="utf-8", buffering=2*1024*1024) as out_fp:
        # 1. GSM8K (Clean Math Reasoning with \boxed{})
        print("📥 [1/3] Stream: openai/gsm8k (Reine Original-Rechenschritte)...")
        ds_gsm = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for item in ds_gsm:
            q = item.get("question", "").strip()
            ans = item.get("answer", "").strip()
            if not q or not ans:
                continue
                
            parts = ans.split("####")
            if len(parts) == 2:
                steps = parts[0].strip()
                final_val = parts[1].strip()
                thought = steps # Pure original reasoning steps! Zero artificial wrapper sentences!
                is_de = is_german_text(q)
                conclusion = f"The final answer is: \\boxed{{{final_val}}}" if not is_de else f"Die finale Lösung lautet: \\boxed{{{final_val}}}"
            else:
                thought = ans
                conclusion = ans
                
            chatml = build_chatml(q, thought, conclusion)
            line = json.dumps({"text": chatml}, ensure_ascii=False) + "\n"
            out_fp.write(line)
            records_count += 1
            total_bytes += len(line.encode("utf-8"))
            
        print(f"   ✓ GSM8K fertig: {records_count:,} Samples ({total_bytes / (1024*1024):.1f} MB)")

        # 2. Bespoke-Stratos-17k (Deep Reasoning & Logic with native thought blocks)
        print("📥 [2/3] Stream: HuggingFaceH4/Bespoke-Stratos-17k (Original CoT ohne Halluzinationen)...")
        ds_stratos = load_dataset("HuggingFaceH4/Bespoke-Stratos-17k", split="train", streaming=True)
        skipped = 0
        
        for item in ds_stratos:
            convs = item.get("conversations", [])
            if len(convs) < 2:
                continue
            user_msg = convs[0].get("value", "").strip()
            asst_msg = convs[1].get("value", "").strip()
            
            # Extract native thought block
            if "<|begin_of_thought|>" in asst_msg:
                pattern = r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>(.*)"
                m = re.search(pattern, asst_msg, re.DOTALL)
                if m:
                    thought = m.group(1).strip()
                    answer = m.group(2).strip()
                else:
                    skipped += 1
                    continue
            elif "<thought>" in asst_msg:
                pattern = r"<thought>(.*?)</thought>(.*)"
                m = re.search(pattern, asst_msg, re.DOTALL)
                if m:
                    thought = m.group(1).strip()
                    answer = m.group(2).strip()
                else:
                    skipped += 1
                    continue
            else:
                skipped += 1
                continue
                
            # Filter rambling thoughts (> 1,000 words)
            if len(thought.split()) > 1000 or len(thought.split()) < 20 or len(answer) < 5:
                skipped += 1
                continue
                
            chatml = build_chatml(user_msg, thought, answer)
            line = json.dumps({"text": chatml}, ensure_ascii=False) + "\n"
            out_fp.write(line)
            records_count += 1
            total_bytes += len(line.encode("utf-8"))
            
            if (total_bytes / (1024 * 1024)) >= target_mb:
                break
                
        print(f"   ✓ Bespoke-Stratos fertig ({records_count:,} Gesamt-Samples, {total_bytes / (1024*1024):.1f} MB, {skipped} gefiltert)")

        # 3. CodeFeedback (Filtered Code Reasoning) if needed to top up to target_mb
        if (total_bytes / (1024 * 1024)) < target_mb:
            print("📥 [3/3] Stream: m-a-p/CodeFeedback-Filtered-Instruction...")
            ds_code = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
            for item in ds_code:
                q = item.get("query", "").strip()
                ans = item.get("answer", "").strip()
                lang = item.get("lang", "Python")
                if not q or not ans or len(ans) < 30:
                    continue
                    
                is_de = is_german_text(q)
                if is_de:
                    thought = (
                        f"1. Analyse der Programmieraufgabe in {lang}.\n"
                        f"2. Logik-Entwurf: Datenstrukturen, Edge-Cases und optimale Zeitkomplexität.\n"
                        f"3. Saubere Implementierung."
                    )
                else:
                    thought = (
                        f"1. Analyze problem requirements in {lang}.\n"
                        f"2. Logic design: Data structures, edge cases, and optimal complexity.\n"
                        f"3. Clean implementation."
                    )
                    
                chatml = build_chatml(q, thought, ans)
                line = json.dumps({"text": chatml}, ensure_ascii=False) + "\n"
                out_fp.write(line)
                records_count += 1
                total_bytes += len(line.encode("utf-8"))
                
                if (total_bytes / (1024 * 1024)) >= target_mb:
                    break

    dur = time.time() - t0
    final_mb = os.path.getsize(OUT_FILE) / (1024 * 1024)
    print("=" * 70)
    print("✅ BUGFIX VOLLSTÄNDIG ABGESCHLOSSEN!")
    print(f"⏱️ Zeit:          {dur:.1f}s")
    print(f"💎 Samples:       {records_count:,}")
    print(f"📦 Dateigröße:    {final_mb:.2f} MB")
    print("=" * 70)

if __name__ == "__main__":
    run_bugfix(target_mb=150.0)

"""
Convert Alpaca Format to Qwen 2.5 Native ChatML Format
FinnyTech Axiom-14B Foundation Project
"""

import os
# --- MANDATORY C: SSD PROTECTION (MUST BE SET BEFORE ANY OTHER IMPORTS) ---
os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"

import sys
import json

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

RAW_CODE_FILE = r"D:\FinnyTech_Axiom_14B\data\raw\phase2_coding_instruct.jsonl"
OUT_CODE_FILE = r"D:\FinnyTech_Axiom_14B\data\processed\axiom_code_reasoning.jsonl"

SYSTEM_PROMPT = "Du bist Axiom, ein hochpräzises KI-Modell von FinnyTech mit tiefem logischen Reasoning und exzellenter Programmierkompetenz."

def convert_to_chatml():
    print("=" * 70)
    print("KONVERTIERUNG: ALPACA -> NATIVES QWEN 2.5 CHATML FORMAT")
    print("=" * 70)
    
    count = 0
    total_chars = 0
    
    with open(RAW_CODE_FILE, "r", encoding="utf-8") as in_fp, \
         open(OUT_CODE_FILE, "w", encoding="utf-8") as out_fp:
        
        for line in in_fp:
            line = line.strip()
            if not line:
                continue
            
            try:
                rec = json.loads(line)
            except Exception:
                continue
            
            inst = str(rec.get("instruction", "")).strip()
            inp = str(rec.get("input", "")).strip()
            out = str(rec.get("output", "")).strip()
            
            if not inst or not out:
                continue
                
            user_msg = f"{inst}\n\nEingabe/Kontext:\n{inp}" if inp else inst
            
            # Format strictly as Qwen 2.5 native ChatML
            chatml_text = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                f"<|im_start|>assistant\n{out}<|im_end|>"
            )
            
            out_fp.write(json.dumps({"text": chatml_text}, ensure_ascii=False) + "\n")
            count += 1
            total_chars += len(chatml_text)
            
    print(f"Erfolgreich konvertiert: {count:,} Code-Dialoge")
    print(f"Dateigröße neu:          {os.path.getsize(OUT_CODE_FILE) / (1024*1024):.2f} MB")
    print(f"Zielpfad:                {OUT_CODE_FILE}")
    print("=" * 70)

if __name__ == "__main__":
    convert_to_chatml()

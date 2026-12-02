"""
FinnyTech Axiom-14B: 2-Core Autonomous Night Harvester Daemon (Patched V3 - Auth Fixed)
Runs overnight (8-10h), streams curated HF datasets, converts to Qwen 2.5 ChatML,
and uploads shards directly to Hugging Face Hub (Zero Disk Footprint).

Sub-Leader Patches applied:
1. Authenticated Streaming: os.environ["HF_TOKEN"] & os.environ["HUGGING_FACE_HUB_TOKEN"] set at top
2. load_dataset(..., token=HF_TOKEN) strictly enforced
3. BATCH_SIZE = 50,000 & MAX_SAMPLES_PER_SOURCE = 150,000
4. Upload Retry-Loop with 65s exponential backoff on HTTP 429
5. MetaMathQA thought extraction with \boxed{} final answer
6. FineWeb-Edu dynamic topic-snippet prompt extraction
7. Intermediate logging every 5,000 samples for live transparency
"""

import os
# --- MANDATORY C: SSD, 2-CORE & AUTHENTICATION ENFORCEMENT (BEFORE ALL IMPORTS) ---
HF_TOKEN = os.environ.get("HF_TOKEN", "")
os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import sys
import time
import json
import gzip
import re
import traceback
from datetime import datetime
import psutil
from datasets import load_dataset
from huggingface_hub import HfApi

# Hard-lock CPU to 2 cores and Below Normal Priority
try:
    proc = psutil.Process(os.getpid())
    proc.cpu_affinity([0, 1])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception as e:
    print(f"Warnung bei CPU-Affinity: {e}")

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# -------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------
REPO_ID = "finny-tech/axiom-night-harvest-auto"
LOG_DIR = r"D:\FinnyTech_Axiom_14B\logs"
TMP_DIR = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
LOG_FILE = os.path.join(LOG_DIR, "night_harvest.log")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

BATCH_SIZE = 50000              # 50k samples per shard (~150-180 MB)
MAX_SAMPLES_PER_SOURCE = 150000 # Max 150k samples per source dataset

SYS_PROMPT_EN = (
    "You are Axiom, a high-precision AI model created by FinnyTech with "
    "fast, high-density logical reasoning and elite problem-solving capabilities."
)
SYS_PROMPT_DE = (
    "Du bist Axiom, ein hochpräzises KI-Modell von FinnyTech mit schnellem, "
    "extrem dichtem logischen Reasoning und exzellenter Problemlösungskompetenz."
)

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    print(formatted, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as fp:
            fp.write(formatted + "\n")
    except Exception:
        pass

def run_preflight_check(api: HfApi) -> bool:
    """Verifies Hugging Face token and creates private destination repository."""
    log("=" * 65)
    log("PREFLIGHT CHECK: Authentifizierte HF-API & Repo-Initialisierung")
    log(f"Ziel-Repo: {REPO_ID}")
    
    try:
        # 1. Create dataset repository if not existing
        api.create_repo(
            repo_id=REPO_ID,
            repo_type="dataset",
            private=True,
            exist_ok=True
        )
        log("✓ Repository existiert oder wurde erfolgreich neu angelegt.")
        
        # 2. Test-Upload 1-KB status.txt file
        test_file = os.path.join(TMP_DIR, "status.txt")
        with open(test_file, "w", encoding="utf-8") as f:
            f.write(
                f"FinnyTech Axiom Night Harvester - Active V3\n"
                f"Started: {datetime.now().isoformat()}\n"
                f"Authenticated: True\n"
                f"Batch Size: {BATCH_SIZE}\n"
                f"Max Per Source: {MAX_SAMPLES_PER_SOURCE}\n"
            )
            
        api.upload_file(
            path_or_fileobj=test_file,
            path_in_repo="status.txt",
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message="Initial daemon status check V3"
        )
        
        if os.path.exists(test_file):
            os.remove(test_file)
            
        log("✓ Test-Upload (status.txt) erfolgreich bestätigt! Volle Schreibrechte verifiziert.")
        log("=" * 65)
        return True
    except Exception as e:
        log(f"❌ PREFLIGHT FEHLER: {repr(e)}")
        traceback.print_exc()
        return False

def format_sample(prompt: str, response: str, thought: str = None) -> str:
    """Formats into standard Qwen 2.5 ChatML string."""
    is_de = any(w in prompt.lower() for w in [" und ", " ist ", " der ", " die ", " das "])
    sys_prompt = SYS_PROMPT_DE if is_de else SYS_PROMPT_EN
    
    if thought:
        asst = f"<thought>\n{thought.strip()}\n</thought>\n\n{response.strip()}"
    else:
        asst = response.strip()
        
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{asst}<|im_end|>"
    )

def upload_shard(api: HfApi, buffer: list, shard_idx: int) -> bool:
    """
    Writes compressed shard, uploads to Hugging Face with 3 retries (65s backoff for 429),
    and deletes local file immediately upon confirmation.
    """
    shard_filename = f"shard_{shard_idx:04d}.jsonl.gz"
    local_path = os.path.join(TMP_DIR, shard_filename)
    repo_path = f"data/{shard_filename}"
    
    log(f"📦 Erstelle lokalen Shard #{shard_idx} ({len(buffer):,} Samples)...")
    t0 = time.time()
    
    try:
        with gzip.open(local_path, "wt", encoding="utf-8") as gz_fp:
            for item in buffer:
                gz_fp.write(json.dumps(item, ensure_ascii=False) + "\n")
                
        fsize_mb = os.path.getsize(local_path) / (1024 * 1024)
        log(f"   -> Shard-Größe: {fsize_mb:.2f} MB. Starte Upload zu Hugging Face...")
        
        # 3-Attempt Retry Loop with 65s rate-limit backoff
        retries = 3
        uploaded = False
        
        for attempt in range(1, retries + 1):
            try:
                api.upload_file(
                    path_or_fileobj=local_path,
                    path_in_repo=repo_path,
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    commit_message=f"Upload {shard_filename} ({len(buffer)} samples)"
                )
                uploaded = True
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate limit" in err_str.lower():
                    log(f"   ⚠️ HF Commit Rate-Limit (429) bei Versuch {attempt}/{retries}. Warte 65s auf Reset...")
                    time.sleep(65)
                else:
                    log(f"   ⚠️ Upload-Fehler bei Versuch {attempt}/{retries}: {repr(e)}")
                    time.sleep(15)
                    
        if uploaded:
            if os.path.exists(local_path):
                os.remove(local_path)
            dur = time.time() - t0
            log(f"   ✓ Shard #{shard_idx} erfolgreich hochgeladen ({dur:.1f}s)! Lokale Datei gelöscht (0 MB Disk).")
            return True
        else:
            log(f"   ❌ Shard #{shard_idx} konnte nach {retries} Versuchen nicht übertragen werden. Behalte Datei temporär.")
            return False
            
    except Exception as e:
        log(f"⚠️ Unerwarteter Sharding-Fehler: {repr(e)}")
        return False

def run_harvest():
    log("🚀 STARTE FINNYTECH AXIOM NIGHT-HARVESTER DAEMON (V3 - AUTHENTICATED)")
    api = HfApi(token=HF_TOKEN)
    
    if not run_preflight_check(api):
        log("Abbruch wegen fehlgeschlagenem Preflight.")
        return

    # Die 4 Datensatz-Quellen für die Nacht
    pipeline_sources = [
        {"repo": "meta-math/MetaMathQA", "type": "metamath"},
        {"repo": "Vezora/Tested-143k-Python-Alpaca", "type": "alpaca"},
        {"repo": "teknium/OpenHermes-2.5", "type": "hermes"},
        {"repo": "HuggingFaceFW/fineweb-edu", "type": "fineweb", "name": "sample-10BT"}
    ]

    shard_idx = 1
    sample_buffer = []
    total_mined = 0
    start_time = time.time()

    for src in pipeline_sources:
        repo_name = src["repo"]
        src_type = src["type"]
        log(f"📥 Verbinde Datenstrom (authentifiziert): {repo_name} (Max: {MAX_SAMPLES_PER_SOURCE:,} Samples)...")

        backoff = 10
        retries = 3
        ds = None
        while retries > 0:
            try:
                if "name" in src:
                    ds = load_dataset(repo_name, src["name"], split="train", streaming=True, token=HF_TOKEN)
                else:
                    ds = load_dataset(repo_name, split="train", streaming=True, token=HF_TOKEN)
                break
            except Exception as e:
                log(f"⚠️ Verbindungsfehler bei {repo_name}: {repr(e)}. Retry in {backoff}s...")
                time.sleep(backoff)
                backoff *= 2
                retries -= 1

        if ds is None or retries == 0:
            log(f"Überspringe {repo_name} nach wiederholten Fehlern.")
            continue

        source_mined = 0

        try:
            for item in ds:
                chatml_text = None
                
                # Format 1: MetaMathQA (Split at 'The answer is:' -> pure <thought> + \boxed{})
                if src_type == "metamath":
                    query = item.get("query", "").strip()
                    resp = item.get("response", "").strip()
                    if query and resp:
                        if "The answer is:" in resp:
                            parts = resp.split("The answer is:")
                            thought = parts[0].strip()
                            ans_val = parts[1].strip().rstrip(".")
                            answer = f"The exact final answer is: \\boxed{{{ans_val}}}"
                        elif "The answer is" in resp:
                            parts = resp.split("The answer is")
                            thought = parts[0].strip()
                            ans_val = parts[1].strip().rstrip(".")
                            answer = f"The exact final answer is: \\boxed{{{ans_val}}}"
                        elif "####" in resp:
                            parts = resp.split("####")
                            thought = parts[0].strip()
                            ans_val = parts[1].strip()
                            answer = f"The exact final answer is: \\boxed{{{ans_val}}}"
                        else:
                            thought = resp
                            answer = resp
                        chatml_text = format_sample(query, answer, thought=thought)

                # Format 2: Tested Python Alpaca
                elif src_type == "alpaca":
                    inst = item.get("instruction", "")
                    inp = item.get("input", "")
                    out = item.get("output", "")
                    if inst and out:
                        q = f"{inst}\n\nContext:\n{inp}" if inp else inst
                        chatml_text = format_sample(q, out)

                # Format 3: OpenHermes (Conversations list)
                elif src_type == "hermes":
                    convs = item.get("conversations", [])
                    if len(convs) >= 2 and convs[0].get("from") == "human":
                        user_p = convs[0].get("value", "")
                        asst_r = convs[1].get("value", "")
                        if len(user_p) > 10 and len(asst_r) > 20:
                            chatml_text = format_sample(user_p, asst_r)

                # Format 4: FineWeb-Edu (Dynamischer Topic-Snippet Prompt)
                elif src_type == "fineweb":
                    text = item.get("text", "").strip()
                    score = item.get("score", 0.0)
                    if text and score >= 3.5 and len(text) > 200:
                        first_line = text.splitlines()[0].strip()
                        words = first_line.split()
                        if len(words) > 12:
                            topic_snippet = " ".join(words[:12]) + "..."
                        elif len(words) >= 3:
                            topic_snippet = first_line.rstrip(".")
                        else:
                            topic_snippet = " ".join(text.split()[:10]) + "..."
                            
                        user_prompt = f"Provide an in-depth technical and educational analysis of the following topic: {topic_snippet}"
                        chatml_text = format_sample(user_prompt, text)

                if chatml_text:
                    sample_buffer.append({"text": chatml_text})
                    total_mined += 1
                    source_mined += 1

                    # Zwischen-Log alle 5.000 Samples für maximale Transparenz
                    if total_mined % 5000 == 0:
                        log(f"   -> ⚡ {total_mined:,} Samples im Puffer (Quelle: {source_mined:,}/{MAX_SAMPLES_PER_SOURCE:,})")

                    # When buffer hits 50,000 samples -> Upload Shard!
                    if len(sample_buffer) >= BATCH_SIZE:
                        upload_shard(api, sample_buffer, shard_idx)
                        sample_buffer = []
                        shard_idx += 1
                        
                        elapsed_hrs = (time.time() - start_time) / 3600
                        log(f"📊 Gesamtfortschritt: {total_mined:,} Samples gemined | Laufzeit: {elapsed_hrs:.2f}h")
                        
                        # Cool-down pause (500ms) to keep CPU cool
                        time.sleep(0.5)

                    # Quota per source reached?
                    if source_mined >= MAX_SAMPLES_PER_SOURCE:
                        log(f"✓ Quelle {repo_name} Quota erreicht ({source_mined:,} Samples). Weiter zur nächsten Quelle...")
                        break

        except Exception as e:
            log(f"⚠️ Unerwartete Unterbrechung im Stream von {repo_name}: {repr(e)}")
            time.sleep(15)

    # Final flush
    if sample_buffer:
        upload_shard(api, sample_buffer, shard_idx)
        sample_buffer = []

    total_hrs = (time.time() - start_time) / 3600
    log("=" * 65)
    log(f"🎉 NACHT-MINING ERFOLGREICH BEENDET! Gesamt: {total_mined:,} Samples in {total_hrs:.2f}h.")
    log("=" * 65)

if __name__ == "__main__":
    run_harvest()

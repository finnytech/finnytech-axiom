"""FinnyTech Axiom-14B Cloud Mega Harvester"""
import argparse
import os

ROOT = "/mnt/workspace" if os.path.exists("/mnt/workspace") else r"D:\FinnyTech_Axiom_14B"

def _load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except Exception:
        pass
    if not os.environ.get("HF_TOKEN"):
        p = os.path.join(ROOT, ".env")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())

_load_env()
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

os.environ["HF_HOME"] = os.path.join(ROOT, ".cache", "huggingface")
os.environ["HF_DATASETS_CACHE"] = os.path.join(ROOT, ".cache", "datasets")
os.environ["TORCH_HOME"] = os.path.join(ROOT, ".cache", "torch")
os.environ["TMPDIR"] = os.path.join(ROOT, ".cache", "tmp")
os.environ["TEMP"] = os.path.join(ROOT, ".cache", "tmp")
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time, json, gzip
from datetime import datetime
from datasets import load_dataset
from huggingface_hub import HfApi

LOG_DIR = os.path.join(ROOT, "logs")
TMP_DIR = os.path.join(ROOT, ".cache", "tmp")
PROC_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

REPO_ID = "finny-tech/axiom-mega-harvest"
BATCH_SIZE = 100000
MAX_SAMPLES_PER_SOURCE = 500000
SYS_PROMPT = ("You are Axiom, a high-precision AI by FinnyTech with fast, "
              "high-density logical reasoning and elite problem solving.")

def log(m):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    s = f"[{ts}] {m}"
    print(s, flush=True)
    with open(os.path.join(LOG_DIR, "cloud_mega_harvester.log"), "a", encoding="utf-8") as f:
        f.write(s + "\n")

SOURCES = [
    ("meta-math/MetaMathQA", None, "metamath", 800000),
    ("HuggingFaceH4/Bespoke-Stratos-17k", None, "bespoke", 17000),
    ("m-a-p/CodeFeedback-Filtered-Instruction", None, "codefeedback", 150000),
    ("teknium/OpenHermes-2.5", None, "hermes", 1000000),
    ("Open-Orca/OpenOrca", None, "orca", 1000000),
    ("HuggingFaceFW/fineweb-edu", "sample-100BT", "fineweb", 2000000),
    ("bigcode/starcoderdata", None, "starcoder", 2000000),
    ("HuggingFaceTB/cosmopedia", None, "cosmopedia", 2000000),
    ("gsm8k", "main", "gsm8k", 7500),
]

def format_sample(prompt, response, thought=None):
    if thought:
        asst = f"<thought>\n{thought.strip()}\n</thought>\n\n{response.strip()}"
    else:
        asst = response.strip()
    return (f"<​|im_start|>system\n{SYS_PROMPT}<​|im_end|>\n"
            f"<​|im_start|>user\n{prompt.strip()}<​|im_end|>\n"
            f"<​|im_start|>assistant\n{asst}<​|im_end|>")

def to_chatml(stype, item):
    if stype == "metamath":
        q = item.get("query", "").strip()
        r = item.get("response", "").strip()
        if not (q and r): return None
        if "The answer is:" in r or "The answer is" in r:
            sep = "The answer is:" if "The answer is:" in r else "The answer is"
            parts = r.split(sep, 1)
            thought = parts[0].strip()
            val = parts[1].strip().rstrip(".")
            ans = f"The exact final answer is: \\boxed{{{val}}}"
        elif "####" in r:
            a, b = r.split("####", 1)
            thought, val = a.strip(), b.strip()
            ans = f"The exact final answer is: \\boxed{{{val}}}"
        else:
            thought, ans = r, r
        return format_sample(q, ans, thought=thought)
    if stype == "bespoke":
        rp = item.get("problem", "").strip()
        rc = item.get("chosen", "").strip()
        if rp and rc: return format_sample(rp, rc)
        return None
    if stype in ("codefeedback",):
        inst = item.get("instruction", "").strip() or item.get("query", "").strip()
        out = item.get("answer", "").strip() or item.get("output", "").strip() or item.get("response", "").strip()
        if inst and out: return format_sample(inst, out)
        return None
    if stype == "hermes":
        convs = item.get("conversations", [])
        if len(convs) >= 2 and convs[0].get("from") == "human":
            u = convs[0].get("value", "").strip()
            a = convs[1].get("value", "").strip()
            if len(u) > 10 and len(a) > 20: return format_sample(u, a)
        return None
    if stype == "orca":
        q = item.get("question", "").strip()
        r = item.get("response", "").strip()
        if q and r and len(r) > 30: return format_sample(q, r)
        return None
    if stype == "fineweb":
        text = item.get("text", "").strip()
        if text and len(text) > 300:
            first = " ".join(text.split()[:14])
            prompt = f"Provide an in-depth technical and educational analysis of: {first}..."
            return format_sample(prompt, text)
        return None
    if stype == "starcoder":
        content = item.get("content", "").strip() or item.get("text", "").strip()
        if content and len(content) > 200:
            prompt = "Explain and improve the following code."
            return format_sample(prompt, content)
        return None
    if stype == "cosmopedia":
        text = item.get("text", "").strip()
        if text and len(text) > 300:
            first = " ".join(text.split()[:14])
            prompt = f"Provide an in-depth educational explanation of: {first}..."
            return format_sample(prompt, text)
        return None
    if stype == "gsm8k":
        q = item.get("question", "").strip()
        a = item.get("answer", "").strip()
        if q and a: return format_sample(q, a)
        return None
    return None

def stream_source(repo, name, stype, cap):
    log(f"CONNECT {repo} ({stype}) cap={cap:,}")
    try:
        if name:
            ds = load_dataset(repo, name, split="train", streaming=True, token=HF_TOKEN)
        else:
            ds = load_dataset(repo, split="train", streaming=True, token=HF_TOKEN)
    except Exception as e:
        try:
            ds = load_dataset(repo, split="train", streaming=True, token=HF_TOKEN)
        except Exception as e2:
            log(f"FAIL {repo}: {e2}")
            return
    mined = 0
    buffer = []
    shard = 1
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    for item in ds:
        if mined >= cap: break
        chatml = to_chatml(stype, item)
        if chatml:
            buffer.append({"text": chatml})
            mined += 1
            if len(buffer) >= BATCH_SIZE:
                sh = f"shard_{stype}_{shard:05d}.jsonl.gz"
                lp = os.path.join(TMP_DIR, sh)
                with gzip.open(lp, "wt", encoding="utf-8") as gz:
                    for b in buffer: gz.write(json.dumps(b, ensure_ascii=False) + "\n")
                try:
                    api.upload_file(path_or_fileobj=lp, path_in_repo=f"data/{sh}",
                                    repo_id=REPO_ID, repo_type="dataset",
                                    commit_message=f"upload {sh}")
                except Exception as e:
                    log(f"UPLOAD ERR {sh}: {e}")
                if os.path.exists(lp): os.remove(lp)
                buffer = []
                shard += 1
                if mined % 50000 == 0: log(f"  {stype}: {mined:,}/{cap:,}")
    if buffer:
        sh = f"shard_{stype}_{shard:05d}.jsonl.gz"
        lp = os.path.join(TMP_DIR, sh)
        with gzip.open(lp, "wt", encoding="utf-8") as gz:
            for b in buffer: gz.write(json.dumps(b, ensure_ascii=False) + "\n")
        try:
            api.upload_file(path_or_fileobj=lp, path_in_repo=f"data/{sh}",
                            repo_id=REPO_ID, repo_type="dataset", commit_message=f"upload {sh}")
        except Exception as e:
            log(f"UPLOAD ERR {sh}: {e}")
        if os.path.exists(lp): os.remove(lp)
    log(f"DONE {stype}: {mined:,}")

def run(target_gb):
    log("START CLOUD MEGA HARVESTER 8-CORE")
    target_bytes = int(target_gb * (1024 ** 3))
    api = HfApi(token=HF_TOKEN)
    harvested_bytes = 0
    for repo, name, stype, cap in SOURCES:
        if harvested_bytes >= target_bytes: break
        eff_cap = min(cap, MAX_SAMPLES_PER_SOURCE)
        stream_source(repo, name, stype, eff_cap)
        harvested_bytes += eff_cap * 300
    log(f"TARGET REACHED OR SOURCES EXHAUSTED: {target_gb} GB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-gb", type=float, default=20.0)
    args = parser.parse_args()
    run(args.target_gb)

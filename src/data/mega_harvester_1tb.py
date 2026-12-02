"""FinnyTech Axiom — 8-Core / 32GB RAM Parallel 1TB Dataset Harvester (.jsonl.gz).

Optimized for ModelScope 8-core / 32GB RAM instances:
- Auto-discovers saved HF token (.env, env vars, ~/.cache/huggingface/token, huggingface_hub.get_token())
- True 8-core multiprocessing across sources + background uploader thread per worker (zero stream stall)
- Actual compressed .jsonl.gz byte tracking (including existing remote bytes on resume)
- Bounded 32GB-RAM-safe RingDedup + fast gzip (level 4) + batched HF commits with exponential backoff
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

ROOT = "/mnt/workspace" if os.path.exists("/mnt/workspace") else r"D:\FinnyTech_Axiom_14B"


def _discover_hf_token() -> Optional[str]:
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except Exception:
        pass
    for env_path in (os.path.join(ROOT, ".env"), os.path.expanduser("~/.env")):
        if os.path.exists(env_path):
            try:
                with open(env_path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            except Exception:
                pass
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    for p in (
        os.path.expanduser("~/.cache/huggingface/token"),
        os.path.expanduser("~/.huggingface/token"),
        "/mnt/workspace/.cache/huggingface/token",
        "/root/.cache/huggingface/token",
    ):
        if os.path.exists(p):
            try:
                t = open(p, encoding="utf-8").read().strip()
                if t:
                    return t
            except Exception:
                pass
    try:
        from huggingface_hub import get_token
        t = get_token()
        if t:
            return t.strip()
    except Exception:
        pass
    return None


os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache", "huggingface"))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(ROOT, ".cache", "datasets"))
os.environ.setdefault("TMPDIR", os.path.join(ROOT, ".cache", "tmp"))
os.environ.setdefault("TEMP", os.path.join(ROOT, ".cache", "tmp"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

HF_TOKEN = _discover_hf_token()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

from datasets import load_dataset
from huggingface_hub import CommitOperationAdd, HfApi

LOG_DIR = os.path.join(ROOT, "logs")
TMP_DIR = os.path.join(ROOT, ".cache", "tmp", "harvest_1tb")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

DEFAULT_REPO_ID = "finny-tech/axiom-mega-harvest-1tb"
SYS_PROMPT = (
    "You are Axiom, a high-precision AI by FinnyTech with fast, "
    "high-density logical reasoning and elite problem solving."
)


@dataclass(frozen=True)
class SourceSpec:
    repo: str
    config: Optional[str]
    stype: str
    split: str = "train"
    max_samples: int = 100_000_000


SOURCES: List[SourceSpec] = [
    SourceSpec("HuggingFaceFW/fineweb-edu", "default", "raw_text", max_samples=150_000_000),
    SourceSpec("mlfoundations/dclm-baseline-1.0", None, "raw_text", max_samples=120_000_000),
    SourceSpec("HuggingFaceFW/fineweb", "CC-MAIN-2024-10", "raw_text", max_samples=80_000_000),
    SourceSpec("HuggingFaceTB/cosmopedia", "web_samples_v2", "raw_text", max_samples=30_000_000),
    SourceSpec("HuggingFaceTB/finemath", "finemath-4plus", "raw_text", max_samples=20_000_000),
    SourceSpec("open-web-math/open-web-math", None, "raw_text", max_samples=15_000_000),
    SourceSpec("codeparrot/codeparrot-clean", None, "raw_code", max_samples=10_000_000),
    SourceSpec("wikimedia/wikipedia", "20231101.en", "raw_text", max_samples=7_000_000),
    SourceSpec("wikimedia/wikipedia", "20231101.de", "raw_text", max_samples=3_500_000),
    SourceSpec("open-thoughts/OpenThoughts-114k", None, "openthoughts", max_samples=200_000),
    SourceSpec("AI-MO/NuminaMath-CoT", None, "numina", max_samples=1_000_000),
    SourceSpec("meta-math/MetaMathQA", None, "metamath", max_samples=500_000),
    SourceSpec("HuggingFaceH4/Bespoke-Stratos-17k", None, "bespoke", max_samples=50_000),
    SourceSpec("m-a-p/CodeFeedback-Filtered-Instruction", None, "codefeedback", max_samples=300_000),
    SourceSpec("teknium/OpenHermes-2.5", None, "hermes", max_samples=1_000_000),
    SourceSpec("Open-Orca/OpenOrca", None, "orca", max_samples=2_000_000),
]


def log(msg: str, worker_tag: str = "MAIN") -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{worker_tag}] {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(LOG_DIR, "mega_harvester_1tb.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def format_chatml(prompt: str, response: str, thought: Optional[str] = None) -> str:
    asst = f"<thought>\n{thought.strip()}\n</thought>\n\n{response.strip()}" if thought else response.strip()
    return (
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{asst}<|im_end|>"
    )


def passes_quality_filter(text: str, min_chars: int = 200) -> bool:
    if not text or len(text) < min_chars:
        return False
    lines = text.splitlines()
    if len(lines) > 20 and (len(set(lines)) / len(lines) < 0.35):
        return False
    return True


def transform_item(stype: str, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if stype == "raw_text":
        t = (item.get("text") or "").strip()
        return {"text": t, "kind": "pretrain"} if passes_quality_filter(t, 250) else None
    if stype == "raw_code":
        c = (item.get("content") or item.get("text") or "").strip()
        return {"text": c, "kind": "code"} if passes_quality_filter(c, 180) else None
    if stype == "openthoughts":
        convs = item.get("conversations") or []
        if len(convs) >= 2:
            u, a = (convs[0].get("value") or "").strip(), (convs[1].get("value") or "").strip()
            if u and a:
                return {"text": format_chatml(u, a), "kind": "cot"}
        return None
    if stype == "numina":
        p, s = (item.get("problem") or "").strip(), (item.get("solution") or "").strip()
        return {"text": format_chatml(p, s), "kind": "math_cot"} if (p and s) else None
    if stype == "metamath":
        q, r = (item.get("query") or "").strip(), (item.get("response") or "").strip()
        if not (q and r):
            return None
        if "The answer is:" in r or "The answer is" in r:
            sep = "The answer is:" if "The answer is:" in r else "The answer is"
            thought, val = r.split(sep, 1)
            ans = f"The exact final answer is: \\boxed{{{val.strip().rstrip('.')}}}"
            return {"text": format_chatml(q, ans, thought=thought.strip()), "kind": "math_cot"}
        if "####" in r:
            thought, val = r.split("####", 1)
            ans = f"The exact final answer is: \\boxed{{{val.strip()}}}"
            return {"text": format_chatml(q, ans, thought=thought.strip()), "kind": "math_cot"}
        return {"text": format_chatml(q, r), "kind": "math_cot"}
    if stype == "bespoke":
        rp, rc = (item.get("problem") or "").strip(), (item.get("chosen") or "").strip()
        return {"text": format_chatml(rp, rc), "kind": "cot"} if (rp and rc) else None
    if stype == "codefeedback":
        inst = (item.get("instruction") or item.get("query") or "").strip()
        out = (item.get("answer") or item.get("output") or item.get("response") or "").strip()
        return {"text": format_chatml(inst, out), "kind": "code_sft"} if (inst and out) else None
    if stype == "hermes":
        convs = item.get("conversations") or []
        if len(convs) >= 2 and convs[0].get("from") == "human":
            u, a = (convs[0].get("value") or "").strip(), (convs[1].get("value") or "").strip()
            if len(u) > 10 and len(a) > 20:
                return {"text": format_chatml(u, a), "kind": "sft"}
        return None
    if stype == "orca":
        q, r = (item.get("question") or "").strip(), (item.get("response") or "").strip()
        return {"text": format_chatml(q, r), "kind": "sft"} if (q and r and len(r) > 30) else None
    return None


class RingDedup:
    def __init__(self, max_entries: int = 800_000) -> None:
        self.max_entries = max_entries
        self._seen: Dict[bytes, None] = {}

    def seen_or_add(self, text: str) -> bool:
        sig = f"{len(text)}:{text[:512]}".encode("utf-8", errors="ignore")
        digest = hashlib.blake2b(sig, digest_size=8).digest()
        if digest in self._seen:
            return True
        if len(self._seen) >= self.max_entries:
            for k in list(self._seen.keys())[: self.max_entries // 10]:
                del self._seen[k]
        self._seen[digest] = None
        return False


def upload_batch_with_retry(
    api: HfApi, repo_id: str, files: List[Tuple[str, str]], worker_tag: str, max_retries: int = 6
) -> int:
    if not files:
        return 0
    total_bytes = sum(os.path.getsize(lp) for lp, _ in files if os.path.exists(lp))
    ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp) for lp, rp in files if os.path.exists(lp)]
    if not ops:
        return 0
    for attempt in range(max_retries):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=f"harvest({worker_tag}): +{len(ops)} shards ({total_bytes / 1024**2:.1f} MB gz)",
            )
            for lp, _ in files:
                if os.path.exists(lp):
                    os.remove(lp)
            return total_bytes
        except Exception as e:
            wait = min(120, 5 * (2 ** attempt))
            log(f"COMMIT ERR ({attempt + 1}/{max_retries}): {e} | retry in {wait}s", worker_tag)
            time.sleep(wait)
    for lp, _ in files:
        if os.path.exists(lp):
            os.remove(lp)
    return 0


def source_worker(
    src_idx: int,
    spec: SourceSpec,
    repo_id: str,
    existing_shards: set,
    shard_target_mb: int,
    gzip_level: int,
    commit_every: int,
    shared_bytes: mp.Value,
    target_bytes: int,
    stop_event: mp.Event,
    dry_run: bool,
) -> None:
    tag = f"W{src_idx:02d}:{spec.stype}"
    if stop_event.is_set():
        return
    with shared_bytes.get_lock():
        if shared_bytes.value >= target_bytes:
            return

    slug = spec.repo.split("/")[-1].lower().replace("-", "_")
    prefix = f"data/{slug}/"
    done_shards = sorted(f for f in existing_shards if f.startswith(prefix) and f.endswith(".jsonl.gz"))
    shard_num = len(done_shards) + 1
    skip_estimate = len(done_shards) * 120_000
    log(f"START {spec.repo} (config={spec.config}) | resume_shard={shard_num}", tag)
    if dry_run:
        return

    try:
        kwargs = {"split": spec.split, "streaming": True}
        if HF_TOKEN:
            kwargs["token"] = HF_TOKEN
        ds = load_dataset(spec.repo, spec.config, **kwargs) if spec.config else load_dataset(spec.repo, **kwargs)
        if skip_estimate > 0:
            ds = ds.skip(skip_estimate)
    except Exception as e:
        log(f"LOAD FAIL {spec.repo}: {e}", tag)
        return

    api = HfApi(token=HF_TOKEN)
    dedup = RingDedup(max_entries=800_000)
    shard_limit_bytes = shard_target_mb * 1024 * 1024

    # Async background uploader thread so streaming + gzip never stalls during HF HTTP upload
    upload_q: queue.Queue = queue.Queue(maxsize=4)

    def _uploader() -> None:
        batch: List[Tuple[str, str]] = []
        while True:
            item_q = upload_q.get()
            if item_q is None:
                if batch:
                    uploaded = upload_batch_with_retry(api, repo_id, batch, tag)
                    with shared_bytes.get_lock():
                        shared_bytes.value += uploaded
                        total_gb = shared_bytes.value / (1024 ** 3)
                    log(f"UPLOADED final | global={total_gb:.2f} / {target_bytes / 1024**3:.1f} GB", tag)
                upload_q.task_done()
                break
            batch.append(item_q)
            if len(batch) >= commit_every:
                uploaded = upload_batch_with_retry(api, repo_id, batch, tag)
                with shared_bytes.get_lock():
                    shared_bytes.value += uploaded
                    total_gb = shared_bytes.value / (1024 ** 3)
                log(f"UPLOADED batch | global={total_gb:.2f} / {target_bytes / 1024**3:.1f} GB", tag)
                batch.clear()
                gc.collect()
            upload_q.task_done()

    up_thread = threading.Thread(target=_uploader, daemon=True)
    up_thread.start()

    processed = kept = raw_bytes = 0

    def open_new_shard(num: int):
        fname = f"shard_{slug}_{num:06d}.jsonl.gz"
        lp = os.path.join(TMP_DIR, fname)
        return fname, lp, f"{prefix}{fname}", gzip.open(lp, "wt", encoding="utf-8", compresslevel=gzip_level)

    fname, lp, rp, gz = open_new_shard(shard_num)
    try:
        for item in ds:
            if stop_event.is_set() or processed >= spec.max_samples:
                break
            if processed % 1000 == 0:
                with shared_bytes.get_lock():
                    if shared_bytes.value >= target_bytes:
                        break
            processed += 1
            rec = transform_item(spec.stype, item)
            if not rec or dedup.seen_or_add(rec["text"]):
                continue
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            gz.write(line)
            kept += 1
            raw_bytes += len(line)
            # Check compressed file size roughly every ~10 MB uncompressed to minimize stat() syscalls
            if raw_bytes >= 10 * 1024 * 1024:
                raw_bytes = 0
                gz.flush()
                if os.path.exists(lp) and os.path.getsize(lp) >= shard_limit_bytes:
                    gz.close()
                    fsize = os.path.getsize(lp)
                    log(f"SEALED {fname} ({fsize / 1024**2:.1f} MB gz) | kept={kept:,}", tag)
                    upload_q.put((lp, rp))
                    shard_num += 1
                    while f"{prefix}shard_{slug}_{shard_num:06d}.jsonl.gz" in existing_shards:
                        shard_num += 1
                    fname, lp, rp, gz = open_new_shard(shard_num)
    except Exception as e:
        log(f"STREAM ERR: {e}", tag)
    finally:
        try:
            gz.close()
        except Exception:
            pass

    if os.path.exists(lp) and os.path.getsize(lp) > 1024:
        upload_q.put((lp, rp))
    elif os.path.exists(lp):
        os.remove(lp)

    upload_q.put(None)
    up_thread.join()
    log(f"FINISHED {spec.repo} | processed={processed:,} kept={kept:,}", tag)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--target-gb", type=float, default=1000.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-instances", type=int, default=1)
    parser.add_argument("--shard-mb", type=int, default=256)
    parser.add_argument("--gzip-level", type=int, default=4)
    parser.add_argument("--commit-every", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not HF_TOKEN and not args.dry_run:
        log("ERROR: HF_TOKEN not found in env, .env, or ~/.cache/huggingface/token. Run `huggingface-cli login` or export HF_TOKEN.")
        sys.exit(1)

    target_bytes = int(args.target_gb * (1024 ** 3))
    existing_shards: set = set()
    existing_bytes = 0
    if not args.dry_run:
        api = HfApi(token=HF_TOKEN)
        api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)
        try:
            info = api.repo_info(repo_id=args.repo_id, repo_type="dataset", files_metadata=True)
            for sibling in (info.siblings or []):
                existing_shards.add(sibling.rfilename)
                if sibling.rfilename.endswith(".jsonl.gz") and sibling.size:
                    existing_bytes += sibling.size
            log(f"Resume: {len(existing_shards):,} files ({existing_bytes / 1024**3:.2f} GB) already in {args.repo_id}")
        except Exception as e:
            log(f"Could not inspect remote repo (starting fresh): {e}")

    my_sources = [(i, s) for i, s in enumerate(SOURCES) if (i % args.num_instances) == args.worker_id]
    shared_bytes = mp.Value("Q", existing_bytes)
    stop_event = mp.Event()
    signal.signal(signal.SIGINT, lambda s, f: stop_event.set())
    signal.signal(signal.SIGTERM, lambda s, f: stop_event.set())

    active: List[mp.Process] = []
    for idx, spec in my_sources:
        while len(active) >= args.workers:
            active = [p for p in active if p.is_alive()]
            if len(active) >= args.workers:
                time.sleep(2)
        if stop_event.is_set():
            break
        with shared_bytes.get_lock():
            if shared_bytes.value >= target_bytes:
                break
        p = mp.Process(
            target=source_worker,
            args=(idx, spec, args.repo_id, existing_shards, args.shard_mb, args.gzip_level,
                  args.commit_every, shared_bytes, target_bytes, stop_event, args.dry_run),
        )
        p.start()
        active.append(p)
    for p in active:
        p.join()
    log(f"HARVEST COMPLETE | Total in repo: {shared_bytes.value / (1024 ** 3):.2f} GB")


if __name__ == "__main__":
    mp.freeze_support()
    main()

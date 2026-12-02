import os
os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["RCLONE_CONFIG"] = r"D:\FinnyTech_Axiom_14B\.cache\rclone\rclone.conf"
os.environ.setdefault("PJRT_DEVICE", "TPU")
os.environ.setdefault("XLA_USE_BF16", "1")

import time
import threading
import subprocess
import shutil
from pathlib import Path

import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader
from huggingface_hub import hf_hub_download, upload_file

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
GDRIVE_REMOTE = "gdrive:AXIOM_WORKSPACE/checkpoints/"
HF_REPO = os.environ.get("HF_CKPT_REPO", "axiom/checkpoints")
CKPT_NAME = "checkpoint-latest.pt"
SAVE_LIMIT = 2
HEARTBEAT_SEC = 15 * 60


def resume_checkpoint():
    try:
        subprocess.run(["rclone", "copy", GDRIVE_REMOTE, str(CKPT_DIR), "--drive-use-trash", "true"], check=False)
    except FileNotFoundError:
        pass
    ckpts = sorted(CKPT_DIR.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        return ckpts[-1]
    try:
        p = hf_hub_download(repo_id=HF_REPO, filename=f"{CKPT_NAME}/pytorch_model.bin", repo_type="model")
        return Path(p).parent
    except Exception:
        return None


def heartbeat_save(model, step):
    out = CKPT_DIR / f"checkpoint-{step}"
    out.mkdir(parents=True, exist_ok=True)
    xm.save(model.state_dict(), str(out / "model.pt"))
    torch.save({"step": step}, out / "state.pt")
    ckpts = sorted(CKPT_DIR.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    while len(ckpts) > SAVE_LIMIT:
        old = ckpts.pop(0)
        if old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
        else:
            old.unlink(missing_ok=True)
    try:
        subprocess.run(["rclone", "copy", str(CKPT_DIR), GDRIVE_REMOTE, "--drive-use-trash", "true"], check=False)
    except FileNotFoundError:
        pass
    try:
        for f in out.iterdir():
            upload_file(path_or_fileobj=str(f), path_in_repo=f"{CKPT_NAME}/{f.name}", repo_id=HF_REPO, repo_type="model")
    except Exception as e:
        print(f"[heartbeat] hf upload failed: {e}")


def main():
    global model_state
    model_name = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B")
    data_path = os.environ.get("DATA_PATH", str(ROOT / "data" / "processed" / "axiom_prose_knowledge.jsonl"))

    device = xm.xla_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)

    ds = load_dataset("json", data_files=data_path, split="train")

    def tok_fn(ex):
        t = tok(ex.get("text", ex.get("content", "")), truncation=True, max_length=2048)
        t["labels"] = t["input_ids"].copy()
        return t

    ds = ds.map(tok_fn, remove_columns=ds.column_names)

    def collate(batch):
        import torch as t
        return {
            "input_ids": t.tensor([x["input_ids"] for x in batch], dtype=t.long),
            "attention_mask": t.tensor([x["attention_mask"] for x in batch], dtype=t.long),
            "labels": t.tensor([x["labels"] for x in batch], dtype=t.long),
        }

    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate)
    loader = pl.MpDeviceLoader(loader, device)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    resume = resume_checkpoint()
    step = 0
    if resume:
        opt_file = Path(resume) / "optimizer_state.pt"
        model_file = Path(resume) / "model.pt"
        if model_file.exists():
            model.load_state_dict(torch.load(model_file, map_location="cpu"))
        if opt_file.exists():
            st = torch.load(opt_file, map_location="cpu")
            opt.load_state_dict(st.get("optimizer", {}))
            step = st.get("step", 0)

    running = {"stop": False}
    def hb():
        while not running["stop"].wait(HEARTBEAT_SEC):
            try:
                heartbeat_save(model, step)
            except Exception as e:
                print(f"[heartbeat] failed: {e}")

    hb_thread = threading.Thread(target=hb, daemon=True)
    hb_thread.start()

    model.train()
    for epoch in range(1):
        for batch in loader:
            out = model(**{k: v for k, v in batch.items()})
            loss = out.loss
            loss.backward()
            xm.optimizer_step(opt)
            opt.zero_grad()
            xm.mark_step()
            step += 1
            if step % 10 == 0:
                print(f"step={step} loss={loss.item():.4f}")

    running["stop"] = True
    xm.save(model.state_dict(), str(CKPT_DIR / "final" / "model.pt"))
    print("done hw=TPU")


if __name__ == "__main__":
    main()

import os
os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["RCLONE_CONFIG"] = r"D:\FinnyTech_Axiom_14B\.cache\rclone\rclone.conf"

import json
import time
import threading
import subprocess
import shutil
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from datasets import load_dataset
from huggingface_hub import hf_hub_download, upload_file

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
GDRIVE_REMOTE = "gdrive:AXIOM_WORKSPACE/checkpoints/"
HF_REPO = os.environ.get("HF_CKPT_REPO", "axiom/checkpoints")
CKPT_NAME = "checkpoint-latest.pt"
SAVE_LIMIT = 2
HEARTBEAT_SEC = 15 * 60

def detect_hw():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0).upper()
        if "A100" in name:
            return "A100", True
        if "L4" in name:
            return "L4", True
        if "T4" in name:
            return "T4", True
        if "MI300" in name:
            return "MI300X", True
        return name, True
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "XPU", True
    return "CPU", False

def dtype_for(hw):
    if hw in ("A100", "L4", "MI300X"):
        return torch.bfloat16
    return torch.float16

class HeartbeatCallback(TrainerCallback):
    def __init__(self, trainer_ref):
        self.trainer_ref = trainer_ref
        self.dataset_step_index = 0
        self._thread = None
        self._stop = threading.Event()

    def on_step_end(self, args, state, control, **kwargs):
        self.dataset_step_index = int(state.global_step)

    def on_train_begin(self, args, state, control, **kwargs):
        self._thread = threading.Thread(target=self._loop, args=(args,), daemon=True)
        self._thread.start()

    def _loop(self, args):
        while not self._stop.wait(HEARTBEAT_SEC):
            try:
                self._save(args)
            except Exception as e:
                print(f"[heartbeat] save failed: {e}")

    def _save(self, args):
        out = CKPT_DIR / f"checkpoint-{self.dataset_step_index}"
        self.trainer_ref.save_model(str(out))
        # optimizer state
        torch.save(
            {"optimizer": self.trainer_ref.optimizer.state_dict(),
             "scheduler": self.trainer_ref.lr_scheduler.state_dict() if self.trainer_ref.lr_scheduler else None,
             "step": self.dataset_step_index},
            out / "optimizer_state.pt",
        )
        # rotate save_total_limit
        ckpts = sorted(CKPT_DIR.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
        while len(ckpts) > SAVE_LIMIT:
            old = ckpts.pop(0)
            if old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
            else:
                old.unlink(missing_ok=True)
        # rclone push
        try:
            subprocess.run(["rclone", "copy", str(CKPT_DIR), GDRIVE_REMOTE, "--drive-use-trash", "true"], check=False)
        except FileNotFoundError:
            pass
        # HF hub
        try:
            for f in out.iterdir():
                upload_file(path_or_fileobj=str(f), path_in_repo=f"{CKPT_NAME}/{f.name}", repo_id=HF_REPO, repo_type="model")
        except Exception as e:
            print(f"[heartbeat] hf upload failed: {e}")

    def on_train_end(self, args, state, control, **kwargs):
        self._stop.set()

def resume_checkpoint():
    # try gdrive via rclone
    try:
        subprocess.run(["rclone", "copy", GDRIVE_REMOTE, str(CKPT_DIR), "--drive-use-trash", "true"], check=False)
    except FileNotFoundError:
        pass
    # local latest
    ckpts = sorted(CKPT_DIR.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        return ckpts[-1]
    # hf hub fallback
    try:
        p = hf_hub_download(repo_id=HF_REPO, filename=f"{CKPT_NAME}/pytorch_model.bin", repo_type="model")
        return Path(p).parent
    except Exception:
        return None

def load_model_and_tokenizer(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    hw, _ = detect_hw()
    dt = dtype_for(hw)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt)
    model.gradient_checkpointing_enable()
    return model, tok, hw

def main():
    model_name = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B")
    data_path = os.environ.get("DATA_PATH", str(ROOT / "data" / "processed" / "axiom_prose_knowledge.jsonl"))
    model, tok, hw = load_model_and_tokenizer(model_name)
    ds = load_dataset("json", data_files=data_path, split="train")
    def tok_fn(ex):
        t = tok(ex.get("text", ex.get("content", "")), truncation=True, max_length=2048)
        t["labels"] = t["input_ids"].copy()
        return t
    ds = ds.map(tok_fn, remove_columns=ds.column_names)

    resume = resume_checkpoint()
    ckpt_path = str(resume) if resume else None
    training_args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-5,
        num_train_epochs=1,
        fp16=(dtype_for(hw) == torch.float16),
        bf16=(dtype_for(hw) == torch.bfloat16),
        gradient_checkpointing=True,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=SAVE_LIMIT,
        logging_steps=10,
        report_to="none",
    )
    cb = None
    trainer = Trainer(model=model, args=training_args, train_dataset=ds, tokenizer=tok)
    cb = HeartbeatCallback(trainer)
    trainer.add_callback(cb)
    if ckpt_path:
        # restore optimizer state if present
        opt_file = Path(ckpt_path) / "optimizer_state.pt"
        if opt_file.exists():
            st = torch.load(opt_file, map_location="cpu")
            trainer.create_optimizer()
            trainer.optimizer.load_state_dict(st["optimizer"])
            if st.get("scheduler") and trainer.lr_scheduler:
                trainer.lr_scheduler.load_state_dict(st["scheduler"])
            cb.dataset_step_index = st.get("step", 0)
        trainer.train(resume_from_checkpoint=ckpt_path)
    else:
        trainer.train()
    trainer.save_model(str(CKPT_DIR / "final"))
    print(f"done hw={hw}")

if __name__ == "__main__":
    main()

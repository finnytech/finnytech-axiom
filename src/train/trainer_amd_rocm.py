import os
os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["RCLONE_CONFIG"] = r"D:\FinnyTech_Axiom_14B\.cache\rclone\rclone.conf"
os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx942")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "9.4.2")
os.environ.setdefault("MIOPEN_DEBUG_DISABLE_FIND_DB", "1")
os.environ.setdefault("TORCH_ROCM_SDPA", "1")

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


class HeartbeatCallback(TrainerCallback):
    def __init__(self, trainer_ref):
        self.trainer_ref = trainer_ref
        self.step = 0
        self._thread = None
        self._stop = threading.Event()

    def on_step_end(self, args, state, control, **kwargs):
        self.step = int(state.global_step)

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
        out = CKPT_DIR / f"checkpoint-{self.step}"
        self.trainer_ref.save_model(str(out))
        torch.save(
            {
                "optimizer": self.trainer_ref.optimizer.state_dict(),
                "scheduler": self.trainer_ref.lr_scheduler.state_dict() if self.trainer_ref.lr_scheduler else None,
                "step": self.step,
            },
            out / "optimizer_state.pt",
        )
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

    def on_train_end(self, args, state, control, **kwargs):
        self._stop.set()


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


def load_model_and_tokenizer(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    return model, tok


def main():
    model_name = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-4B")
    data_path = os.environ.get("DATA_PATH", str(ROOT / "data" / "processed" / "axiom_prose_knowledge.jsonl"))
    model, tok = load_model_and_tokenizer(model_name)
    ds = __import__("datasets").load_dataset("json", data_files=data_path, split="train")

    def tok_fn(ex):
        t = tok(ex.get("text", ex.get("content", "")), truncation=True, max_length=2048)
        t["labels"] = t["input_ids"].copy()
        return t

    ds = ds.map(tok_fn, remove_columns=ds.column_names)

    resume = resume_checkpoint()
    ckpt_path = str(resume) if resume else None
    training_args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        num_train_epochs=1,
        bf16=True,
        optim="adamw_torch",
        save_strategy="steps",
        save_steps=500,
        save_total_limit=SAVE_LIMIT,
        logging_steps=10,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ds, processing_class=tok)
    cb = HeartbeatCallback(trainer)
    trainer.add_callback(cb)
    if ckpt_path:
        opt_file = Path(ckpt_path) / "optimizer_state.pt"
        if opt_file.exists():
            st = torch.load(opt_file, map_location="cpu")
            trainer.create_optimizer()
            trainer.optimizer.load_state_dict(st["optimizer"])
            if st.get("scheduler") and trainer.lr_scheduler:
                trainer.lr_scheduler.load_state_dict(st["scheduler"])
            cb.step = st.get("step", 0)
        trainer.train(resume_from_checkpoint=ckpt_path)
    else:
        trainer.train()
    trainer.save_model(str(CKPT_DIR / "final"))
    print("done hw=MI300X")


if __name__ == "__main__":
    main()

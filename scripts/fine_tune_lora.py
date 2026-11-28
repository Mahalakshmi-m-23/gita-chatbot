"""Fine-tune an open LLM on the Gita training data (LoRA) - optional, GPU required.

This trains a small open model (default Qwen/Qwen2.5-3B-Instruct) on
training/gita_sft.jsonl so the model itself internalises:
  - all 701 verses with translations,
  - the scripture -> life-situation answer style,
  - the boundaries (no invented verses, no impersonating Krishna).

NOTE: GITA the app does NOT depend on this - it uses RAG so citations are
always verifiable. Fine-tuning improves style/fluency; RAG guarantees truth.
For a viva, that combination is the strongest story.

On Google Colab (free T4 GPU) or any CUDA machine:
    pip install transformers datasets peft trl bitsandbytes accelerate
    python scripts/fine_tune_lora.py --epochs 2
Output adapter: training/gita-lora-adapter/

Without a GPU, use OpenAI fine-tuning instead: upload training/gita_sft.jsonl
in the OpenAI fine-tuning dashboard (the file is already in chat format).
"""
import argparse, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", default=str(Path(__file__).parent.parent / "training" / "gita_sft.jsonl"))
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "training" / "gita-lora-adapter"))
    ap.add_argument("--epochs", type=float, default=2.0)
    args = ap.parse_args()

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        raise SystemExit(f"Missing training libraries ({e}). Install: "
                         "pip install transformers datasets peft trl bitsandbytes accelerate")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Run this on Google Colab (GPU runtime) "
                         "or a GPU machine - CPU fine-tuning of a 3B model is impractical.")

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(args.base)
    def to_text(r):
        return {"text": tok.apply_chat_template(r["messages"], tokenize=False)}
    ds = Dataset.from_list([to_text(r) for r in rows])
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype="auto",
                                                 device_map="auto")
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    cfg = SFTConfig(output_dir=args.out, per_device_train_batch_size=2,
                    gradient_accumulation_steps=8, num_train_epochs=args.epochs,
                    learning_rate=2e-4, logging_steps=20, save_strategy="epoch")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora)
    trainer.train()
    trainer.save_model(args.out)
    print(f"LoRA adapter saved to {args.out}")

if __name__ == "__main__":
    main()

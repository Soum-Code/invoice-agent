"""Fine-tune Qwen3.5 on the synthetic invoices with LoRA, then read the real invoices before and after.

On Kaggle (two T4s, internet on):    python train/train_lora.py
Quick check on any computer:       python train/train_lora.py --smoke

Only synthetic invoices are used for training. The real photos are used for measurement, never for training:
their labels were made by Claude, and the suppliers must stay unseen.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from invoice.reader import KEYS, PROMPT, prepare, to_fields  # noqa: E402

# Attention and MLP projections of the language part. The vision part stays frozen.
TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def synthetic(split, limit=None):
    """(image path, answer) pairs. The answer uses the same keys as the app's prompt."""
    folder, out = ROOT / "data/raw/synthetic", []
    for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = folder / row["file_name"]
        if row["split"] != split or not path.exists():
            continue
        d = json.loads(row["label"])
        t = d["totals"]
        money = lambda v: f"{v:.2f}"  # noqa: E731
        local = d["supply_type"] == "intra_state"  # the paper prints CGST and SGST, even when they are 0.00, or else IGST
        answer = {
            "supplier_name": d["supplier"]["name"], "supplier_gstin": d["supplier"]["gstin"],
            "buyer_name": d["buyer"]["name"], "buyer_gstin": d["buyer"]["gstin"],
            "document_title": "TAX INVOICE", "invoice_number": d["invoice_number"],
            # The set does not say how each date was printed. Day first is the order on the paper.
            "invoice_date": "/".join(reversed(d["invoice_date"].split("-"))),
            "taxable": money(t["taxable_value"]),
            "cgst": money(t["cgst"]) if local else "", "sgst": money(t["sgst"]) if local else "", "igst": "" if local else money(t["igst"]),
            "total_tax": "", "total": money(t["grand_total"]),
        }
        out.append((path, {k: answer[k] or "" for k in KEYS}))
    return out[:limit]


def messages(images, answer=None):
    m = [{"role": "user", "content": [*({"type": "image", "image": i} for i in images), {"type": "text", "text": PROMPT}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": json.dumps(answer, ensure_ascii=False)}]})
    return m


def open_page(path):
    import io

    return Image.open(io.BytesIO(prepare(Path(path).read_bytes())))


def encode(processor, images, answer=None):
    """Model inputs. When there is an answer, only its tokens count for the loss. The title and total_tax
    do not count: they are the same on every synthetic paper, so the model would learn to answer them without looking."""
    kw = {"tokenize": True, "return_dict": True, "return_tensors": "pt", "enable_thinking": False}
    ask = processor.apply_chat_template(messages(images), add_generation_prompt=True, **kw)
    if answer is None:
        return ask
    text = json.dumps(answer, ensure_ascii=False) + processor.tokenizer.eos_token
    tokens = processor.tokenizer(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    extra, count = tokens["input_ids"], tokens["input_ids"].clone()
    for value in re.finditer(r'"(?:total_tax|document_title)": ("[^"]*")', text):
        start, end = tokens["offset_mapping"].unbind(-1)
        count[(start < value.end(1)) & (end > value.start(1))] = -100
    full = dict(ask)
    full["input_ids"] = torch.cat([ask["input_ids"], extra], 1)
    for name in ("attention_mask", "mm_token_type_ids"):
        if name in ask:
            fill = torch.ones_like(extra) if name == "attention_mask" else torch.zeros_like(extra)
            full[name] = torch.cat([ask[name], fill], 1)
    full["labels"] = torch.cat([torch.full_like(ask["input_ids"], -100), count], 1)
    return full


def to(batch, device):
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


@torch.no_grad()
def read_all(model, processor, label_file, image_folder, out_file, limit=None):
    """Read invoices with this model and save them in the format invoice.score understands."""
    store = json.loads(Path(label_file).read_text(encoding="utf-8"))
    out, done, bad_json = Path(out_file), {}, 0
    model.eval()
    for key in [k for k, i in store["invoices"].items() if i["type"] == "tax invoice"][:limit]:
        pages = [open_page(Path(image_folder) / n) for n, p in sorted(store["photos"].items()) if p["invoice"] == key and not p.get("copy")]
        start = time.time()
        batch = to(encode(processor, pages), model.device)
        ids = model.generate(**batch, max_new_tokens=600, do_sample=False, eos_token_id=processor.tokenizer.eos_token_id)[0, batch["input_ids"].shape[1]:]
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
        try:
            answer = json.loads(text[text.index("{"): text.rindex("}") + 1])
            answer = {k: str(answer.get(k) or "") for k in KEYS}
        except ValueError:
            answer = None  # not JSON: counts as wrong
            print("Not JSON:", repr(text), flush=True)
        bad_json += answer is None
        answer = answer or dict.fromkeys(KEYS, "")
        done[key] = {"fields": to_fields(answer), "seconds": round(time.time() - start, 1)}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1), encoding="utf-8")
        print(out.name, len(done), key, done[key]["seconds"], "s", flush=True)
    print(f"{out.name}: {len(done)} read, {bad_json} answers were not valid JSON. The app forces valid JSON, so these are not reading errors.")


def train(model, processor, rows, val, args, log):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(rows) * args.epochs / args.accumulate)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.05, 1 - s / steps)))
    half = model.dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    device, step, seen, best, start = model.device, 0, 0, math.inf, time.time()

    def loss_of(path, answer):
        with torch.autocast(device.type, dtype=torch.float16, enabled=half):
            batch = to(encode(processor, [open_page(path)], answer), device)
            labels = batch["labels"]
            keep = labels.shape[1] - int((labels[0] != -100).nonzero()[0]) + 1
            batch["labels"] = labels[:, -keep:]
            return model(**batch, logits_to_keep=keep).loss  # scores for the image tokens would only fill the memory

    for epoch in range(args.epochs):
        random.Random(epoch).shuffle(rows)
        for path, answer in rows:
            model.train()
            loss = loss_of(path, answer)
            if not torch.isfinite(loss) and best < math.inf:
                print(f"Loss is {loss.item()} at example {seen}: stopped, and the best checkpoint is kept.", flush=True)
                return best
            if not torch.isfinite(loss):
                raise SystemExit(f"Loss is {loss.item()} at example {seen}. 16-bit numbers overflowed: use a GPU with bf16, or --dtype float32 with the 2B model.")
            scaler.scale(loss / args.accumulate).backward()
            seen += 1
            if seen % args.accumulate and seen < len(rows) * args.epochs:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            log({"train_loss": loss.item(), "hours": (time.time() - start) / 3600}, step)
            last = step == steps or (time.time() - start) / 3600 > args.max_hours
            if step % args.check_every == 0 or last:
                model.eval()
                with torch.no_grad():
                    v = sum(loss_of(*r).item() for r in val) / len(val)
                log({"val_loss": v}, step)
                if v < best:
                    best = v
                    model.save_pretrained(args.out)
                if last:
                    return best
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    p.add_argument("--out", default="out/lora")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--check-every", type=int, default=50)
    p.add_argument("--max-hours", type=float, default=7.0, help="stop in time for a 12-hour Kaggle session")
    p.add_argument("--limit", type=int)
    p.add_argument("--smoke", action="store_true", help="a tiny random model and four invoices, to test the code only")
    args = p.parse_args()

    import mlflow
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model)
    if args.smoke:
        config = AutoConfig.from_pretrained(args.model)
        t, v = config.text_config, config.vision_config
        t.hidden_size, t.intermediate_size, t.num_hidden_layers, t.num_attention_heads, t.num_key_value_heads, t.head_dim = 64, 128, 4, 4, 2, 16
        t.layer_types = t.layer_types[:4]
        t.linear_num_key_heads = t.linear_num_value_heads = 4
        t.linear_key_head_dim = t.linear_value_head_dim = 16
        t.rope_parameters = {**t.rope_parameters, "mrope_section": [2, 1, 1]}
        v.hidden_size, v.intermediate_size, v.depth, v.num_heads, v.out_hidden_size = 32, 64, 2, 2, 64
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
        args.limit, args.check_every, args.accumulate = 4, 1, 2
    else:
        dtype = args.dtype
        if dtype == "auto":  # a T4 has no native bf16
            dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "float16"
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=getattr(torch, dtype), device_map="auto")  # one T4 is too small for a three-page invoice, so use both
    real = (ROOT / "data/labels/claude.json", ROOT / "data/work/images")
    few = 1 if args.smoke else args.limit
    tag = "smoke" if args.smoke else args.model.split("/")[-1].lower()
    read_all(model, processor, *real, f"{args.out}/{tag}_before.json", few)

    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS))
    for q in model.parameters():
        if q.requires_grad:
            q.data = q.data.float()  # the small trained part stays in 32-bit
    model.print_trainable_parameters()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rows, val = synthetic("train", args.limit), synthetic("val", 2 if args.smoke else 40)
    if args.smoke and not rows:
        rows = val * 2
    print(len(rows), "training invoices,", len(val), "for validation")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{args.out}/mlflow.db")
    with mlflow.start_run(run_name=tag):
        mlflow.log_params({**vars(args), "train_n": len(rows)})
        best = train(model, processor, rows, val, args, lambda m, s: (print(s, m, flush=True), mlflow.log_metrics(m, s)))
        mlflow.log_metric("best_val_loss", best)

    base = model.unload()
    base.gradient_checkpointing_disable()
    model = PeftModel.from_pretrained(base, args.out)  # the best checkpoint, not the last
    read_all(model, processor, *real, f"{args.out}/{tag}_after.json", few)
    model.merge_and_unload().save_pretrained(f"{args.out}/merged")  # for conversion to GGUF
    processor.save_pretrained(f"{args.out}/merged")
    print("Done. Best validation loss:", best)


if __name__ == "__main__":
    main()

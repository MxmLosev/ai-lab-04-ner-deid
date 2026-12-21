import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForTokenClassification

from align import IGNORE, encode, predict_record
from corpus import LABELS, SPLITS
from metrics import score_records

ROOT = Path(__file__).resolve().parents[1]


def load_records(path="data/corpus.jsonl", split=None):
    with open(ROOT / path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return records if split is None else [r for r in records if r["split"] == split]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class Dataset(torch.utils.data.Dataset):
    def __init__(self, records, tokenizer, max_len, strategy):
        self.items = [encode(tokenizer, r["tokens"], r["labels"], max_len, strategy) for r in records]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
    labels = torch.full((len(batch), maxlen), IGNORE, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"])
        attn[i, :n] = 1
        labels[i, :n] = torch.tensor(b["labels"])
    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


@torch.no_grad()
def evaluate_split(model, tokenizer, records, max_len):
    model.eval()
    golds, preds = [], []
    for r in records:
        ents, _ = predict_record(model, tokenizer, r, max_len)
        golds.append(r["entities"])
        preds.append(ents)
    return score_records(golds, preds), golds, preds


def train(cfg, run_dir):
    from transformers import AutoTokenizer

    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(cfg["model"], num_labels=len(LABELS)).to(cfg["device"])
    if cfg.get("freeze_encoder"):
        for name, p in model.named_parameters():
            if not name.startswith("classifier"):
                p.requires_grad = False
    data = {s: load_records(split=s) for s in SPLITS}
    loader = torch.utils.data.DataLoader(Dataset(data["train"], tokenizer, cfg["max_len"], cfg["strategy"]), batch_size=cfg["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(cfg["seed"]), collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / (cfg["epochs"] * len(loader))))
    history, best, best_state = [], -1.0, None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            batch = {k: v.to(cfg["device"]) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            total += out.loss.item()
        val, _, _ = evaluate_split(model, tokenizer, data["val"], cfg["max_len"])
        score = val["micro"][cfg["select_metric"]]
        history.append({"epoch": epoch, "train_loss": total / len(loader), "val_f1": val["micro"]["f1"], "val_recall": val["micro"]["recall"]})
        print(f"epoch {epoch}: loss {total / len(loader):.4f} val F1 {val['micro']['f1']:.4f} val R {val['micro']['recall']:.4f}", flush=True)
        if score > best:
            best, best_state, best_epoch = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch
    model.load_state_dict(best_state)
    return model, tokenizer, data, history, best_epoch


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = ROOT / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, data, history, best_epoch = train(cfg, run_dir)
    out = ROOT / "models" / f"{args.tag}.pt"
    torch.save(model.state_dict(), out)
    (run_dir / "history.json").write_text(json.dumps({"config": cfg, "history": history, "best_epoch": best_epoch, "weights": str(out.relative_to(ROOT)).replace("\\", "/")}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best epoch {best_epoch}, saved {out}")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay

from align import predict_record
from corpus import LABELS, TYPES
from metrics import bootstrap_f1, score_records, token_accuracy
from rules import rule_entities
from train import load_records

ROOT = Path(__file__).resolve().parents[1]


def predict_model(tag):
    run = json.loads((ROOT / "runs" / tag / "history.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(cfg["model"], num_labels=len(LABELS))
    model.load_state_dict(torch.load(ROOT / run["weights"], map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    test = load_records(split="test")
    preds, labels = [], []
    for r in test:
        ents, labs = predict_record(model, tokenizer, r, cfg["max_len"])
        preds.append(ents)
        labels.append(labs)
    gold_labels = [r["labels"] for r in test]
    return test, preds, labels, gold_labels, cfg


def plot_confusion(matrix, out):
    fig, ax = plt.subplots(figsize=(9, 8))
    disp = ConfusionMatrixDisplay(matrix, display_labels=TYPES)
    disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45, colorbar=False)
    ax.set_xlabel("Предсказанный тип")
    ax.set_ylabel("Истинный тип")
    plt.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def full_report(test, preds, gold_labels, labels):
    res = score_records([r["entities"] for r in test], preds)
    res["token_accuracy"] = token_accuracy(gold_labels, labels)
    res["bootstrap_f1"] = bootstrap_f1([r["entities"] for r in test], preds)
    matrix = np.zeros((len(TYPES), len(TYPES)), dtype=int)
    for g, row in res["confusion"].items():
        for p, v in row.items():
            matrix[TYPES.index(g), TYPES.index(p)] = v
    res["confusion_matrix"] = matrix.tolist()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", required=True)
    args = parser.parse_args()
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    test = load_records(split="test")
    summary = {}
    for tag in args.tags:
        test, preds, labels, gold_labels, cfg = predict_model(tag)
        res = full_report(test, preds, gold_labels, labels)
        plot_confusion(np.array(res["confusion_matrix"]), ROOT / "reports" / "figures" / f"confusion_{tag}.png")
        res["config"] = {k: v for k, v in cfg.items()}
        out = ROOT / "reports" / f"metrics_{tag}.json"
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        (ROOT / "reports" / f"predictions_{tag}.json").write_text(json.dumps([{"id": r["id"], "pred": p} for r, p in zip(test, preds)], ensure_ascii=False), encoding="utf-8")
        m = res["micro"]
        summary[tag] = {"micro_f1": round(m["f1"], 4), "precision": round(m["precision"], 4), "recall": round(m["recall"], 4), "macro_f1": round(res["macro"]["f1"], 4), "token_acc": round(res["token_accuracy"], 4), "ci": [round(res["bootstrap_f1"]["lower"], 4), round(res["bootstrap_f1"]["upper"], 4)]}
        print(tag, summary[tag], res["missed_per_class"], flush=True)
    (ROOT / "reports" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

import random
from collections import Counter, defaultdict

from corpus import TYPES


def key(ent):
    return (ent["type"], ent["start"], ent["end"])


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def score_records(golds, preds):
    per = {t: Counter() for t in TYPES}
    confusion = defaultdict(Counter)
    boundary = Counter()
    examples = {"missed": [], "wrong_type": [], "spurious": [], "boundary": []}
    for rid, gold, pred in zip(range(len(golds)), golds, preds):
        gset = {key(e): e for e in gold}
        pset = {key(e): e for e in pred}
        for k in gset.keys() & pset.keys():
            per[k[0]]["tp"] += 1
            confusion[k[0]][k[0]] += 1
        matched_pred = set()
        for g in gold:
            if key(g) in pset:
                continue
            hits = [p for p in pred if overlaps(g, p) and p["type"] != g["type"]]
            near = [p for p in pred if overlaps(g, p) and p["type"] == g["type"]]
            if hits:
                per[g["type"]]["fn"] += 1
                per[hits[0]["type"]]["fp"] += 1
                confusion[g["type"]][hits[0]["type"]] += 1
                matched_pred.update(id(h) for h in hits)
                examples["wrong_type"].append((rid, g, hits[0]))
            elif near:
                per[g["type"]]["fn"] += 1
                per[g["type"]]["fp"] += 1
                matched_pred.update(id(n) for n in near)
                if len(near) == 1:
                    p = near[0]
                    if p["start"] >= g["start"] and p["end"] <= g["end"]:
                        kind = "narrower"
                    elif p["start"] <= g["start"] and p["end"] >= g["end"]:
                        kind = "wider"
                    else:
                        kind = "shifted"
                else:
                    kind = "split"
                boundary[kind] += 1
                examples["boundary"].append((rid, g, near, kind))
            else:
                per[g["type"]]["fn"] += 1
                examples["missed"].append((rid, g))
        for p in pred:
            if key(p) in gset or id(p) in matched_pred:
                continue
            per[p["type"]]["fp"] += 1
            examples["spurious"].append((rid, p))
    result = {t: prf(per[t]["tp"], per[t]["fp"], per[t]["fn"]) for t in TYPES}
    tp = sum(v["tp"] for v in result.values())
    fp = sum(v["fp"] for v in result.values())
    fn = sum(v["fn"] for v in result.values())
    macro = {m: sum(v[m] for v in result.values()) / len(TYPES) for m in ("precision", "recall", "f1")}
    return {
        "per_class": result,
        "micro": prf(tp, fp, fn),
        "macro": macro,
        "missed_per_class": {t: result[t]["fn"] for t in TYPES},
        "confusion": {g: dict(c) for g, c in confusion.items()},
        "boundary_errors": dict(boundary),
        "examples": examples,
    }


def token_accuracy(gold_labels, pred_labels):
    ok = total = 0
    for g, p in zip(gold_labels, pred_labels):
        for a, b in zip(g, p):
            total += 1
            ok += a == b
    return ok / total if total else 0.0


def bootstrap_f1(golds, preds, n=1000, seed=42, alpha=0.05):
    rng = random.Random(seed)
    f1s = []
    n_rec = len(golds)
    for _ in range(n):
        idx = [rng.randrange(n_rec) for _ in range(n_rec)]
        m = score_records([golds[i] for i in idx], [preds[i] for i in idx])["micro"]
        f1s.append(m["f1"])
    f1s.sort()
    return {"lower": f1s[int(alpha / 2 * n)], "upper": f1s[min(n - 1, int((1 - alpha / 2) * n))], "n_resamples": n, "seed": seed}

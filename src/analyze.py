import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForTokenClassification, AutoTokenizer

from align import predict_record
from corpus import LABELS, TYPES, tokenize_words
from evaluate import predict_model
from masking import mask
from metrics import score_records
from probes import build as build_probes
from rules import rule_entities
from train import load_records

ROOT = Path(__file__).resolve().parents[1]
FONT = "C:/Windows/Fonts/arial.ttf"


def union_entities(model_ents, rule_ents):
    out = list(model_ents)
    for r in rule_ents:
        if not any(r["start"] < m["end"] and m["start"] < r["end"] for m in model_ents):
            out.append(r)
    return out


def mark(text, entities):
    chars = list(text)
    for e in sorted(entities, key=lambda e: -e["start"]):
        if e["type"] not in TYPES:
            continue
        chars[e["start"]: e["end"]] = list(f"⟦{e['type']}: " + text[e["start"]: e["end"]] + "⟧")
    return "".join(chars)


def flat(m):
    return {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}


def comparison(test, preds):
    golds = [r["entities"] for r in test]
    rules = [rule_entities(r["text"]) for r in test]
    union = [union_entities(p, r) for p, r in zip(preds, rules)]
    out = {}
    for name, pr in (("rules", rules), ("rubert", preds), ("union", union)):
        res = score_records(golds, pr)
        out[name] = {
            "micro": flat(res["micro"]),
            "macro": flat(res["macro"]),
            "per_class": {t: flat(res["per_class"][t]) for t in TYPES},
            "missed_per_class": res["missed_per_class"],
        }
    conflicts = []
    for r, p, ru in zip(test, preds, rules):
        for x in ru:
            if not any(x["start"] == m["start"] and x["end"] == m["end"] and x["type"] == m["type"] for m in p):
                conflicts.append({"id": r["id"], "text": r["text"], "rule": x, "model": p})
        for m in p:
            if m["type"] in ("ПОЧТА", "ТЕЛЕФОН") and not any(m["start"] == x["start"] and m["end"] == x["end"] for x in ru):
                conflicts.append({"id": r["id"], "text": r["text"], "rule": None, "model": m})
    out["rule_model_conflicts"] = len(conflicts)
    return out, rules, conflicts


def load_any(tag):
    run = json.loads((ROOT / "runs" / tag / "history.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(cfg["model"], num_labels=len(LABELS))
    model.load_state_dict(torch.load(ROOT / run["weights"], map_location="cpu"))
    return tokenizer, model.to("cuda" if torch.cuda.is_available() else "cpu").eval(), cfg


def probe_predictions(tags):
    probes = build_probes()
    out = {t: [] for t in tags}
    for tag in tags:
        tokenizer, model, cfg = load_any(tag)
        for p in probes:
            ents, _ = predict_record(model, tokenizer, p, cfg["max_len"])
            out[tag].append({"id": p["id"], "category": p["group"][6:], "text": p["text"], "gold": p["entities"], "pred": ents})
    return out


def long_text_example(tag):
    tokenizer, model, cfg = load_any(tag)
    test = [r for r in load_records(split="test") if r["entities"]][:14]
    text, entities = "", []
    for r in test:
        start = len(text)
        text += r["text"] + "\n"
        entities += [{**e, "start": e["start"] + start, "end": e["end"] + start} for e in r["entities"]]
    words = tokenize_words(text)
    rec = {"text": text, "tokens": [w[0] for w in words], "token_spans": [[w[1], w[2]] for w in words]}
    full, _ = predict_record(model, tokenizer, rec, cfg["max_len"])
    cut = {"text": text, "tokens": rec["tokens"][: cfg["max_len"] - 2], "token_spans": rec["token_spans"][: cfg["max_len"] - 2]}
    truncated, _ = predict_record(model, tokenizer, cut, cfg["max_len"])
    limit = rec["token_spans"][cfg["max_len"] - 3][1]
    in_window = [e for e in entities if e["end"] <= limit]
    missed_trunc = [e for e in in_window if (e["type"], e["start"], e["end"]) not in {(x["type"], x["start"], x["end"]) for x in truncated}]
    missed_full = [e for e in entities if (e["type"], e["start"], e["end"]) not in {(x["type"], x["start"], x["end"]) for x in full}]
    masked, mapping, dropped = mask(text, full)
    return {
        "tokens": len(rec["tokens"]), "window_tokens": cfg["max_len"] - 2,
        "entities": len(entities), "entities_in_first_window": len(in_window),
        "found_windowed": len(entities) - len(missed_full), "missed_windowed": len(missed_full),
        "found_in_first_window_truncated": len(in_window) - len(missed_trunc), "missed_in_first_window": len(missed_trunc),
        "entities_beyond_first_window_lost_by_truncation": len(entities) - len(in_window),
        "masked": masked, "mapping": mapping,
    }


def subtoken_example(tags):
    tokenizer, model, cfg = load_any(tags[0])
    best = None
    for r in load_records():
        for e in r["entities"]:
            for tok, (s, _) in zip(r["tokens"], r["token_spans"]):
                if s == e["start"] and r["text"][s: e["end"]] == tok:
                    pieces = tokenizer.tokenize(tok)
                    if best is None or len(pieces) > best["pieces_count"]:
                        best = {"token": tok, "type": e["type"], "pieces": pieces, "pieces_count": len(pieces), "text": r["text"]}
    return best


def collect_examples(tags, probes, long_info, conflicts, cmp, test, preds):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from metrics import score_records as sr

    res = sr([r["entities"] for r in test], preds)
    ex = res["examples"]
    rub = probes[tags[0]]
    sci = probes.get(tags[1], [])
    scibert_map = {p["id"]: p for p in sci}
    out = []

    def add(num, cat, text, gold, pred, note, source):
        masked, mapping, dropped = mask(text, pred)
        out.append({"n": len(out) + 1, "category": cat, "source": source, "text": text, "gold": gold, "pred": pred, "masked": masked, "note": note})

    if ex["missed"]:
        rid, g = ex["missed"][0]
        r = test[rid]
        add(1, "missed_entity", r["text"], r["entities"], preds[rid], f"Пропущена сущность «{g['text']}» ({g['type']}).", f"тест, запись {r['id']}")
    else:
        p = next((p for p in rub if any(g not in p["pred"] for g in p["gold"])), rub[1])
        add(1, "missed_entity", p["text"], p["gold"], p["pred"], "Пропущена сущность на пробе.", f"проба {p['id']}")
    if ex["wrong_type"]:
        rid, g, p = ex["wrong_type"][0]
        r = test[rid]
        add(2, "wrong_type", r["text"], r["entities"], preds[rid], f"Истинный тип {g['type']}, предсказан {p['type']} для «{g['text']}».", f"тест, запись {r['id']}")
    else:
        p = next((p for p in rub + list(scibert_map.values()) if any(x["type"] != g["type"] and x["start"] == g["start"] for x in p["pred"] for g in p["gold"])), rub[1])
        add(2, "wrong_type", p["text"], p["gold"], p["pred"], "Неверный тип на пробе.", f"проба {p['id']}")
    if ex["boundary"]:
        rid, g, near, kind = ex["boundary"][0]
        r = test[rid]
        add(3, "boundary", r["text"], r["entities"], preds[rid], f"Граница {kind}: эталон «{g['text']}» [{g['start']}:{g['end']}], предсказание {[x['text'] for x in near]}.", f"тест, запись {r['id']}")
    st = subtoken_example(tags)
    add(4, "subtokens", st["text"], [], [], f"Слово «{st['token']}» ({st['type']}) разбивается токенизатором на {st['pieces_count']} подтокенов: {st['pieces']}.", "тест, разбор токенизатора")
    amb = next((p for p in rub if p["id"] in ("probe10", "probe11", "probe16") and p["pred"]), None) or rub[10]
    add(5, "ambiguous_number", amb["text"], amb["gold"], amb["pred"], "Числа без контекста (палата, доза, год) неотличимы от идентификаторов и дат по форме; модель опирается только на контекст.", f"проба {amb['id']}")
    if conflicts:
        c = conflicts[0]
        pr = next((p for x, p in zip(test, preds) if x["id"] == c["id"]), [])
        note = f"Правило: {c['rule']}. Модель: {[(x['type'], x['text']) for x in pr]}."
    else:
        c, note = {"id": test[0]["id"], "text": test[0]["text"]}, "На тесте расхождений между правилами и моделью нет."
    r = next(x for x in test if x["id"] == c["id"])
    add(6, "regex_vs_model", r["text"], r["entities"], preds[rid], note + f" Всего расхождений на тесте: {cmp['rule_model_conflicts']}.", f"тест, запись {r['id']}")
    add(7, "long_text", "", [], [], f"Текст из {long_info['tokens']} токенов при окне {long_info['window_tokens']}: без окон теряются все сущности за пределами первого окна ({long_info['entities_beyond_first_window_lost_by_truncation']} шт.), оконный режим пропускает {long_info['missed_windowed']} из {long_info['entities']}.", "склейка 14 записей теста")
    clin = next((p for p in rub + list(scibert_map.values()) if p["id"] in ("probe12", "probe13", "probe14") and p["pred"]), None)
    if clin:
        add(8, "clinical_term_fp", clin["text"], [], clin["pred"], "Эпонимы и шкалы в клинических терминах выглядят как фамилии; эталонных сущностей в тексте нет, любое срабатывание — ложное.", f"проба {clin['id']}")
    else:
        add(8, "clinical_term_fp", rub[12]["text"], [], [], "На пробах с эпонимами ложных срабатываний нет; риск остаётся за счёт схожести с фамилиями.", "проба probe13")
    extra = ex["missed"][1:4] + ex["spurious"][:3] + ex["boundary"][1:2]
    for item in extra:
        rid = item[0]
        r = test[rid]
        kind = "missed_entity" if isinstance(item[1], dict) and len(item) == 2 else ("spurious" if len(item) == 2 else "boundary")
        add(9, kind, r["text"], r["entities"], preds[rid], "Дополнительный пример из теста.", f"тест, запись {r['id']}")
    return out


def render_gallery(examples, out_png):
    font = ImageFont.truetype(FONT, 22)
    bold = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
    lines_total = []
    for e in examples:
        lines_total.append((bold, f"{e['n']}. {e['category']} — {e['source']}"))
        lines_total.append((font, f"До:    {mark(e['text'], e['gold'])}"))
        if e["pred"]:
            lines_total.append((font, f"Модель: {mark(e['text'], e['pred'])}"))
        lines_total.append((font, f"После: {e['masked'] or '(текст не изменён)'}"))
        lines_total.append((font, e["note"]))
        lines_total.append((font, ""))
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = 1900
    rows = []
    for fnt, line in lines_total:
        words, cur = line.split(" "), ""
        for w in words:
            trial = (cur + " " + w).strip()
            if dummy.textlength(trial, font=fnt) > width - 40 and cur:
                rows.append((fnt, cur))
                cur = w
            else:
                cur = trial
        rows.append((fnt, cur))
    heights = [36 if fnt is bold else 30 for fnt, _ in rows]
    img = Image.new("RGB", (width, sum(heights) + 40), "white")
    draw = ImageDraw.Draw(img)
    y = 20
    for (fnt, line), h in zip(rows, heights):
        draw.text((20, y), line, font=fnt, fill=(0, 0, 0) if fnt is not bold else (10, 60, 130))
        y += h
    img.save(out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default="rubert_s42")
    parser.add_argument("--other", default="scibert_head_s42")
    args = parser.parse_args()
    test, preds, _, _, _ = predict_model(args.main)
    cmp, rules, conflicts = comparison(test, preds)
    probes = probe_predictions([args.main, args.other])
    long_info = long_text_example(args.main)
    examples = collect_examples([args.main, args.other], probes, long_info, conflicts, cmp, test, preds)
    (ROOT / "reports" / "comparison.json").write_text(json.dumps(cmp, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports" / "probes.json").write_text(json.dumps(probes, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports" / "long_text.json").write_text(json.dumps({k: v for k, v in long_info.items() if k != "masked"}, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "galleries").mkdir(exist_ok=True)
    (ROOT / "galleries" / "errors.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    render_gallery(examples, ROOT / "galleries" / "errors.png")
    with open(ROOT / "data" / "masked_examples.jsonl", "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps({"n": e["n"], "category": e["category"], "before": e["text"], "after": e["masked"]}, ensure_ascii=False) + "\n")
    print(json.dumps({k: v["micro"] for k, v in cmp.items() if k in ("rules", "rubert", "union")}, indent=1))
    print("conflicts", cmp["rule_model_conflicts"], "examples", len(examples))
    print({k: v for k, v in long_info.items() if k not in ("masked", "mapping")})


if __name__ == "__main__":
    main()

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
        text += r["text"] + chr(10)
        entities += [{**e, "start": e["start"] + start, "end": e["end"] + start} for e in r["entities"]]
    words = tokenize_words(text)
    rec = {"text": text, "tokens": [w[0] for w in words], "token_spans": [[w[1], w[2]] for w in words]}
    found = {}
    for mode in ("stride", "sentence", "line"):
        ents, _ = predict_record(model, tokenizer, rec, cfg["max_len"], mode=mode)
        found[mode] = len(entities) - len(missed_entities(entities, ents))
    cut = {"text": text, "tokens": rec["tokens"][: cfg["max_len"] - 2], "token_spans": rec["token_spans"][: cfg["max_len"] - 2]}
    truncated, _ = predict_record(model, tokenizer, cut, cfg["max_len"])
    in_window = [e for e in entities if e["end"] <= rec["token_spans"][cfg["max_len"] - 3][1]]
    n_trunc = len(in_window) - len(missed_entities(in_window, truncated))
    windowed, _ = predict_record(model, tokenizer, rec, cfg["max_len"], mode="line")
    masked, mapping, dropped = mask(text, windowed)
    return {
        "source_text": text[:420], "gold": entities, "pred": windowed,
        "tokens": len(rec["tokens"]), "window_tokens": cfg["max_len"] - 2,
        "entities": len(entities), "entities_in_first_window": len(in_window),
        "found_truncated": n_trunc, "lost_by_truncation": len(entities) - n_trunc,
        "found_stride_windows": found["stride"], "missed_stride_windows": len(entities) - found["stride"],
        "found_sentence_windows": found["sentence"], "missed_sentence_windows": len(entities) - found["sentence"],
        "found_one_note_windows": found["line"], "missed_one_note_windows": len(entities) - found["line"],
        "masked": masked, "mapping": mapping,
    }


def missed_entities(gold, pred):
    keys = {(x["type"], x["start"], x["end"]) for x in pred}
    return [e for e in gold if (e["type"], e["start"], e["end"]) not in keys]


def subtoken_example(tags):
    tokenizer, model, cfg = load_any(tags[0])
    best = None
    for r in load_records():
        for e in r["entities"]:
            for tok, (s, _) in zip(r["tokens"], r["token_spans"]):
                if tok.isalpha() and s >= e["start"] and _ <= e["end"]:
                    pieces = tokenizer.tokenize(tok)
                    if best is None or len(pieces) > best["pieces_count"]:
                        best = {"token": tok, "type": e["type"], "pieces": pieces, "pieces_count": len(pieces), "text": r["text"]}
    return best


def collect_examples(sources, probes, long_info, cmp):
    main, other = list(sources)
    test_main, preds_main = sources[main]
    test_other, preds_other = sources[other]
    ex = score_records([r["entities"] for r in test_main], preds_main)["examples"]
    ex_other = score_records([r["entities"] for r in test_other], preds_other)["examples"]
    rub = probes[main]
    out, used = [], set()

    def add(cat, rid, text, gold, pred, note, source):
        if (cat, rid) in used:
            return
        used.add((cat, rid))
        masked, _, _ = mask(text, pred)
        out.append({"n": len(out) + 1, "category": cat, "source": source, "record": rid, "text": text, "gold": gold, "pred": pred, "masked": masked, "note": note})

    rid, g = ex["missed"][0]
    add("missed_entity", rid, test_main[rid]["text"], test_main[rid]["entities"], preds_main[rid], f"Пропущено «{g['text']}» ({g['type']}): персональные данные остаются в тексте после маскирования.", "тест, RuBERT")
    if ex["wrong_type"]:
        rid, g, p = ex["wrong_type"][0]
        add("wrong_type", rid, test_main[rid]["text"], test_main[rid]["entities"], preds_main[rid], f"Истинный тип {g['type']}, предсказан {p['type']}: «{g['text']}».", "тест, RuBERT")
    else:
        rid, g, p = ex_other["wrong_type"][0]
        add("wrong_type", rid, test_other[rid]["text"], test_other[rid]["entities"], preds_other[rid], f"Истинный тип {g['type']}, предсказан {p['type']}: «{g['text']}».", "тест, SciBERT с замороженным энкодером")
    rid, g, near, kind = ex["boundary"][0]
    add("boundary", rid, test_main[rid]["text"], test_main[rid]["entities"], preds_main[rid], f"Граница уже эталона ({kind}): эталон «{g['text']}», предсказание «{near[0]['text']}»; предлог остался вне маркера.", "тест, RuBERT")
    st = subtoken_example([main])
    r = next(x for x in load_records() if x["text"] == st["text"])
    add("subtokens", r["id"], r["text"], r["entities"], [], f"Слово «{st['token']}» ({st['type']}) разбивается токенизатором на {st['pieces_count']} подтокенов: {st['pieces']}.", "тест, токенизатор RuBERT")
    sp = next((x for x in ex["spurious"] if "рост" in test_main[x[0]]["text"]), None)
    if sp:
        rid, p = sp
        add("ambiguous_number", rid, test_main[rid]["text"], test_main[rid]["entities"], preds_main[rid], f"Ложное срабатывание: «{p['text']}» принято за {p['type']}. Число с единицей измерения по форме неотличимо от возраста, модель опирается только на контекст.", "тест, RuBERT")
    conflict = next((x for x in rub if x["gold"] and any(g not in x["pred"] for g in x["gold"]) and rule_entities(x["text"])), None)
    if conflict:
        add("regex_vs_model", conflict["id"], conflict["text"], conflict["gold"], conflict["pred"], f"Правило находит {[(e['type'], e['text']) for e in rule_entities(conflict['text'])]}, модель формат пропустила. На тесте расхождений нет ({cmp['rule_model_conflicts']}); на пробах объединение с правилами подняло полноту с {cmp['probes']['rubert']['recall']} до {cmp['probes']['union']['recall']}, число лишних предсказаний: {cmp['probes']['rubert']['fp']} → {cmp['probes']['union']['fp']}.", f"проба {conflict['id']}")
    text = long_info["source_text"]
    add("long_text", "long", text, [e for e in long_info["gold"] if e["end"] <= len(text)], [e for e in long_info["pred"] if e["end"] <= len(text)], f"Фрагмент текста из {long_info['tokens']} токенов при окне {long_info['window_tokens']}. Усечение теряет {long_info['lost_by_truncation']} из {long_info['entities']} сущностей; окна с фиксированным шагом пропускают {long_info['missed_stride_windows']}, окна по предложениям — {long_info['missed_sentence_windows']}, одна запись на окно — {long_info['missed_one_note_windows']}.", "склейка 14 записей теста")
    clin = next((x for x in rub if x["category"].startswith("clinical") and x["pred"]), None)
    add("clinical_term_fp", clin["id"], clin["text"], [], clin["pred"], "Эпонимы в клинических терминах совпадают по форме с фамилиями в родительном падеже: ложные срабатывания ИМЯ. Для обезличивания это безопасная ошибка (лишний маркер), но она искажает клинический смысл.", f"проба {clin['id']}")
    for rid, g in ex["missed"][1:]:
        add("missed_entity", rid, test_main[rid]["text"], test_main[rid]["entities"], preds_main[rid], f"Пропущено «{g['text']}» ({g['type']}).", "тест, RuBERT")
    for rid, p in [x for x in ex["spurious"] if "рост" not in test_main[x[0]]["text"]][:2]:
        add("spurious", rid, test_main[rid]["text"], test_main[rid]["entities"], preds_main[rid], f"Лишнее срабатывание «{p['text']}» с типом {p['type']}: число без единицы измерения отнесено к дате или возрасту.", "тест, RuBERT")
    for rid, g, near, kind in ex_other["boundary"][:1]:
        add("boundary", rid, test_other[rid]["text"], test_other[rid]["entities"], preds_other[rid], f"Граница ({kind}) у SciBERT: эталон «{g['text']}», предсказание {[x['text'] for x in near]}.", "тест, SciBERT с замороженным энкодером")
    return out


def write_markdown(examples, path):
    lines = ["# Галерея обезличенных ошибок", "", "Сгенерировано `src/analyze.py`. Все тексты синтетические. Графический вариант — `errors.png`, машинный — `errors.json`.", ""]
    for e in examples:
        lines += [f"## {e['n']}. {e['category']} — {e['source']}", "", "**До:** " + mark(e["text"], e["gold"]), ""]
        if e["pred"]:
            lines += ["**Предсказание модели:** " + mark(e["text"], e["pred"]), ""]
        lines += ["**После маскирования:** `" + (e["masked"] or "(текст не изменён)") + "`", "", e["note"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def render_gallery(examples, out_png):
    font = ImageFont.truetype(FONT, 22)
    bold = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
    lines_total = []
    for e in examples:
        before = mark(e["text"], e["gold"]).replace("\n", " ⏎ ")
        after = (e["masked"] or "(текст не изменён)").replace("\n", " ⏎ ")
        lines_total.append((bold, f"{e['n']}. {e['category']} — {e['source']}"))
        lines_total.append((font, f"До:    {before}"))
        if e["pred"]:
            lines_total.append((font, f"Модель: {mark(e['text'], e['pred']).replace(chr(10), ' ⏎ ')}"))
        lines_total.append((font, f"После: {after}"))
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
    _, preds_other, _, _, _ = predict_model(args.other)
    cmp, rules, conflicts = comparison(test, preds)
    probes = probe_predictions([args.main, args.other])
    pr = probes[args.main]
    gold = [x["gold"] for x in pr]
    rule_pred = [rule_entities(x["text"]) for x in pr]
    model_pred = [x["pred"] for x in pr]
    cmp["probes"] = {}
    for name, p in (("rules", rule_pred), ("rubert", model_pred), ("union", [union_entities(a, b) for a, b in zip(model_pred, rule_pred)])):
        m = score_records(gold, p)["micro"]
        cmp["probes"][name] = {"precision": round(m["precision"], 4), "recall": round(m["recall"], 4), "f1": round(m["f1"], 4), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
    long_info = long_text_example(args.main)
    examples = collect_examples({args.main: (test, preds), args.other: (test, preds_other)}, probes, long_info, cmp)
    (ROOT / "reports" / "comparison.json").write_text(json.dumps(cmp, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports" / "probes.json").write_text(json.dumps(probes, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports" / "long_text.json").write_text(json.dumps({k: v for k, v in long_info.items() if k not in ("masked", "mapping")}, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "galleries").mkdir(exist_ok=True)
    (ROOT / "galleries" / "errors.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(examples, ROOT / "galleries" / "errors.md")
    render_gallery(examples, ROOT / "galleries" / "errors.png")
    with open(ROOT / "data" / "masked_examples.jsonl", "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps({"n": e["n"], "category": e["category"], "before": e["text"], "after": e["masked"]}, ensure_ascii=False) + "\n")
    print(json.dumps({k: v["micro"] for k, v in cmp.items() if k in ("rules", "rubert", "union")}, indent=1))
    print("conflicts", cmp["rule_model_conflicts"], "examples", len(examples), [e["category"] for e in examples])
    print({k: v for k, v in long_info.items() if k not in ("masked", "mapping", "source_text", "gold", "pred")})


if __name__ == "__main__":
    main()

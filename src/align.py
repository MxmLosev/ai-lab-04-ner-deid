import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from corpus import LABELS, bio_to_entities

IGNORE = -100


def align_labels(word_labels, word_ids, label2id, strategy="I"):
    result = []
    previous = None
    for word_id in word_ids:
        if word_id is None:
            result.append(IGNORE)
        elif word_id != previous:
            result.append(label2id[word_labels[word_id]])
        else:
            label = word_labels[word_id]
            if strategy == "I":
                label = "I-" + label[2:] if label.startswith("B-") else label
                result.append(label2id[label])
            else:
                result.append(IGNORE)
        previous = word_id
    return result


def encode(tokenizer, tokens, word_labels, max_len, strategy="I"):
    enc = tokenizer(tokens, is_split_into_words=True, truncation=True, max_length=max_len)
    enc["labels"] = align_labels(word_labels, enc.word_ids(), {l: i for i, l in enumerate(LABELS)}, strategy)
    return enc


def labels_to_words(word_ids, pred_ids, n_words):
    out = ["O"] * n_words
    seen = set()
    for wid, pid in zip(word_ids, pred_ids):
        if wid is None or wid in seen or wid >= n_words:
            continue
        seen.add(wid)
        out[wid] = LABELS[pid]
    return out


def sliding(a, b, window, stride):
    starts = list(range(a, b, window - stride))
    pieces = [(x, min(b, x + window)) for x in starts]
    out = []
    for i, (s, e) in enumerate(pieces):
        lo = s + (stride // 2 if i > 0 else 0)
        hi = e - (stride - stride // 2 if i < len(pieces) - 1 else 0)
        out.append((s, e, lo, hi))
    return out


def sentence_bounds(record, lines_only=False):
    tokens, spans, text = record["tokens"], record["token_spans"], record["text"]
    bounds = [0]
    for i in range(1, len(tokens)):
        gap = text[spans[i - 1][1]: spans[i][0]]
        if chr(10) in gap or (not lines_only and tokens[i - 1] in (".", "!", "?")):
            bounds.append(i)
    return list(zip(bounds, bounds[1:] + [len(tokens)]))


def make_chunks(record, window, stride, mode="stride"):
    n = len(record["tokens"])
    if mode == "stride" or n <= window:
        return sliding(0, n, window, stride)
    if mode == "line":
        return [(*rng, rng[0], rng[1]) if rng[1] - rng[0] <= window else piece for rng in sentence_bounds(record, True) for piece in sliding(*rng, window, stride)]
    chunks, cur = [], None
    for a, b in sentence_bounds(record):
        if b - a > window:
            if cur:
                chunks.append((*cur, cur[0], cur[1]))
                cur = None
            chunks.extend(sliding(a, b, window, stride))
        elif cur is None or b - cur[0] > window:
            if cur:
                chunks.append((*cur, cur[0], cur[1]))
            cur = (a, b)
        else:
            cur = (cur[0], b)
    if cur:
        chunks.append((*cur, cur[0], cur[1]))
    return chunks


def predict_labels(model, tokenizer, record, max_len, stride=32, mode="stride"):
    device = next(model.parameters()).device
    tokens = record["tokens"]
    result = [None] * len(tokens)
    for s, e, lo, hi in make_chunks(record, max_len - 2, stride, mode):
        enc = tokenizer(tokens[s:e], is_split_into_words=True, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits[0]
        first = {}
        for wid, pid in zip(enc.word_ids(0), logits.argmax(-1).tolist()):
            if wid is not None and wid not in first:
                first[wid] = LABELS[pid]
        for wid, lab in first.items():
            if lo <= s + wid < hi:
                result[s + wid] = lab
    return [r if r is not None else "O" for r in result]


def entities_from_labels(record, labels):
    words = [(t, s, e) for t, (s, e) in zip(record["tokens"], record["token_spans"])]
    ents = bio_to_entities(words, labels)
    for ent in ents:
        ent["text"] = record["text"][ent["start"]:ent["end"]]
    return ents


def predict_record(model, tokenizer, record, max_len, stride=32, mode="stride"):
    labels = predict_labels(model, tokenizer, record, max_len, stride, mode)
    return entities_from_labels(record, labels), labels


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(name, use_fast=True)


def load_model(name, checkpoint=None):
    model = AutoModelForTokenClassification.from_pretrained(name, num_labels=len(LABELS))
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model

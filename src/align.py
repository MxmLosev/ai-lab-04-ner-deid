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
    enc["labels"] = align_labels(enc.word_ids(), word_labels, {l: i for i, l in enumerate(LABELS)}, strategy)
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


def windows(n, window, stride):
    chunks = [(s, min(n, s + window)) for s in range(0, max(1, n), window - stride)]
    return [(chunks[0][0], chunks[-1][1])] if n <= window else chunks


def predict_labels(model, tokenizer, tokens, max_len, stride=32):
    device = next(model.parameters()).device
    window = max_len - 2
    chunks = windows(len(tokens), window, stride)
    result = [None] * len(tokens)
    for ci, (s, e) in enumerate(chunks):
        enc = tokenizer(tokens[s:e], is_split_into_words=True, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits[0]
        first = {}
        for wid, pid in zip(enc.word_ids(), logits.argmax(-1).tolist()):
            if wid is not None and wid not in first:
                first[wid] = LABELS[pid]
        lo = stride // 2 if ci > 0 else 0
        hi = (e - s) - (stride - stride // 2) if ci < len(chunks) - 1 else e - s
        for wid, lab in first.items():
            if lo <= wid < hi:
                result[s + wid] = lab
    return [r if r is not None else "O" for r in result]


def entities_from_labels(record, labels):
    words = [(t, s, e) for t, (s, e) in zip(record["tokens"], record["token_spans"])]
    ents = bio_to_entities(words, labels)
    for ent in ents:
        ent["text"] = record["text"][ent["start"]:ent["end"]]
    return ents


def predict_record(model, tokenizer, record, max_len, stride=32):
    labels = predict_labels(model, tokenizer, record["tokens"], max_len, stride)
    return entities_from_labels(record, labels), labels


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(name, use_fast=True)


def load_model(name, checkpoint=None):
    model = AutoModelForTokenClassification.from_pretrained(name, num_labels=len(LABELS))
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model

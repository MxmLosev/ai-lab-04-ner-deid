import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from align import IGNORE, align_labels, encode, labels_to_words  # noqa: E402
from corpus import LABEL2ID, LABELS, SPLITS, load_corpus, validate  # noqa: E402
from masking import mask  # noqa: E402
from metrics import score_records  # noqa: E402
from rules import rule_entities  # noqa: E402


@pytest.fixture(scope="session")
def records():
    return load_corpus()


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(yaml.safe_load((ROOT / "configs" / "rubert.yaml").read_text(encoding="utf-8"))["model"], use_fast=True)


def test_spans_restore_substring(records):
    assert len(records) >= 150
    for r in records:
        for e in r["entities"]:
            assert r["text"][e["start"]: e["end"]] == e["text"]
        for tok, (s, e) in zip(r["tokens"], r["token_spans"]):
            assert r["text"][s:e] == tok


def test_ranges_in_bounds_and_not_overlapping(records):
    assert validate(records) == []
    for r in records:
        spans = sorted((e["start"], e["end"]) for e in r["entities"])
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            assert e1 <= s2


def test_split_groups_are_disjoint(records):
    groups = {}
    for r in records:
        assert groups.setdefault(r["group"], r["split"]) == r["split"], r["group"]
    for s in SPLITS:
        assert any(r["split"] == s for r in records)


def test_label_count_matches_tokens_and_specials_ignored(records, tokenizer):
    r = min((x for x in records if x["entities"]), key=lambda x: len(x["tokens"]))
    enc = encode(tokenizer, r["tokens"], r["labels"], 64, "I")
    assert len(enc["labels"]) == len(enc["input_ids"])
    assert enc["labels"][0] == IGNORE and enc["labels"][-1] == IGNORE
    words = labels_to_words(enc.word_ids(), enc["labels"], len(r["tokens"]))
    assert words == r["labels"]


def test_align_strategies():
    word_ids = [None, 0, 1, 1, 1, 2, None]
    word_labels = ["B-ИМЯ", "B-ДАТА", "O"]
    cons = align_labels(word_labels, word_ids, LABEL2ID, "I")
    ign = align_labels(word_labels, word_ids, LABEL2ID, "ignore")
    names = lambda ids: [LABELS[i] if i >= 0 else IGNORE for i in ids]
    assert names(cons) == [IGNORE, "B-ИМЯ", "B-ДАТА", "I-ДАТА", "I-ДАТА", "O", IGNORE]
    assert ign == [IGNORE, LABEL2ID["B-ИМЯ"], LABEL2ID["B-ДАТА"], IGNORE, IGNORE, LABEL2ID["O"], IGNORE]


def test_metric_hand_example():
    g1 = [{"type": "ИМЯ", "start": 0, "end": 6}, {"type": "ДАТА", "start": 10, "end": 20}, {"type": "ПОЧТА", "start": 30, "end": 45}]
    p1 = [{"type": "ИМЯ", "start": 0, "end": 6}, {"type": "ДАТА", "start": 10, "end": 18}, {"type": "МЕСТО", "start": 50, "end": 60}]
    g2 = [{"type": "ТЕЛЕФОН", "start": 0, "end": 12}]
    p2 = [{"type": "ТЕЛЕФОН", "start": 0, "end": 12}]
    res = score_records([g1, g2], [p1, p2])
    assert res["micro"]["tp"] == 2 and res["micro"]["fp"] == 2 and res["micro"]["fn"] == 2
    assert res["micro"]["f1"] == pytest.approx(0.5)
    assert res["per_class"]["ДАТА"] == {**res["per_class"]["ДАТА"], "tp": 0, "fp": 1, "fn": 1}
    assert res["missed_per_class"]["ПОЧТА"] == 1


def test_masking_removes_identifier_and_keeps_text():
    text = "Пациент Иванов Иван, телефон +7 900 000-00-00, полис 1234 567890."
    ents = rule_entities(text)
    masked, mapping, dropped = mask(text, ents)
    assert "+7 900 000-00-00" not in masked and "1234 567890" not in masked
    assert masked == "Пациент Иванов Иван, телефон [ТЕЛЕФОН], полис [ИДЕНТИФИКАТОР]."
    assert len(mapping) == 2 and dropped == []
    overlap = [{"type": "ИМЯ", "start": 8, "end": 19}, {"type": "ИМЯ", "start": 12, "end": 24}]
    masked2, mapping2, dropped2 = mask(text, overlap)
    assert masked2.startswith("Пациент [ИМЯ],") and len(dropped2) == 1
    assert mask("abc", [])[0] == "abc"


def test_rules():
    ents = rule_entities("Почта: test@example.org, тел. +7 900 000-00-00, полис 0000 000000, доза 500 мг")
    assert [(e["type"], e["text"]) for e in ents] == [("ПОЧТА", "test@example.org"), ("ТЕЛЕФОН", "+7 900 000-00-00"), ("ИДЕНТИФИКАТОР", "0000 000000")]


def test_model_checkpoint_schema():
    ckpt = ROOT / "models" / "rubert_s42.pt"
    if not ckpt.exists():
        pytest.skip("веса не обучены")
    state = torch.load(ckpt, map_location="cpu")
    assert state["classifier.weight"].shape == (len(LABELS), state["classifier.weight"].shape[1])

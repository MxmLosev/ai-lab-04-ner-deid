import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?<![\d-])(?:\+7|8)[\s(-]*9\d{2}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?![\d-])"
    r"|(?<![\d-])9\d{2}[ -]\d{3}[ -]\d{2}[ -]\d{2}(?![\d-])"
)
POLIS_RE = re.compile(r"(?<![\d-])\d{4} \d{6}(?![\d-])")

RULES = [("ПОЧТА", EMAIL_RE), ("ТЕЛЕФОН", PHONE_RE), ("ИДЕНТИФИКАТОР", POLIS_RE)]
RULE_CLASSES = ["ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР"]


def rule_entities(text):
    ents = []
    for etype, rx in RULES:
        for m in rx.finditer(text):
            ents.append({"start": m.start(), "end": m.end(), "type": etype, "text": m.group()})
    return ents

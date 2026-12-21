def resolve_spans(entities, text):
    valid, dropped = [], []
    for e in sorted(entities, key=lambda e: (e["start"], -e["end"])):
        if e["start"] < 0 or e["end"] > len(text) or e["start"] >= e["end"] or ("text" in e and text[e["start"]: e["end"]] != e["text"]):
            dropped.append(e)
            continue
        if valid and e["start"] < valid[-1]["end"]:
            dropped.append(e)
            continue
        valid.append(e)
    return valid, dropped


def mask(text, entities, marker="[{}]"):
    valid, dropped = resolve_spans(entities, text)
    out = text
    mapping = []
    for e in sorted(valid, key=lambda e: -e["start"]):
        m = marker.format(e["type"])
        out = out[: e["start"]] + m + out[e["end"] :]
        mapping.append({"marker": m, "type": e["type"], "start": e["start"], "end": e["end"], "text": text[e["start"]: e["end"]]})
    return out, list(reversed(mapping)), dropped

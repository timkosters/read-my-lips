"""Visual hypotheses, scored independently for language fit and visual evidence."""

import numpy as np
from speech import order


def words_case(s):
    return " ".join(("I" + w[1:] if w == "i" or w.startswith("i'") else w) for w in s.split())


def options(net, h, z, data, ctc=0.25, max_candidates=10):
    first = order(data, ctc)
    if not first:
        return []
    weights = np.array(data["weights"])
    choices = []
    names = {}
    for seq, _ in first[:max_candidates]:
        i = data["seqs"].index(seq)
        key = net.text(seq)
        names[key] = len(choices)
        choices.append(
            dict(
                line=key,
                ids=seq,
                att=float(weights @ data["att"][:, i]),
                vis=float(weights @ data["vis"][:, i]),
                reason="visual",
            )
        )
    return choices


def assign_language(lm, choices, context="", end=True):
    if not choices:
        return
    lines = [words_case(row["line"]) for row in choices]
    ll, lengths = lm.measure(lines, context, end)
    for r, p, n in zip(choices, ll, lengths):
        r.update(lm=float(p), count=int(n))


def scored(r, c=0.25, external=0.15, length=3.0):
    total = (
        (1 - c) * r["att"] + c * r["vis"] + external * (r.get("lm", 0) + length * r.get("count", 0))
    )
    return total

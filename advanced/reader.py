"""The local camera path. No access to recordings, reference text or prompts."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from revise import assign_language, options, scored
from speech import WordClock, decode_candidates, resample

# Chosen using only the practice folds and general development videos.
# Both candidates and the runner-up must originate in a camera model.
DEFAULTS = dict(ctc=0.18, language=0.22)
PERSONAL = dict(ctc=0.04, language=0.50)
RANKING = "v2.0"


def ranked(choices, ctc, language):
    ordered = sorted(
        (
            (scored(r, c=ctc, external=language), i)
            for i, r in enumerate(choices)
            if r["reason"] == "visual"
        ),
        key=lambda x: -x[0],
    )
    margin = ordered[0][0] - ordered[1][0] if len(ordered) > 1 else None
    return [choices[i] for _, i in ordered], margin


def read(
    net,
    lm,
    front,
    side=None,
    *,
    update=None,
    preview=False,
    gain=1.0,
    bonus=0.0,
    settings=None,
    observe=None,
):
    n = len(front)
    if not (8 <= n <= 206 and front.shape == (n, 88, 88) and front.dtype == np.uint8):
        raise ValueError("Invalid input")
    if side is not None and not (
        8 <= len(side) <= 206 and side.shape == (len(side), 88, 88) and side.dtype == np.uint8
    ):
        raise ValueError("Invalid side view")
    if not (gain in (0.8, 1.0, 1.2) and bonus in (-0.65, 0.0, 0.65)):
        raise ValueError("Invalid parameters")
    config = settings if settings is not None else PERSONAL if update else DEFAULTS
    start = perf_counter()
    batch = np.stack([front] if side is None else [front, resample(side, n)])
    # Still feeds and repeated frames should never turn into language.
    still = not np.any(front[1:] != front[0])
    if not still:
        h = net.encode(batch, gain, update)
        logp = net.probs(h)
        mx.eval(h, logp)
        z = np.asarray(logp)
    encoded = perf_counter()
    candidates = []
    suggested = []
    margin = None
    if not still:
        data = decode_candidates(net, h, z, weight=0.35, width=8, bonus=bonus)
        if data:
            candidates = options(net, h, z, data, ctc=0.12 if update else 0.3)
    decoded = perf_counter()
    visual, _ = ranked(candidates, config["ctc"], 0.0)
    if lm and candidates:
        assign_language(lm, candidates, end=not preview)
        suggested, margin = ranked(candidates, **config)
    if not suggested:
        suggested, margin = ranked(candidates, config["ctc"], 0.0)
    # In-process benchmark hook only. Never accept callbacks over the wire.
    if observe is not None:
        observe(suggested, z[0] if not still else None, config)
    if visual or suggested:
        clock = WordClock(z[0])
        group = visual[:6] + suggested[: 2 if preview else 1]
        clock.prepare(r["ids"] for r in group)

    def align(r):
        return clock(r["ids"])

    paths = [w for r in visual[:6] if (w := align(r))]
    result = align(suggested[0]) if suggested else []
    # A single runner-up lets the live view show agreement before a pause.
    # It cannot change the selected text, timings or the list of raw paths.
    runner = align(suggested[1]) if preview and len(suggested) > 1 else None

    def line(row):
        s = " ".join(w["text"] for w in row)
        return s[:1].upper() + s[1:]

    end = perf_counter()
    return {
        "engine": "metal",
        "models": 1,
        "views": len(batch),
        "adapted": bool(update),
        "language": bool(lm),
        "text": line(paths[0]) if paths else "",
        "paths": paths or [[]],
        "review": result,
        "reviewText": line(result),
        "candidates": len(candidates),
        **({"alternatives": [runner]} if runner else {}),
        "margin": None if margin is None else round(margin, 2),
        "uncertain": bool(result and margin is not None and margin < 1.0),
        "visionMs": round((encoded - start) * 1000, 1),
        "decodeMs": round((decoded - encoded) * 1000, 1),
        "languageMs": round((end - decoded) * 1000, 1),
        "computeMs": round((end - start) * 1000, 1),
    }

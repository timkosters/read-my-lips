"""Cross-score captions proposed by different visual speech encoders.
Sequences are joined only by text. Each reader uses its own vocabulary and
must be able to encode and score the entire candidate from the same video.
"""

from time import perf_counter

import mlx.core as mx
import numpy as np
from combine import support, visual
from personal import tokens
from revise import assign_language


def flare_scores(net, h, rows, names, share=0.35):
    native = {r["line"]: r for r in rows}
    others = {}
    result = {}
    for name in names:
        if name in native:
            row = native[name]
            result[name] = [row["score"], len(row["ids"])]
        else:
            try:
                seq = net.tokens(name)
            except (RuntimeError, ValueError):
                continue
            if len(seq) <= min(96, h.shape[1]):
                others[name] = seq
    if others:
        weights = [1.0] if h.shape[0] == 1 else [1.0 - share, share]
        keys = list(others)
        for i in range(0, len(keys), 12):
            part = keys[i : i + 12]
            paths = [others[k] for k in part]
            probs = np.asarray(weights) @ np.asarray(net.score(h, paths))
            for name, seq, p in zip(part, paths, probs):
                if np.isfinite(p):
                    result[name] = [float(p), len(seq)]
    return result


def cross_score(
    first,
    flare,
    x,
    lm,
    *,
    update=None,
    aux_update=None,
    faces=None,
    width=8,
    beam=8,
    cache=None,
    camera=None,
):
    if x.dtype != np.uint8 or x.ndim != 4 or x.shape[0] not in (1, 2) or x.shape[2:] != (88, 88):
        raise ValueError("Invalid batch of camera views")
    start = perf_counter()
    state = visual(first, x, update, width, 0.12 if update else 0.3, camera=camera)
    share = state["share"]
    a = perf_counter()
    b = perf_counter()
    h = flare.encode(x, faces, update=aux_update)
    mx.eval(h)
    weights = [1.0 - share, share] if len(x) > 1 else [1.0]
    rows = flare.beam(h, width=beam, weights=weights) if beam else []
    c = perf_counter()
    # Keep insertion order and remove repeated hypotheses.
    proposals = {"a": list(state["native"])[:width]}
    proposals["f"] = [r["line"] for r in rows]
    if cache is not None:
        cache.update(state=state, h=h, rows=rows)
    names = dict.fromkeys(s for group in proposals.values() for s in group if s and len(s) <= 400)
    primary = support(first, state, names, tokens)
    scores = {"a": primary}
    aux = flare_scores(flare, h, rows, names, share)
    choices = []
    for name in names:
        v = {"line": name}
        for key, entries in scores.items():
            if name in entries:
                seq, att, ctc, _ = entries[name]
                v[key] = [round(att, 5), round(ctc, 5), len(seq)]
        if name in aux:
            p, n = aux[name]
            v["f"] = [round(p, 5), n]
        for key, group in proposals.items():
            if name in group:
                v[key + "rank"] = group.index(name)
        choices.append(v)
    d = perf_counter()
    for start_pos in range(0, len(choices), 12):
        assign_language(lm, choices[start_pos : start_pos + 12])
    e = perf_counter()
    ts = np.array([start, a, b, c, d, e])
    return (
        dict(
            choices=choices,
            share=share,
            ms=np.round(np.diff(ts) * 1000, 2).tolist(),
            time=round((e - start) * 1000, 2),
        ),
        state["z"][0],
        primary,
    )


# Selected before replays on the separate check. Use one fixed set of weights
# across both camera counts. A personal encoder keeps the largest share.
GENERAL = (0.50, 0.18, 0.15, 2.0, 1.0)
PERSONAL = (0.20, 0.04, 0.50, 3.0, 1.5)
LENGTH_MIX = (8, 11)


def general_weight(candidates, personal):
    """Count words proposed independently of the 7B reader and any prompt.
    On continuous speech a heavy fluency prior can hide visual evidence.
    Keep the learned encoder in both cases, changing only the ranker.
    """
    if not personal:
        return 1.0
    lengths = [len(r["line"].split()) for r in candidates if "a" in r and "f" in r]
    if not lengths:
        return 0.0
    low, high = LENGTH_MIX
    return max(0.0, min(1.0, (float(np.median(lengths)) - low) / (high - low)))


def rank_joint(r, personal):
    mixture, ctc, language, unit, piece = PERSONAL if personal else GENERAL
    att, visual, _ = r["a"]
    aux, length = r["f"]
    return (
        (1 - mixture) * ((1 - ctc) * att + ctc * visual)
        + mixture * (aux + piece * length)
        + language * (r["lm"] + unit * r["count"])
    )


def blended(r, weight):
    if weight == 0:
        return rank_joint(r, True)
    if weight == 1:
        return rank_joint(r, False)
    return (1 - weight) * rank_joint(r, True) + weight * rank_joint(r, False)


def joint_read(
    first,
    flare,
    lm,
    front,
    side=None,
    *,
    update=None,
    expert=None,
    interim=None,
    camera=None,
    observe=None,
    verify_first=False,
    observe_quick=None,
    memo_scores=False,
):
    """Open-vocabulary second opinion at pauses. Keep first reader on unusable clips."""
    from speech import WordClock, resample

    start = perf_counter()
    if not np.any(front[1:] != front[:-1]):
        return None
    if side is not None and not np.any(side[1:] != side[:-1]):
        return None
    x = np.stack([front] if side is None else [front, resample(side, len(front))])
    cache = {} if expert is not None else None
    info, z, paths = cross_score(
        first, flare, x, lm, update=update, width=8 if update else 12, cache=cache, camera=camera
    )
    candidates = info["choices"]
    native = sorted([r for r in candidates if "arank" in r and "a" in r], key=lambda r: r["arank"])
    weight = general_weight(candidates, update is not None)

    def score(r):
        return blended(r, weight)

    joint = sorted([r for r in candidates if "a" in r and "f" in r], key=score, reverse=True)
    if not native or not joint:
        return None
    clock = WordClock(z)
    clock.prepare(paths[r["line"]][0] for r in native[:6] + joint[:6])

    def align(r):
        return clock(paths[r["line"]][0])

    visible = [w for r in native[:6] if (w := align(r))]
    chosen = align(joint[0])
    if not visible or not chosen:
        return None
    # Benchmark only. Snapshot the camera proposals before the additional
    # search can extend the list. Never accept a callback through the RPC.
    if observe_quick is not None:
        observe_quick([(score(row), row) for row in joint], align)

    def line(words):
        s = " ".join(w["text"] for w in words)
        return s[:1].upper() + s[1:]

    def pack(words, ranked, **extra):
        from disagreement import rivals

        # Offline experiments can inspect exactly the visual candidates used
        # here. No captions, targets or observer cross the live RPC boundary.
        if observe is not None:
            observe(
                "deep" if extra.get("deep") else "quick",
                [(float(value), align(item)) for value, item in ranked[:12]],
            )
        delta = ranked[0][0] - ranked[1][0] if len(ranked) > 1 else None
        # A word can have substantial support across several beams even if
        # none is the runner-up. Return real competing words only.
        for mass, pos, word, other in rivals(ranked)[:2]:
            if mass < 0.25:
                break
            if pos < len(words) and words[pos]["text"].lower() == word:
                words[pos]["other"] = other
        alternatives = [w for _, r in ranked[1:6] if (w := align(r))]
        a, _, f, c, d = info["ms"]
        if camera is not None and len(x) > 1:
            extra["phoneShare"] = round(info["share"], 4)
        return dict(
            engine="metal",
            models=2,
            verifier="flare",
            views=len(x),
            adapted=update is not None,
            language=True,
            text=line(visible[0]),
            paths=visible,
            review=words,
            reviewText=line(words),
            candidates=len(ranked),
            alternatives=alternatives,
            generalWeight=round(weight, 3),
            margin=round(delta, 2) if delta is not None else None,
            uncertain=delta is not None and delta < 1.0,
            visionMs=round(a + f, 1),
            decodeMs=c,
            languageMs=d,
            computeMs=round((perf_counter() - start) * 1000, 1),
            **extra,
        )

    fast = pack(chosen, [(score(c), c) for c in joint])
    if expert is None:
        return fast
    if interim is not None:
        interim(fast)
    # The fast answer is useful as soon as it is available. Only the third
    # pass may propose more paths, reusing the same visual features.
    review_start = perf_counter()
    try:
        from visual_llm import Opinion

        vote = Opinion(expert, share=info["share"], memo=memo_scores)
        proposals = vote.propose(cache["h"], joint if verify_first else ())
        known = {r["line"] for r in candidates}
        names = dict.fromkeys(n for n in proposals if n and len(n) <= 400 and n not in known)
        if names:
            primary = support(first, cache["state"], names, tokens)
            aux = flare_scores(flare, cache["h"], cache["rows"], names, info["share"])
            additions = []
            for name in names:
                if name not in primary or name not in aux:
                    continue
                seq, att, ctc, _ = primary[name]
                additions.append(dict(line=name, a=[att, ctc, len(seq)], f=aux[name]))
            assign_language(lm, additions)
            paths.update(primary)
            joint.extend(additions)
            joint.sort(key=score, reverse=True)
        ranked = vote.choose(joint, score)
        clock.prepare(paths[r["line"]][0] for _, r in ranked[:6])
        final = align(ranked[0][1])
        if not final:
            return fast
        return pack(
            final,
            ranked,
            deep=True,
            quick=chosen,
            quickMs=fast["computeMs"],
            confirmed=vote.confirmed,
            deepMs=round((perf_counter() - review_start) * 1000, 1),
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        ImportError,
    ):
        return fast

"""One vocabulary-free comparison of two independently trained lip readers.
Only video can supply a candidate. Each recognized string is retokenized when
necessary, then both independent visual models score its exact word sequence.
"""

from time import perf_counter

import numpy as np
from speech import decode_candidates, evidence, order


def visual(net, x, update=None, width=12, prefer=0.18, *, camera=None):
    start = perf_counter()
    h = net.encode(x, update=update)
    z = np.asarray(net.probs(h))
    share = 0.35 if len(x) == 1 or camera is None else float(camera(x, z))
    if not 0.0 <= share <= 1.0:
        raise ValueError("Invalid secondary camera share")
    data = decode_candidates(net, h, z, share, width)
    paths = order(data, prefer) if data else []
    native = {net.text(seq): seq for seq, _ in paths}
    return dict(
        h=h,
        z=z,
        data=data,
        native=native,
        share=share,
        ms=round((perf_counter() - start) * 1000, 1),
    )


def support(net, state, names, segmenter):
    native = state["native"]
    data = state["data"]
    if not data:
        return {}
    result = {}
    missing = {}
    w = np.array(data["weights"])
    for line in names:
        if line in native:
            seq = native[line]
            idx = data["seqs"].index(seq)
            result[line] = (
                seq,
                float(w @ data["att"][:, idx]),
                float(w @ data["vis"][:, idx]),
                names[line],
            )
            continue
        try:
            seq = tuple(segmenter(line))
        except (ValueError, RuntimeError):
            continue
        if not seq or len(seq) > min(72, state["h"].shape[1]) or net.text(seq) != line:
            continue
        missing[line] = seq
    if missing:
        paths = list(missing.values())
        att = w @ np.asarray(net.score(state["h"], paths))
        ctc = w @ evidence(state["z"], paths)
        for i, (line, seq) in enumerate(missing.items()):
            if np.isfinite(att[i] + ctc[i]) and ctc[i] > -1e6:
                result[line] = (seq, float(att[i]), float(ctc[i]), None)
    return result

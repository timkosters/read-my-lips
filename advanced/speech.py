"""Open vocabulary hypotheses, exact CTC evidence and word timestamps for live reading."""

import numpy as np
from metal import LABELS, text


def collapse(logp):
    ids = logp.argmax(axis=-1)
    return tuple(
        int(i)
        for j, i in enumerate(ids)
        if 1 < i < logp.shape[-1] - 1 and (not j or ids[j - 1] != i)
    )


def evidence(logp, paths):
    """Forward CTC likelihood, summing all valid alignments for each view and path."""
    b, t, v = logp.shape
    n = len(paths)
    width = max(map(len, paths)) * 2 + 1
    state = np.zeros((n, width), dtype=np.int32)
    ends = np.array(list(map(len, paths))) * 2
    for row, p in enumerate(paths):
        state[row, 1 : len(p) * 2 : 2] = p
    skip = (state[:, 2:] != 0) & (state[:, 2:] != state[:, :-2])
    obs = logp[:, :, state]
    a = np.full((b, n, width + 2), -1e9, dtype=np.float32)
    a[:, :, 2] = 0
    for i in range(t):
        x = np.logaddexp(a[:, :, 2:], a[:, :, 1:-1])
        x[:, :, 2:] = np.logaddexp(x[:, :, 2:], np.where(skip, a[:, :, 2:-2], -1e9))
        a[:, :, 2:] = x + obs[:, i]
    return np.logaddexp(a[:, np.arange(n), ends + 2], a[:, np.arange(n), ends + 1])


def alignment(z, tokens):
    """CTC Viterbi timestamps for the best token sequence only."""
    if not tokens:
        return []
    states = np.zeros(2 * len(tokens) + 1, dtype=np.int32)
    states[1::2] = tokens
    can_skip = (states[2:] != 0) & (states[2:] != states[:-2])
    x = np.full(len(states), -1e9, dtype=np.float32)
    x[0] = 0
    moves = np.full((3, len(states)), -1e9, dtype=np.float32)
    back = np.zeros((len(z), len(states)), dtype=np.int8)
    for i, obs in enumerate(z[:, states]):
        moves[0] = x
        moves[1, 1:] = x[:-1]
        moves[2, 2:] = np.where(can_skip, x[:-2], -1e9)
        back[i] = moves.argmax(axis=0)
        x = moves.max(axis=0) + obs
    pos = len(states) - 2 + int(x[-1] >= x[-2])
    if x[pos] < -1e8:
        return []
    times = [0] * len(tokens)
    for i in range(len(z) - 1, -1, -1):
        if pos % 2:
            times[pos // 2] = i
        pos -= int(back[i, pos])
    return times


def path_times(z, paths):
    """Align a list of hypotheses to a single visual posterior in one pass.

    Rows never share a predecessor. The blank, repeat-token constraint,
    tie order and earliest time for each token match alignment() above.
    """
    if len(paths) < 2:
        return [alignment(z, p) for p in paths]
    lengths = np.array([len(p) for p in paths])
    states = np.zeros((len(paths), 2 * lengths.max() + 1), dtype=np.int32)
    for row, tokens in zip(states, paths):
        row[1 : 2 * len(tokens) : 2] = tokens
    # No transition from a later state to an earlier one, so columns
    # beyond a path's own terminal blank cannot affect its backtrack.
    skip = (states[:, 2:] != 0) & (states[:, 2:] != states[:, :-2])
    if not lengths.any():
        return [[] for _ in paths]
    scores = np.full(states.shape, -1e9, dtype=np.float32)
    scores[:, 0] = 0
    moves = np.full((3, *states.shape), -1e9, dtype=np.float32)
    back = np.empty((len(z), *states.shape), dtype=np.int8)
    for i, obs in enumerate(z[:, states]):
        moves[0] = scores
        moves[1, :, 1:] = scores[:, :-1]
        moves[2, :, 2:] = np.where(skip, scores[:, :-2], -1e9)
        back[i] = moves.argmax(axis=0)
        scores = moves.max(axis=0) + obs
    results = []
    for j, length in enumerate(lengths.tolist()):
        end = 2 * length
        pos = end if scores[j, end] >= scores[j, end - 1] else end - 1
        if not length or scores[j, pos] < -1e8:
            results.append([])
            continue
        times = [0] * length
        trace = back[:, j, :]
        for i in range(len(z) - 1, -1, -1):
            if pos % 2:
                times[pos // 2] = i
            pos -= int(trace[i, pos])
        results.append(times)
    return results


def word_times(path, times, ms=40, labels=LABELS):
    words = []
    for token, i in zip(path, times):
        piece = labels[token]
        if not words or piece.startswith("▁"):
            words.append({"text": "", "at": round(i * ms)})
        words[-1]["text"] += piece.replace("▁", "").lower()
    for w in words:
        if w["text"] == "i" or w["text"].startswith("i'"):
            w["text"] = "I" + w["text"][1:]
    return [w for w in words if w["text"]]


def timed(z, path, ms=40, labels=LABELS):
    return word_times(path, alignment(z, path), ms, labels)


class WordClock:
    """One posterior per camera window. Share immutable times across passes."""

    def __init__(self, z):
        self.z = z
        self._times = {}

    def prepare(self, paths):
        group = [key for key in dict.fromkeys(map(tuple, paths)) if key not in self._times]
        if group:
            self._times.update(zip(group, path_times(self.z, group), strict=True))

    def __call__(self, path):
        key = tuple(path)
        if key not in self._times:
            self.prepare([key])
        # Output dictionaries are independent: marking review alternatives
        # must never modify a raw word or a previous interim response.
        return word_times(key, self._times[key])


def resample(a, count):
    if len(a) == count:
        return a
    return a[np.rint(np.linspace(0, len(a) - 1, count)).astype(int)]


def decode_candidates(net, h, z, weight=0.32, width=5, expand=False, bonus=0):
    b, n, _ = h.shape
    greedy = [collapse(logp) for logp in z]
    # Silence is decided visually. Autoregression alone may invent a sentence.
    if not any(greedy):
        return None
    weights = [1.0] if b == 1 else [1 - weight, weight]
    extra = []
    steps = min(64, max(8, max(map(len, greedy)) * 2 + 6))
    paths = net.generate(h, width, steps, weights=weights)
    if expand and b == 2:
        for i in range(b):
            extra.extend(net.generate(h[i : i + 1], width, steps)[:width])
    seqs = list(dict.fromkeys([k for k, _ in paths[: width * 2]] + [k for k, _ in extra] + greedy))
    seqs = [k for k in seqs if len(k) <= n and len(k) <= 72 and net.text(k)]
    if not seqs:
        return None
    att = net.score(h, seqs)
    costs = evidence(z, seqs)
    lens = np.array(list(map(len, seqs)))
    return {
        "seqs": seqs,
        "vis": costs + bonus * lens,
        "att": np.asarray(att),
        "greedy": greedy,
        "weights": weights,
        "to_text": net.text,
    }


def order(data, ctc=0.30, weight=None, length=0.0):
    weights = np.array(data["weights"] if weight is None else [1 - weight, weight])
    scores = weights @ ((1 - ctc) * data["att"] + ctc * data["vis"]) + length * np.array(
        [len(k) for k in data["seqs"]]
    )
    output = []
    known = set()
    for i in (-scores).argsort():
        key = data.get("to_text", text)(data["seqs"][i])
        if key in known or not np.isfinite(scores[i]) or scores[i] < -1e6:
            continue
        known.add(key)
        output.append((data["seqs"][i], float(scores[i])))
    return output

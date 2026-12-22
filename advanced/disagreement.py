"""Locate substitutions that different full captions make at the same word.

These are competing visual readings, never corrections or claims of certainty.
"""

import math


def pair_words(primary, other):
    """Align words to primary positions. Omit insertions, flag missing words."""
    n, m = len(primary), len(other)
    if not n:
        return []
    if not m:
        return [None] * n
    table = [list(range(m + 1))]
    for i, a in enumerate(primary, 1):
        above = table[-1]
        row = [i]
        for j, b in enumerate(other, 1):
            row.append(min(above[j - 1] + int(a != b), above[j] + 1, row[-1] + 1))
        table.append(row)
    aligned = [None] * n
    i, j = n, m
    while i and j:
        if table[i][j] == table[i - 1][j - 1] + int(primary[i - 1] != other[j - 1]):
            aligned[i - 1] = other[j - 1]
            i -= 1
            j -= 1
        elif table[i][j] == table[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return aligned


def rivals(ranked, temperature=1.0):
    """Group alternative hypotheses by aligned word instead of beam place."""
    if len(ranked) < 2:
        return []
    best, r = ranked[0]
    chosen = r["line"].lower().split()
    votes = [{} for _ in chosen]
    for score, candidate in ranked:
        if not math.isfinite(score):
            continue
        weight = math.exp(min(0.0, (score - best) / temperature))
        if weight < 0.0001:
            continue
        other = candidate["line"].lower().split()
        for group, word in zip(votes, pair_words(chosen, other)):
            group[word] = group.get(word, 0.0) + weight
    result = []
    for pos, (group, word) in enumerate(zip(votes, chosen)):
        if not group or not group.get(word):
            continue
        top = group[word]
        alt = max((k for k in group if k and k != word), key=group.get, default=None)
        if alt and group[alt] >= group.get(None, 0.0):
            result.append((group[alt] / (top + group[alt]), pos, word, alt))
    return sorted(result, key=lambda r: -r[0])

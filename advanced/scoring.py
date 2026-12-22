"""Compute word error rate. Each deletion, substitution or insertion costs one."""

import re


def words(s):
    return re.findall("[a-z0-9']+", s.replace("’", "'").lower())


def errors(reference, guess):
    a, b = words(reference), words(guess)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
    return row[-1]


class Comparison:
    """Totals only. Unread lines still cost the full reference length."""

    def __init__(self):
        self.counts = dict(lines=0, words=0, before=0, after=0, partial=0)

    def add(self, reference, before, after, complete=True):
        self.counts["lines"] += 1
        self.counts["words"] += len(words(reference))
        self.counts["before"] += errors(reference, before)
        self.counts["after"] += errors(reference, after)
        self.counts["partial"] += int(not complete)


def choose_motion(regular, dim):
    """Select the second update using only out-of-fold practice comparisons."""
    complete = all(
        m["lines"] == 20 and m["partial"] == 0 and m["after"] <= m["before"] for m in (regular, dim)
    )
    return complete and any(m["after"] < m["before"] for m in (regular, dim))


def approve(practice, check, live):
    """Require improvement on practice folds and a win without a timing regression."""
    if practice["lines"] != 20 or check["lines"] != 8 or live["lines"] != 8:
        return False
    if check["words"] != live["words"]:
        return False
    if any(
        m["words"] < 40 or m["partial"] or m["after"] * 2 >= m["words"]
        for m in (practice, check, live)
    ):
        return False
    wins = [m["before"] - m["after"] for m in (check, live)]
    return practice["after"] < practice["before"] and min(wins) >= 0 and max(wins) >= 2

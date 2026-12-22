"""Train two small visual adapters with fixed settings. Never fit on check clips."""

import base64
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import mlx.core as mx
import motion
import numpy as np
import personal
from scoring import Comparison, approve, choose_motion, words

from models import Models

RECIPE = dict(
    layer=6, mode="linear", epochs=2, lr=0.003, visual=0.25, anchor=0.25, batch=4, seed=19
)
PROMPTS = Path(__file__).with_name("prompts.json")


def read_clip(stream, index, reference, kind):
    frames, views = struct.unpack("<II", stream.read(8))
    if not 24 <= frames <= 206 or views not in (1, 2):
        raise ValueError("Invalid camera sample")
    pixels = np.frombuffer(stream.read(frames * views * 88 * 88), np.uint8).reshape(
        views, frames, 88, 88
    )
    return dict(
        index=index,
        ref=reference,
        meta=dict(kind=kind),
        front=pixels[0],
        side=pixels[1] if views == 2 else np.empty((0, 88, 88), dtype=np.uint8),
    )


def validate(rows, kind, seen, paired):
    if len(rows) != (20 if kind == "learn" else 8):
        raise ValueError("Missing clips")
    for row in rows:
        if row["meta"]["kind"] != kind or not words(row["ref"]):
            raise ValueError("Unexpected split")
        if bool(len(row["side"])) != paired:
            raise ValueError("Camera count changed")
        for clip in [row["front"]] + ([row["side"]] if paired else []):
            if clip.dtype != np.uint8 or clip.shape[1:] != (88, 88) or not 8 <= len(clip) <= 206:
                raise ValueError("Unexpected input dimensions")
            if not np.any(clip[1:] != clip[0]):
                raise ValueError("Frozen input")
            key = hashlib.sha256(clip.tobytes()).digest()
            if key in seen:
                raise ValueError("Reused clip")
            seen.add(key)


def cameras(row, view, dim=False):
    def adjust(x):
        if not dim:
            return x
        return np.clip(x.astype(float) * 0.81 - 3, 0, 255).astype(np.uint8)

    return adjust(row["front"]), adjust(row["side"]) if view == "pair" else None


def compare(metric, ref, before, after, deep=False):
    complete = not deep or bool(before.get("deep") and after.get("deep"))
    metric.add(ref, before["reviewText"], after["reviewText"], complete)


def fit_evaluate(models, practice, check_source, *, progress=lambda *args: None):
    """The evaluation supplier isn't opened until all parameters and choices are frozen.

    Each sample has two cuts of the same line. One retains subtle motions, the
    other follows the live caption boundaries. Both stay in the same fold.
    """
    deep = models.expert is not None
    paired = bool(len(practice[0]["side"]))
    views = ["front", "pair"] if paired else ["front"]
    seen = set()
    validate(practice, "learn", seen, paired)
    live = [r["window"] for r in practice]
    seen_live = set()
    validate(live, "learn", seen_live, paired)
    if [r["ref"] for r in live] != [r["ref"] for r in practice]:
        raise ValueError("Practice windows changed")
    cache = []
    features = []
    for i, row in enumerate(practice):
        cache.append(personal.prepare(models.vision, row, [RECIPE["layer"]]))
        if deep:
            features.append(motion.encode(models.second, models.expert, live[i]))
        progress("encode", i + 1, 20)
    metrics = {
        view: {
            part: Comparison()
            for part in ["practice", "regular", "dim", "quick", "deep", "livequick", "livedeep"]
        }
        for view in views
    }
    # Each fold withholds five complete utterances, including both camera views.
    # Compare the same input twice, changing only the proposed visual update.
    for fold in range(4):
        indices = [i for i in range(20) if i % 4 != fold]
        params, _ = personal.fit(models.vision, [cache[i] for i in indices], **RECIPE)
        update = personal.adapter(params, RECIPE["layer"])
        if deep:
            fitted, _ = motion.train(models.expert, [features[i] for i in indices])
            expert = motion.MotionReview(models.expert, fitted)
        for j, i in enumerate(range(fold, 20, 4)):
            row = practice[i]
            for view in views:
                m = metrics[view]
                x, y = cameras(row, view)
                compare(
                    m["practice"],
                    row["ref"],
                    models.predict(x, y),
                    models.predict(x, y, update=update),
                )
                if deep:
                    for part in ("regular", "dim"):
                        x, y = cameras(live[i], view, part == "dim")
                        a = models.predict(x, y, deep=True, update=update)
                        b = models.predict(x, y, deep=True, update=update, motion=expert)
                        compare(m[part], row["ref"], a, b, True)
            progress("folds", fold * 5 + j + 1, 20)
    progress("fit", 0, 2 if deep else 1)
    params, _ = personal.fit(models.vision, cache, **RECIPE)
    data, encoder_id = personal.pack(params, dict(**RECIPE, scale=1.0))
    update = personal.from_bytes(data, encoder_id)
    package = {"encoder": base64.b64encode(data).decode("ascii")}
    progress("fit", 1, 2 if deep else 1)
    report = {"version": 1, "encoder": encoder_id, "views": {}}
    use_motion = {}
    if deep:
        fitted, _ = motion.train(models.expert, features)
        data, report["motion"] = personal.pack(fitted, dict(**motion.RECIPE, scale=1.0))
        expert = motion.from_bytes(models.expert, data, report["motion"])
        package["motion"] = base64.b64encode(data).decode("ascii")
        for view, m in metrics.items():
            use_motion[view] = choose_motion(m["regular"].counts, m["dim"].counts)
        progress("fit", 2, 2)
    del features, cache
    mx.clear_cache()
    # Never use a test reference as a model input or for a parameter search.
    check = list(check_source())
    previous = seen | seen_live
    validate(check, "exam", previous.copy(), paired)
    validate([r["window"] for r in check], "exam", previous.copy(), paired)
    if {tuple(words(r["ref"])) for r in practice} & {tuple(words(r["ref"])) for r in check}:
        raise ValueError("Overlapping reference sentences")
    for i, row in enumerate(check):
        for prefix, clip in [("", row), ("live", row["window"])]:
            for view, m in metrics.items():
                x, y = cameras(clip, view)
                compare(
                    m[prefix + "quick"],
                    row["ref"],
                    models.predict(x, y),
                    models.predict(x, y, update=update),
                )
                if deep:
                    a = models.predict(x, y, deep=True)
                    b = models.predict(
                        x, y, deep=True, update=update, motion=expert if use_motion[view] else None
                    )
                    compare(m[prefix + "deep"], row["ref"], a, b, True)
        progress("check", i + 1, 8)
    for view, m in metrics.items():
        result = {"practice": m["practice"].counts, "motion": use_motion.get(view, False)}
        if deep:
            result["motionPractice"] = {k: m[k].counts for k in ("regular", "dim")}
        for name in ["quick", "deep"] if deep else ["quick"]:
            counts = m[name].counts
            window = m["live" + name].counts
            result[name] = dict(
                **counts, live=window, approved=approve(result["practice"], counts, window)
            )
        report["views"][view] = result
    return dict(report=report, **package)


def main():
    os.umask(0o077)
    mx.set_cache_limit(384 * 1024 * 1024)
    labels = json.loads(PROMPTS.read_text())

    def progress(stage, count, total):
        print(json.dumps(dict(stage=stage, count=count, total=total)), flush=True)

    def split(name, kind):
        rows = []
        for i, line in enumerate(labels[name]):
            row = read_clip(sys.stdin.buffer, i, line, kind)
            row["window"] = read_clip(sys.stdin.buffer, i, line, kind)
            rows.append(row)
        return rows

    progress("loading", 0, 1)
    models = Models(sys.argv[1] == "deep")
    practice = split("practice", "learn")
    result = fit_evaluate(models, practice, lambda: split("check", "exam"), progress=progress)
    # The parent keeps this in memory until the user explicitly saves.
    print(json.dumps(dict(profile=result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

import base64
import io
import json
import struct
import unittest

import mlx.core as mx
import motion
import numpy as np
import personal
from metal import MODEL, text
from scoring import Comparison, approve, choose_motion, errors, words
from train import PROMPTS, RECIPE, read_clip, validate
from worker import Profile, read_input

from models import Models


class CalibrationTests(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(errors("A quiet road", "a long road"), 1)
        self.assertEqual(errors("A quiet road", "A road"), 1)
        self.assertEqual(errors("A quiet road", "A very quiet road."), 1)
        self.assertEqual(errors("Don't stop!", "DON’T STOP"), 0)
        tally = Comparison()
        tally.add("A quiet road", "a road", "")
        self.assertEqual(tally.counts, dict(lines=1, words=3, before=1, after=3, partial=0))

    def test_prompt_tokenization(self):
        sets = json.loads(PROMPTS.read_text())
        for line in sets["practice"] + sets["check"]:
            self.assertEqual(text(personal.tokens(line)), " ".join(words(line)))
            self.assertLess(len(personal.tokens(line)), 24)

    def test_selection_rules(self):
        practice = dict(lines=20, words=130, before=20, after=15, partial=0)
        check = dict(lines=8, words=55, before=6, after=4, partial=0)
        self.assertTrue(approve(practice, check, check))
        for miss in (dict(lines=7), dict(after=5), dict(partial=1), dict(words=39)):
            self.assertFalse(approve(practice, {**check, **miss}, {**check, **miss}))
        self.assertFalse(approve({**practice, "after": 21}, check, check))
        self.assertTrue(approve(practice, check, {**check, "after": 6}))
        self.assertFalse(approve(practice, check, {**check, "after": 7}))
        self.assertTrue(choose_motion(practice, practice))
        self.assertFalse(choose_motion(practice, {**practice, "after": 21}))
        self.assertFalse(choose_motion(practice, {**practice, "partial": 1}))

    def test_split_and_shape_checks(self):
        data = struct.pack("<II", 24, 1) + bytes(24 * 88 * 88)
        row = read_clip(io.BytesIO(data), 0, "sample", "exam")
        with self.assertRaises(ValueError):
            personal.prepare(None, row)
        with self.assertRaises(ValueError):
            motion.encode(None, None, row)
        with self.assertRaises(ValueError):
            validate([row] * 8, "exam", set(), False)
        row["front"] = np.arange(24 * 88 * 88, dtype=np.uint8).reshape(24, 88, 88)
        with self.assertRaises(ValueError):
            validate([row] * 8, "exam", set(), False)
        with self.assertRaises(ValueError):
            read_clip(io.BytesIO(data[:-2]), 0, "sample", "learn")
        with self.assertRaises(ValueError):
            read_input(io.BytesIO(struct.pack("<IHH", 207, 2, 0)))

    def test_weights_are_verified_and_change_features(self):
        params = personal.initial("linear")
        params["bias"] = mx.full((768,), 0.01)
        data, digest = personal.pack(params, {**RECIPE, "scale": 1.0})
        layer, transform = personal.from_bytes(data, digest)
        self.assertEqual(layer, 6)
        self.assertGreater(float(transform(mx.zeros((1, 8, 768))).sum()), 0.0)
        with self.assertRaises(ValueError):
            personal.from_bytes(data, "bad")
        params["bias"] = mx.full((768,), float("nan"))
        bad, digest = personal.pack(params, {**RECIPE, "scale": 1.0})
        with self.assertRaises(ValueError):
            personal.from_bytes(bad, digest)

    def test_training_changes_visual_features_and_can_be_reloaded(self):
        # Synthetic moving shapes exercise training and serialization, not speech accuracy.
        deep = (MODEL / "flare-llm.safetensors").exists() and (
            MODEL / "Qwen2.5-7B-4bit" / "model.safetensors"
        ).exists()
        mx.set_cache_limit(384 * 1024 * 1024)
        models = Models(deep)
        frames = np.full((32, 88, 88), 120, np.uint8)
        for i, frame in enumerate(frames):
            gap = 1 + i % 8
            frame[44 - gap : 45 + gap, 16:72] = 40
        row = dict(front=frames, side=[], index=0, ref="a moving shape", meta=dict(kind="learn"))
        sample = personal.prepare(models.vision, row, [RECIPE["layer"]])
        params, loss = personal.fit(models.vision, [sample], **RECIPE)
        self.assertTrue(np.isfinite(loss).all())
        self.assertTrue(bool(mx.any(params["bias"] != 0)))
        self.assertTrue(bool(mx.any(params["up"] != 0)))
        report = {
            "version": 1,
            "views": {
                "front": {"quick": {"approved": True}, "deep": {"approved": deep}, "motion": deep}
            },
        }
        obj = {"report": report}

        def pack(name, tensors, recipe):
            data, report[name] = personal.pack(tensors, {**recipe, "scale": 1.0})
            obj[name] = base64.b64encode(data).decode()

        pack("encoder", params, RECIPE)
        if deep:
            features = motion.encode(models.second, models.expert, row)
            weights, losses = motion.train(models.expert, [features])
            self.assertTrue(np.isfinite(losses).all())
            self.assertTrue(bool(mx.any(weights["velocity"] != 0)))
            pack("motion", weights, motion.RECIPE)
        self.assertNotIn(row["ref"], json.dumps(obj))
        profile = Profile(models, json.dumps(obj))
        self.assertEqual(profile.select("pair", "quick"), (None, None))
        update, expert = profile.select("front", "deep" if deep else "quick")
        self.assertEqual(expert is not None, deep)
        original = models.vision.encode(frames[None])
        tuned = models.vision.encode(frames[None], update=update)
        self.assertTrue(bool(mx.any(tuned != original)))
        # Zero motion is a valid empty result even with a personal profile.
        still = np.zeros_like(frames)
        answer = models.predict(still, deep=deep, update=update, motion=expert)
        self.assertEqual(answer["review"], [])
        self.assertTrue(answer["adapted"])

    def test_no_profile_no_update(self):
        self.assertEqual(Profile(None, None).select("front", "quick"), (None, None))

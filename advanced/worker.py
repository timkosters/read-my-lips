"""One local inference process. The wire format contains no text input or file paths."""

import base64
import json
import struct
import sys

import mlx.core as mx
import motion
import numpy as np
import personal

from models import Models


def send(kind, value):
    print(json.dumps({kind: value}, allow_nan=False), flush=True)


class Profile:
    def __init__(self, models, package):
        self.views = {}
        self.update = self.motion = None
        if not package:
            return
        profile = json.loads(package)
        report = profile["report"]
        if report["version"] != 1:
            raise ValueError("Incompatible profile")
        self.views = report["views"]
        self.update = personal.from_bytes(
            base64.b64decode(profile["encoder"], validate=True), report["encoder"]
        )
        if models.expert is not None and "motion" in report:
            self.motion = motion.from_bytes(
                models.expert, base64.b64decode(profile["motion"], validate=True), report["motion"]
            )

    def select(self, view, mode):
        entry = self.views.get(view, {})
        if entry.get(mode, {}).get("approved") is not True:
            return None, None
        return self.update, self.motion if mode == "deep" and entry.get("motion") else None


def read_input(stream):
    header = stream.read(8)
    if not header:
        return None
    n, views, flags = struct.unpack("<IHH", header)
    if not 8 <= n <= 206 or views not in (1, 2) or flags > 7:
        raise ValueError("Invalid camera request")
    a = np.frombuffer(stream.read(n * views * 88 * 88), np.uint8).reshape(views, n, 88, 88)
    return a, flags


def main():
    mx.set_cache_limit(384 * 1024 * 1024)
    stream = sys.stdin.buffer
    length = struct.unpack("<I", stream.read(4))[0]
    if length > 300000:
        raise ValueError("Profile too large")
    package = stream.read(length)
    models = Models(sys.argv[1] == "deep")
    profile = Profile(models, package)
    send("ready", True)
    while True:
        item = read_input(stream)
        if item is None:
            return
        a, flags = item
        preview, deep, custom = bool(flags & 1), bool(flags & 2), bool(flags & 4)
        view = "pair" if len(a) > 1 else "front"
        update, expert = (
            profile.select(view, "deep" if deep and not preview else "quick")
            if custom
            else (None, None)
        )
        try:
            result = models.predict(
                a[0],
                a[1] if len(a) > 1 else None,
                update=update,
                motion=expert,
                deep=deep,
                preview=preview,
                interim=lambda v: send("interim", v),
            )
            send("result", result)
        except (RuntimeError, TypeError, ValueError, IndexError, KeyError, ArithmeticError):
            send("error", True)
        finally:
            del a, item


if __name__ == "__main__":
    main()

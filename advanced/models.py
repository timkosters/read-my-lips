"""Shared inference path for live windows and calibration checks."""

from fluency import Fluency
from fusion import joint_read
from metal import MODEL, Vision
from reader import read


class Models:
    def __init__(self, deep):
        self.vision = Vision()
        self.language = Fluency()
        self.second = self.expert = None
        if deep:
            from flare import installed as checker
            from visual_llm import installed as expert

            self.second = checker(MODEL)
            self.expert = expert(MODEL)
            if self.second is None or self.expert is None:
                raise ValueError("Deep model installation could not be verified")

    def predict(
        self, front, side=None, *, deep=False, update=None, motion=None, preview=False, interim=None
    ):
        if deep and not preview:
            if self.expert is None:
                raise ValueError("Deep review unavailable")
            result = joint_read(
                self.vision,
                self.second,
                self.language,
                front,
                side,
                update=update,
                expert=motion or self.expert,
                interim=interim,
            )
            if result is not None:
                result["motion"] = bool(result.get("deep") and motion is not None)
                return result
        return read(self.vision, self.language, front, side, update=update, preview=preview)

"""Glue between the relay and the cups tools (gray-out and best-of-N).

The relay stays generic: it calls ``request_hook`` before forwarding a request and,
when ``best_of_n`` is above 1, ``reply_selector`` to choose among the replies.
Both read what the current step needs from ``agent.view_policy``.
"""

from __future__ import annotations

from demos.cups import imaging
from demos.cups.grayout import GrayOutConfig, analyze_front, gray_pixels
from demos.cups.selectors import select_blobs
from demos.cups.bestofn import pick_closest


class CupsHooks:
    def __init__(self, gray_out=False, calibration=None, cfg=GrayOutConfig()):
        self.gray_out = gray_out
        self.calibration = calibration
        self.cfg = cfg

    @property
    def wants_scene(self):
        return self.gray_out or self.calibration is not None

    def request_hook(self, observation, agent):
        """Look at the front frame; optionally gray out cups. Returns (notes, originals).

        ``originals`` maps a name to the unedited payload so the recorder can save
        both versions. Edits go straight into ``observation``. Never raises into the
        relay (the relay also guards it): on any trouble the frame goes out untouched.
        """
        policy = getattr(agent, "view_policy", None)
        if policy is None or not self.wants_scene:
            return {}, {}
        images = observation["observation"]["images"]
        original = images.get("front")
        if original is None:
            return {"cups": "no front camera"}, {}
        rgb = imaging.decode_rgb(original)
        scene, labels = analyze_front(rgb, policy["keep"], self.cfg)
        notes = {"step": policy["step"], "keep": policy["keep"], "cups": len(scene.blobs),
                 "kept": len(scene.kept), "grayed": len(scene.grayed)}
        target_px = scene.target_px
        if policy["target"] != "keep":
            chosen = select_blobs(scene.blobs, policy["target"])
            target_px = (sum(b.cx for b in chosen) / len(chosen),
                         sum(b.cy for b in chosen) / len(chosen)) if chosen else None
        if target_px is not None:
            notes["target_px"] = [round(target_px[0], 1), round(target_px[1], 1)]
            if self.calibration is not None:
                x, y = self.calibration.project(target_px)
                notes["target_xy_m"] = [round(x, 4), round(y, 4)]
                notes["arm"] = policy["arm"]
        if not (self.gray_out and scene.grayed):
            return notes, {}
        edited = gray_pixels(rgb, labels, [b.label for b in scene.grayed],
                             [b.label for b in scene.kept], self.cfg)
        images["front"] = imaging.encode_like(original, edited, self.cfg.jpeg_quality)
        return notes, {"front_original": original}

    def reply_selector(self, replies, notes):
        target = notes.get("target_xy_m")
        if target is None:
            return 0, {"reason": "no_target"}
        return pick_closest(replies, target, notes.get("arm", "either"))

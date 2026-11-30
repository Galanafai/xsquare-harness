"""Render a saved Mac rollout as a slow, three-camera MP4."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def render_replay(path):
    trace = json.loads((path / "trace.json").read_text())
    settings = json.loads((path / "settings.json").read_text())
    cup = settings["instruction"] == "Pick up the green cup and place it on the tray"
    title = "WALLX / GREEN CUP TO TRAY / OFFICIAL LEGACY SDK GEOMETRY" if cup else (
        "WALLX / V12 PICKUP / OFFICIAL LEGACY SDK GEOMETRY"
    )
    font = ImageFont.load_default(size=19)
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format",
        "rgb24", "-video_size", "1280x440", "-framerate", "8", "-i", "-",
        "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags",
        "+faststart", str(path / ("wallx-cup-on-tray.mp4" if cup else "wallx-mac.mp4")),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index, state in enumerate(trace):
            frame = Image.new("RGB", (1280, 440), (18, 23, 32))
            draw = ImageDraw.Draw(frame)
            draw.text((16, 9), title, font=font, fill="white")
            for column, (name, label) in enumerate((
                ("front", "External camera"), ("left_wrist", "Left wrist"),
                ("right_wrist", "Right wrist"),
            )):
                x = 16 + column * 420
                draw.text((x, 45), label, font=font, fill="#b8cde4")
                with Image.open(path / f"{index:03}" / f"{name}.jpg") as image:
                    frame.paste(image.resize((408, 306)), (x, 74))
            displacement = state["prop_lift_mm"]
            part = "Cup" if cup else "Blue part"
            draw.text((16, 392), f"Frame {index:02}/{len(trace)-1}  |  "
                      f"{part} vertical displacement: {displacement:+.1f} mm",
                      font=font, fill="white")
            draw.text((16, 416), "Mac / MuJoCo  |  Recorded cloud actions  |  Slow replay",
                      font=font, fill="#b8cde4")
            encoder.stdin.write(frame.tobytes() * (9 if index in (0, len(trace)-1) else 1))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not encode the replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    render_replay(parser.parse_args().run_directory)

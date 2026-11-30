"""Export a recorded stereo hinge experiment as a three-view MP4."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def export(path):
    summary = json.loads((path / "summary.json").read_text())
    font = ImageFont.load_default(size=21)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", "1280x448", "-framerate", "14",
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(path / "hinge-replay.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index, phase in enumerate(summary["timeline"]):
            frame = Image.new("RGB", (1280, 448), "#151c28")
            draw = ImageDraw.Draw(frame)
            draw.text((16, 10), "V12 SNAPFIT CARROT  /  COVER ASSEMBLY", font=font, fill="white")
            for column, (key, label) in enumerate((
                ("front", "External camera"), ("left_wrist", "Left wrist"), ("right_wrist", "Right wrist"),
            )):
                x = 16 + 420 * column
                draw.text((x, 48), label, font=font, fill="#c3d8ef")
                with Image.open(path / f"{index:03}" / f"{key}.jpg") as view:
                    frame.paste(view.resize((408, 306)), (x, 77))
            draw.text((16, 391), phase, font=font, fill="white")
            draw.text((16, 419), "Stereo vision control  |  Idealized hinge retention  |  No WALLX actions",
                      font=font, fill="#c3d8ef")
            hold = 20 if index == len(summary["timeline"]) - 1 else 1
            encoder.stdin.write(frame.tobytes() * hold)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not encode hinge replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    export(parser.parse_args().run_directory)

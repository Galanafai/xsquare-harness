"""Recommended SnapFit Carrot grasp feature - schematic (Pillow only).

Panel A: end view - the boss at the part's centre, fingers descending either side.
Panel B: top view  - move the grasp feature from the pad's current edge position
                     to the part's centre of mass.
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
OUT = Path("demos/demo_2_snapfit_carrot/simulation_evidence/grasp-feature-proposal.png")

S = 2
W, H = 1900, 1360

INK = (30, 34, 42)
MUTED = (104, 112, 126)
ACCENT = (206, 88, 38)
COM = (198, 40, 40)
BODY = (233, 237, 243)
CAVITY = (214, 220, 230)
WHITE = (253, 253, 251)
FINGER = (54, 58, 66)
PAD = (110, 118, 132)
GROUND = (150, 150, 150)


def font(size):
    return ImageFont.truetype(FONT, int(size * S), index=0)


class Sheet:
    def __init__(self):
        self.image = Image.new("RGB", (W * S, H * S), (249, 250, 252))
        self.draw = ImageDraw.Draw(self.image)

    def text(self, xy, value, size=19, fill=INK, anchor="la"):
        for index, line in enumerate(value.split("\n")):
            self.draw.text((xy[0] * S, (xy[1] + index * size * 1.32) * S), line,
                           font=font(size), fill=fill, anchor=anchor if index == 0 else "la")

    def line(self, pts, fill=INK, width=2.0, dash=None):
        if dash is None:
            self.draw.line([(x * S, y * S) for x, y in pts], fill=fill, width=max(1, int(width * S)))
            return
        (x0, y0), (x1, y1) = pts
        length = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(length / (dash * 2)))
        for index in range(steps):
            a = index / steps
            b = min(1.0, a + 0.55 / steps)
            self.draw.line([((x0 + (x1 - x0) * a) * S, (y0 + (y1 - y0) * a) * S),
                            ((x0 + (x1 - x0) * b) * S, (y0 + (y1 - y0) * b) * S)],
                           fill=fill, width=max(1, int(width * S)))

    def rect(self, box, fill=None, outline=INK, width=2.0, radius=0):
        values = [box[0] * S, box[1] * S, box[2] * S, box[3] * S]
        if radius:
            self.draw.rounded_rectangle(values, radius=radius * S, fill=fill,
                                        outline=outline, width=int(width * S) if outline else 0)
        else:
            self.draw.rectangle(values, fill=fill, outline=outline,
                                width=int(width * S) if outline else 0)

    def polygon(self, points, fill, outline=None, width=2.0):
        self.draw.polygon([(x * S, y * S) for x, y in points], fill=fill,
                          outline=outline, width=int(width * S) if outline else 0)

    def arrow(self, start, end, fill=ACCENT, width=2.2, head=11, both=False):
        self.line([start, end], fill, width)
        ends = [(start, end)] + ([(end, start)] if both else [])
        for a, b in ends:
            angle = math.atan2(b[1] - a[1], b[0] - a[0])
            for side in (+1, -1):
                self.line([b, (b[0] - head * math.cos(angle - side * 0.42),
                               b[1] - head * math.sin(angle - side * 0.42))], fill, width)

    def leader(self, label_xy, target_xy, size=14, fill=ACCENT, anchor="la"):
        self.text(label_xy, "", size, fill)
        self.line([label_xy, target_xy], fill, 1.2)
        self.draw.ellipse([(target_xy[0] - 3) * S, (target_xy[1] - 3) * S,
                           (target_xy[0] + 3) * S, (target_xy[1] + 3) * S], fill=fill)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.resize((W, H), Image.LANCZOS).save(path)
        print(f"written {path}")


def panel_a(sheet):
    mm = 4.2
    ground = 790
    part_w, part_h = 80 * mm, 51 * mm
    ox = 300
    oy = ground - part_h
    cx = ox + part_w / 2

    sheet.text((100, 84), "A. 端视图（沿零件长度方向看）", 24, INK)
    sheet.text((100, 120), "夹指从上方下探，夹住位于质心的抓取凸台", 16, MUTED)

    sheet.line([(ox - 70, ground), (ox + part_w + 90, ground)], GROUND, 2.2)
    sheet.text((ox + part_w + 70, ground - 8), "桌面", 14, MUTED, "lm")
    sheet.rect((ox, oy, ox + part_w, ground), BODY, INK, 2.0, radius=9)
    sheet.rect((ox + 9, oy + 9, ox + part_w - 9, ground - 9), CAVITY, MUTED, 1.2, radius=5)
    sheet.text((ox, ground + 14), "B 主体（现设计 C 形壳，横截面 80 × 51）", 14, MUTED)

    boss_w, boss_h = 22 * mm, 30 * mm
    bx0, bx1 = cx - boss_w / 2, cx + boss_w / 2
    by0, by1 = oy - boss_h, oy
    chamfer = boss_w * 0.12
    sheet.polygon([(bx0, by1), (bx0, by0 + chamfer), (bx0 + chamfer, by0),
                   (bx1 - chamfer, by0), (bx1, by0 + chamfer), (bx1, by1)], WHITE, INK, 2.0)
    sheet.text((cx, (by0 + by1) / 2 + 6), "白色顶面", 14, MUTED, "mm")
    sheet.text((cx, (by0 + by1) / 2 + 24), "(VLA 靶标)", 13, MUTED, "mm")

    gap = 5 * mm
    finger_w = 16 * mm
    top = by0 - 150
    for sign in (-1, 1):
        x_in = cx + sign * (boss_w / 2 + gap)
        x_out = x_in + sign * finger_w
        sheet.rect((min(x_in, x_out), top, max(x_in, x_out), by1 - 6), FINGER, None, 0, radius=4)
        sheet.rect((min(x_in, x_in + sign * 6 * mm), by1 - 30,
                    max(x_in, x_in + sign * 6 * mm), by1 - 6), PAD, None, 0)
    sheet.arrow((cx - boss_w / 2 - gap - finger_w - 70, by0 + 30),
                (cx - boss_w / 2 - gap - finger_w - 8, by0 + 30))
    sheet.arrow((cx + boss_w / 2 + gap + finger_w + 70, by0 + 30),
                (cx + boss_w / 2 + gap + finger_w + 8, by0 + 30))
    sheet.text((cx, top - 34), "官方 G 夹爪（平行夹爪，闭合方向 ↔，开口 105）", 14, INK, "ma")

    # width dimension inside the body (clear of the fingers)
    y_w = by1 + 34
    sheet.line([(bx0, by1 + 6), (bx0, y_w + 8)], MUTED, 1.1)
    sheet.line([(bx1, by1 + 6), (bx1, y_w + 8)], MUTED, 1.1)
    sheet.arrow((bx0, y_w), (bx1, y_w), MUTED, 1.4, 9, both=True)
    sheet.text((cx, y_w + 14), "宽 22（20–25）", 14, MUTED, "ma")

    # height dimension to the right of the right finger
    x_h = cx + boss_w / 2 + gap + finger_w + 34
    sheet.line([(bx1 + 3, by0), (x_h + 8, by0)], MUTED, 1.1)
    sheet.line([(bx1 + 3, by1), (x_h + 8, by1)], MUTED, 1.1)
    sheet.arrow((x_h, by0), (x_h, by1), MUTED, 1.4, 9, both=True)
    sheet.text((x_h + 12, (by0 + by1) / 2 - 8), "高 30（25–35）", 14, MUTED, "lm")

    # chamfer callout
    sheet.text((bx0 + 6, by0 + 10), "12°", 12, ACCENT, "la")

    # clearance callouts, labels in the free margin at the left
    for sign in (-1, 1):
        x0 = cx + sign * boss_w / 2
        x1 = cx + sign * (boss_w / 2 + gap)
        sheet.arrow((x0, by0 + 34), (x1, by0 + 34), ACCENT, 1.3, 7, both=True)
    sheet.text((x_h + 12, by1 + 34), "两侧各 ≥30 净空", 14, ACCENT, "lm")
    sheet.text((150, 200), "上方 ≥35 净空", 15, ACCENT)
    sheet.line([(150, 232), (cx, 232)], ACCENT, 1.2)
    sheet.line([(cx, 232), (cx, by0 - 8)], ACCENT, 1.2)
    sheet.draw.ellipse([(cx - 3) * S, (by0 - 11) * S, (cx + 3) * S, (by0 - 5) * S], fill=ACCENT)

    comy = oy + part_h * 0.55
    sheet.draw.ellipse([(cx - 8) * S, (comy - 8) * S, (cx + 8) * S, (comy + 8) * S],
                       outline=COM, width=int(1.8 * S))
    sheet.line([(cx - 18, comy), (cx + 18, comy)], COM, 1.4)
    sheet.line([(cx, comy - 18), (cx, comy + 18)], COM, 1.4)
    sheet.text((cx + 24, comy - 8), "质心", 15, COM, "lm")


def panel_b(sheet):
    mm = 2.35
    ox, oy = 1210, 250
    w, h = 80 * mm, 200 * mm
    sheet.text((1090, 84), "B. 俯视图", 24, INK)
    sheet.text((1090, 120), "抓取特征要从边沿移到质心（现设计偏 24 mm）", 16, MUTED)
    sheet.rect((ox, oy, ox + w, oy + h), BODY, INK, 2.0, radius=7)

    pad_w, pad_h = 10.5 * mm, 64.7 * mm
    px0 = ox + 8
    py0 = oy + h / 2 - pad_h / 2
    for y in range(int(py0), int(py0 + pad_h), 14):
        sheet.line([(px0, y), (px0 + pad_w, y)], ACCENT, 1.3)
        sheet.line([(px0, min(y + 7, py0 + pad_h)), (px0 + pad_w, min(y + 7, py0 + pad_h))], (249, 250, 252), 2.6)
    sheet.line([(px0 + pad_w, py0), (px0 + pad_w, py0 + pad_h)], ACCENT, 1.3)
    sheet.text((px0 - 16, py0 - 86), "现设计白垫\n偏心 24", 14, ACCENT, "ra")
    sheet.line([(px0 + pad_w / 2, py0), (px0 - 10, py0 - 24)], ACCENT, 1.1)

    cx, cy = ox + w / 2, oy + h / 2
    boss_w, boss_h = 22 * mm, 65 * mm
    sheet.draw.rounded_rectangle([(cx - boss_w / 2) * S, (cy - boss_h / 2) * S,
                                 (cx + boss_w / 2) * S, (cy + boss_h / 2) * S],
                                radius=4 * S, fill=WHITE, outline=INK, width=int(2.0 * S))
    sheet.text((cx + 46, cy - boss_h / 2 - 6), "新：抓取凸台", 14, INK, "la")
    sheet.arrow((px0 + pad_w + 8, cy + pad_h / 2 + 26), (cx - boss_w / 2 - 8, cy + boss_h / 2 + 2))
    sheet.text((px0 + pad_w + 12, cy + pad_h / 2 + 34), "移到质心", 14, ACCENT, "la")

    sheet.draw.ellipse([(cx - 8) * S, (cy - 8) * S, (cx + 8) * S, (cy + 8) * S],
                       outline=COM, width=int(1.8 * S))
    sheet.line([(cx - 18, cy), (cx + 18, cy)], COM, 1.4)
    sheet.line([(cx, cy - 18), (cx, cy + 18)], COM, 1.4)
    sheet.text((cx + 24, cy - 20), "质心", 15, COM, "lm")

    y_dim = oy + h + 34
    sheet.arrow((ox, y_dim), (ox + w, y_dim), MUTED, 1.4, 9, both=True)
    sheet.text((ox + w / 2, y_dim + 12), "80", 14, MUTED, "ma")
    sheet.text((ox + w + 12, oy + h / 2), "200", 14, MUTED, "lm")
    sheet.arrow((cx - boss_w / 2, y_dim + 42), (cx + boss_w / 2, y_dim + 42), MUTED, 1.4, 9, both=True)
    sheet.text((cx, y_dim + 54), "22", 14, MUTED, "ma")
    sheet.text((cx, y_dim + 78), "沿长度 50–70（与现白垫同长）", 13, MUTED, "ma")


def notes(sheet):
    y = 960
    sheet.text((100, y), "改造要点（数据来自这套仿真实测）", 22, INK)
    rows = [
        ("抓取点 = 质心 ±5 mm（X / Y 都要）",
         "白垫偏心 24 mm 时本体能抬 77 mm，但零件离桌间隙只到 27.6 mm 就滑脱；改抓质心附近后间隙 115.5 mm，稳定不滑。"),
        ("“贴片”改为“凸台”，侧面平行",
         "22 × 14 × 30 mm；侧面平行才有面接触（现在夹到的是上沿棱边），顶面 12° 倒角自定心，白色留给 VLA 当靶标。"),
        ("周边 30 mm、上方 35 mm 净空",
         "指尖长 140、宽约 18.5、厚 8.6 mm；现在手指会先压在零件肩部（实测接触法向竖直）。"),
        ("减重，或直接用 100% 尺寸（v11 几何）",
         "200% 下约 0.3 kg、力臂 24 mm；100% 版本质量约 1/8、力臂 12 mm，对夹爪友好得多。"),
    ]
    for index, (head, body) in enumerate(rows):
        top = y + 40 + index * 66
        sheet.text((100, top), f"{index + 1}.", 17, ACCENT)
        sheet.text((126, top), head, 16, INK)
        sheet.text((126, top + 24), body, 15, (70, 76, 88))
    sheet.text((100, y + 40 + 4 * 66 + 16),
               "夹爪参考：官方 G 夹爪最大开口 105 mm；实测限力闭合可在本体建立 35.8 N 夹持，"
               "保持 0.3 kg 只需 μ ≥ 0.16（夹指 μ = 2.6）。", 14, MUTED)


def main():
    sheet = Sheet()
    panel_a(sheet)
    panel_b(sheet)
    notes(sheet)
    sheet.save(OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Draw every Kafila app icon from the caravan strip.

The strip is four unequal blocks: the model divided by capacity, the widest
dyed saffron (brand guide, "Kafila Identity"). It is only rectangles, so each
icon is drawn at its own size rather than scaled from one bitmap, and small
sizes follow the guide's rules: gaps widen at 32 px and the strip drops to
three blocks at 16 px.

Run from the repository root; the outputs are committed, so this only needs
running when the mark changes. Requires Pillow, and iconutil (macOS) for the
.icns.

    python3 scripts/brand/make_icons.py
"""

import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

BG = (0x14, 0x14, 0x14, 255)
PANEL_EDGE = (0x2A, 0x27, 0x24, 255)
SAFFRON = (0xC0, 0x8A, 0x2E, 255)
SAND = (0xD9, 0xCD, 0xB8, 255)

# Block widths as the guide sets them: 24 : 16 : 13 : 8 GB of working set.
WEIGHTS = [24, 16, 13, 8]


def strip_blocks(width, height, px):
    """The strip's blocks as (x0, x1, fill), fitted to width at icon size px."""
    weights = WEIGHTS if px > 16 else WEIGHTS[:3]
    gap_ratio = 0.06 if px > 32 else 0.10  # gaps widen at small sizes
    gaps = len(weights) - 1
    gap = width * gap_ratio
    unit = (width - gap * gaps) / sum(weights)
    x, blocks = 0.0, []
    for i, w in enumerate(weights):
        blocks.append((x, x + w * unit, SAFFRON if i == 0 else SAND))
        x += w * unit + gap
    return blocks


def draw_strip(draw, box, px, mono=None):
    """Draw the strip into box (x0, y0, x1, y1); mono paints every block one colour."""
    x0, y0, x1, y1 = box
    for bx0, bx1, fill in strip_blocks(x1 - x0, y1 - y0, px):
        draw.rectangle(
            [round(x0 + bx0), round(y0), round(x0 + bx1) - 1, round(y1) - 1],
            fill=mono or fill,
        )


def app_icon(px, rounded_body):
    """The app icon: the strip on the dark panel.

    rounded_body draws macOS's rounded square inside the canvas margin (824
    of 1024); otherwise the dark square fills the canvas, as Windows and
    Linux expect.
    """
    scale = 4  # draw large and reduce, for clean edges
    s = px * scale
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if rounded_body:
        inset = s * 100 / 1024
        radius = s * 185 / 1024
        body = [inset, inset, s - inset, s - inset]
    else:
        radius = s * 0.18
        body = [0, 0, s, s]
    d.rounded_rectangle(body, radius=radius, fill=BG, outline=PANEL_EDGE, width=max(1, s // 256))
    bw = body[2] - body[0]
    strip_w = bw * 0.72
    strip_h = strip_w * 96 / 448  # the mark's own aspect
    cx = (body[0] + body[2]) / 2
    cy = (body[1] + body[3]) / 2
    draw_strip(d, (cx - strip_w / 2, cy - strip_h / 2, cx + strip_w / 2, cy + strip_h / 2), px)
    return im.resize((px, px), Image.LANCZOS)


def menubar_template(px):
    """A macOS menu bar template image: the strip in black on transparent,
    which the system tints for light and dark menu bars."""
    scale = 4
    w = px * scale
    im = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    strip_h = w * 0.42
    draw_strip(d, (0, (w - strip_h) / 2, w, (w + strip_h) / 2), px, mono=(0, 0, 0, 255))
    return im.resize((px, px), Image.LANCZOS)


def dmg_background(w, h):
    """The DMG window at 2x: dark, with an arrow from the app to Applications.
    The icons sit at (200, 190) and (600, 190) in an 800x400 window."""
    im = Image.new("RGBA", (w, h), BG)
    d = ImageDraw.Draw(im)
    y = 190 * 2
    x0, x1 = 290 * 2, 510 * 2
    d.line([(x0, y), (x1, y)], fill=SAND, width=6)
    d.polygon([(x1 + 24, y), (x1 - 8, y - 18), (x1 - 8, y + 18)], fill=SAND)
    strip_w = 120
    draw_strip(d, ((w - strip_w) / 2, 64, (w + strip_w) / 2, 64 + strip_w * 96 / 448), 64)
    return im


def installer_image(w, h):
    """The Windows installer's small wizard image."""
    im = Image.new("RGB", (w, h), BG[:3])
    d = ImageDraw.Draw(im)
    strip_w = w * 0.7
    strip_h = strip_w * 96 / 448
    draw_strip(d, ((w - strip_w) / 2, (h - strip_h) / 2, (w + strip_w) / 2, (h + strip_h) / 2), 64)
    return im


def main():
    root = os.getcwd()
    if not os.path.isdir(os.path.join(root, "app", "assets")):
        sys.exit("run from the repository root")
    resources = os.path.join(root, "app", "darwin", "Kafila.app", "Contents", "Resources")
    assets = os.path.join(root, "app", "assets")
    linux = os.path.join(root, "app", "linux", "icons")
    os.makedirs(resources, exist_ok=True)
    os.makedirs(linux, exist_ok=True)

    # macOS app icon
    iconset = tempfile.mkdtemp(suffix=".iconset")
    for base in (16, 32, 128, 256, 512):
        app_icon(base, True).save(os.path.join(iconset, f"icon_{base}x{base}.png"))
        app_icon(base * 2, True).save(os.path.join(iconset, f"icon_{base}x{base}@2x.png"))
    subprocess.run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(resources, "icon.icns")], check=True)
    shutil.rmtree(iconset)

    # macOS menu bar
    menubar_template(18).save(os.path.join(resources, "kafila.png"))
    menubar_template(36).save(os.path.join(resources, "kafila@2x.png"))

    # Windows app and tray icons
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    base = app_icon(256, False)
    base.save(os.path.join(assets, "app.ico"), sizes=[(s, s) for s in sizes],
              append_images=[app_icon(s, False) for s in sizes[:-1]])
    tray_sizes = [16, 20, 24, 32, 40, 48, 64]
    app_icon(64, False).save(os.path.join(assets, "tray.ico"), sizes=[(s, s) for s in tray_sizes],
                             append_images=[app_icon(s, False) for s in tray_sizes[:-1]])
    installer_image(138, 140).save(os.path.join(assets, "setup.bmp"))

    # DMG window background (800x400 at 2x)
    dmg_background(1600, 800).save(os.path.join(assets, "background.png"))

    # Linux hicolor icons
    for s in (16, 32, 48, 64, 128, 256, 512):
        app_icon(s, False).save(os.path.join(linux, f"kafila-{s}.png"))


if __name__ == "__main__":
    main()

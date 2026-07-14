#!/usr/bin/env python3
"""Assemble selected panels from the two final-quality source figures."""

from pathlib import Path
from PIL import Image


ROOT = Path(
    "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/"
    "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
)
FIG4 = ROOT / "tmp/Fig4_VOE_VON_mechanism.png"
FIG3 = ROOT / "tmp/Fig3_VOE_VON_HFD.png"
OUT = ROOT / "Fig3_EAJI_VOE_VON.png"

TARGET_W = 3200
COL_GAP = 90
ROW_GAP = 80
MARGIN = 45


def rgb_crop(im, box):
    return im.crop(box).convert("RGB")


def fit_width(im, width=TARGET_W):
    height = round(im.height * width / im.width)
    return im.resize((width, height), Image.Resampling.LANCZOS)


def make_d_panel(fig4):
    # Panel (d) map and its shared horizontal colorbar are separated in the
    # source figure. Rejoin them into one self-contained panel.
    map_panel = rgb_crop(fig4, (3500, 2670, 6816, 4455))
    colorbar = rgb_crop(fig4, (1300, 4660, 5540, 5085))

    # Retain the complete scale while giving it a panel-local width.
    cb_w = round(map_panel.width * 0.78)
    cb_h = round(colorbar.height * cb_w / colorbar.width)
    colorbar = colorbar.resize((cb_w, cb_h), Image.Resampling.LANCZOS)

    panel = Image.new("RGB", (map_panel.width, map_panel.height + 30 + cb_h), "white")
    panel.paste(map_panel, (0, 0))
    panel.paste(colorbar, ((panel.width - cb_w) // 2, map_panel.height + 30))
    return panel


def main():
    with Image.open(FIG4) as fig4, Image.open(FIG3) as fig3:
        panels = [
            fit_width(rgb_crop(fig4, (0, 0, 3450, 2220))),         # (a)
            fit_width(make_d_panel(fig4)),                          # (d)
            fit_width(rgb_crop(fig3, (0, 5100, 3450, 7135))),      # (e)
            fit_width(rgb_crop(fig3, (3450, 5100, 6983, 7135))),   # (f)
        ]

    row1_h = max(panels[0].height, panels[1].height)
    row2_h = max(panels[2].height, panels[3].height)
    width = MARGIN * 2 + TARGET_W * 2 + COL_GAP
    height = MARGIN * 2 + row1_h + ROW_GAP + row2_h
    canvas = Image.new("RGB", (width, height), "white")

    positions = [
        (MARGIN, MARGIN),
        (MARGIN + TARGET_W + COL_GAP, MARGIN),
        (MARGIN, MARGIN + row1_h + ROW_GAP),
        (MARGIN + TARGET_W + COL_GAP, MARGIN + row1_h + ROW_GAP),
    ]
    for panel, pos in zip(panels, positions):
        canvas.paste(panel, pos)

    canvas.save(OUT, dpi=(450, 450), optimize=True)
    print(f"Saved: {OUT}")
    print(f"Size: {canvas.width} x {canvas.height}")


if __name__ == "__main__":
    main()

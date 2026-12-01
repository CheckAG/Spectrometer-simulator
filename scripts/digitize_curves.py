"""
Digitise vendor efficiency plots (e.g. Thorlabs grating curves, published only as images).

  python scripts/digitize_curves.py <spec.json> <out.json> <overlay_dir>

spec.json: [{"id", "image", "x": [min, max], "y": [min, max], "x_unit_nm": 1 or 1000,
             "curves": {"name": "green" | "blue" | "red" | "magenta"}}]
The axis ranges are read off the plot by eye and must equal the values at the
plot frame's edges. The frame is found as the longest dark lines; each curve is
followed column by column by its colour, staying with the pixel cluster nearest
the previous column (so the legend's sample lines are skipped), and the legend
box is masked. Every result is drawn back on its image (overlay_dir) to check.
"""

import json
import sys

import numpy as np
from PIL import Image, ImageDraw

COLOURS = {
    "green": lambda r, g, b: (g > 90) & (g > r + 40) & (g > b + 40),
    "blue": lambda r, g, b: (b > 140) & (r < 110) & (g < 110),
    "red": lambda r, g, b: (r > 150) & (g < 100) & (b < 100),
    "magenta": lambda r, g, b: (r > 150) & (b > 150) & (g < 110),
    "black": lambda r, g, b: (r < 110) & (g < 110) & (b < 110),   # gridlines removed in digitize()
}


def longest_run(mask_1d):
    best = run = 0
    for v in mask_1d:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def frame(dark):
    """(left, right, top, bottom) pixel indices of the plot frame."""
    H, W = dark.shape
    cols = [c for c in range(W) if longest_run(dark[:, c]) > 0.45 * H]
    rows = [r for r in range(H) if longest_run(dark[r, :]) > 0.45 * W]
    return min(cols), max(cols), min(rows), max(rows)


def legend_box(dark, box):
    """Bounding box of the legend: long dark horizontal runs strictly inside the frame."""
    left, right, top, bottom = box
    inner = dark[top + 4:bottom - 4, left + 4:right - 4]
    hits = []
    for r in range(inner.shape[0]):
        row = inner[r]
        run, start = 0, 0
        for c, v in enumerate(row):
            if v:
                if run == 0:
                    start = c
                run += 1
            else:
                if 60 < run < inner.shape[1] - 10:
                    hits.append((r, start, start + run))
                run = 0
    if len(hits) < 2:
        return None
    r0, r1 = min(h[0] for h in hits), max(h[0] for h in hits)
    c0, c1 = min(h[1] for h in hits), max(h[2] for h in hits)
    return left + 4 + c0 - 2, left + 4 + c1 + 2, top + 4 + r0 - 2, top + 4 + r1 + 2


def trace(mask, box, legend, seed=None):
    """Curve row (float) per column inside the frame, NaN where not found; `seed` = start row."""
    left, right, top, bottom = box
    ys = np.full(mask.shape[1], np.nan)
    prev = seed
    for c in range(left + 2, right - 1):
        rows = np.nonzero(mask[top + 2:bottom - 1, c])[0] + top + 2
        if legend:
            l0, l1, t0, t1 = legend
            if l0 <= c <= l1:
                rows = rows[(rows < t0) | (rows > t1)]
        if not len(rows):
            continue
        clusters = np.split(rows, np.nonzero(np.diff(rows) > 2)[0] + 1)
        centres = np.array([cl.mean() for cl in clusters])
        pick = int(np.argmin(np.abs(centres - prev))) if prev is not None else int(np.argmax([len(cl) for cl in clusters]))
        if prev is not None and abs(centres[pick] - prev) > 40:      # a jump: legend or noise
            continue
        ys[c] = prev = centres[pick]
    return ys


def digitize(item):
    im = Image.open(item["image"]).convert("RGB")
    a = np.asarray(im).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    dark = (r < 90) & (g < 90) & (b < 90)
    box = frame(dark)
    legend = legend_box(dark, box)
    left, right, top, bottom = box
    (x0, x1), (y0, y1) = item["x"], item["y"]
    out = {}
    draw = ImageDraw.Draw(im)
    for name, colour in item["curves"].items():
        mask = COLOURS[colour](r, g, b)
        if colour == "black":
            # Black curve on black gridlines: drop rows and columns that are mostly dark
            # inside the frame (gridlines, frame), then follow what is left.
            inner = mask[top:bottom + 1, left:right + 1]
            cut = item.get("grid_fraction", 0.5)
            grid_rows = np.nonzero(inner.mean(axis=1) > cut)[0] + top
            grid_cols = np.nonzero(inner.mean(axis=0) > cut)[0] + left
            # Thicken: scanned gridlines bleed into the neighbouring pixel rows/columns.
            grid_rows = np.unique(np.r_[grid_rows - 1, grid_rows, grid_rows + 1])
            grid_cols = np.unique(np.r_[grid_cols - 1, grid_cols, grid_cols + 1])
            mask = mask.copy()
            mask[grid_rows, :] = False
            mask[:, grid_cols] = False
            legend = None
        seed = None
        if "seed_y" in item:                                  # start value at the left edge
            seed = bottom - (item["seed_y"] - y0) / (y1 - y0) * (bottom - top)
        ys = trace(mask, box, legend, seed)
        cols = np.nonzero(np.isfinite(ys))[0]
        wl = (x0 + (cols - left) / (right - left) * (x1 - x0)) * item.get("x_unit_nm", 1)
        eff = y0 + (bottom - ys[cols]) / (bottom - top) * (y1 - y0)
        grid = np.arange(np.ceil(wl.min() / 5) * 5, np.floor(wl.max() / 5) * 5 + 1, 5.0)
        vals = np.interp(grid, wl, eff)
        # Drop grid points that fall in gaps wider than 30 nm in the traced columns.
        gap = np.diff(wl)
        far = np.zeros_like(grid, dtype=bool)
        for k in np.nonzero(gap > 30)[0]:
            far |= (grid > wl[k]) & (grid < wl[k + 1])
        out[name] = {"wl_nm": grid[~far].round(1).tolist(), "efficiency": (vals[~far] / 100).round(4).tolist()}
        for w, e in zip(grid[~far][::4], vals[~far][::4]):
            px = left + (w / item.get("x_unit_nm", 1) - x0) / (x1 - x0) * (right - left)
            py = bottom - (e - y0) / (y1 - y0) * (bottom - top)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], outline=(255, 0, 200), width=2)
    draw.rectangle([left, top, right, bottom], outline=(255, 140, 0))
    if legend:
        draw.rectangle([legend[0], legend[2], legend[1], legend[3]], outline=(255, 140, 0))
    return out, im


if __name__ == "__main__":
    spec, out_path, overlay_dir = sys.argv[1:4]
    results = {}
    for item in json.load(open(spec)):
        curves, im = digitize(item)
        results[item["id"]] = curves
        im.save(f"{overlay_dir}/{item['id']}_check.png")
        print(item["id"], {k: (len(v["wl_nm"]), v["wl_nm"][0], v["wl_nm"][-1]) for k, v in curves.items()})
    json.dump(results, open(out_path, "w"))

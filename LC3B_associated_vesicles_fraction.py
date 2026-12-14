# Copyright (c) 2026 Francesco G. Barone, PhD
# MIT License

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import roifile
from pylibCZIrw import czi as pyczi
from scipy import ndimage as ndi
from skimage import filters

LC3B_THRESHOLD = 1297
NUCLEUS_K = 3.0
MIN_OBJECT_UM2 = 0.015
VESICLE_UM2 = (0.05, 2.0)
MIN_VESICLES = 3
LRRK2_POSITIVE_K = 0.5
SIGMA_GLASS_UM = 0.1
EXCITATION = {"561": 561, "marker": 633, "lc3b": 488, "dapi": 405}
EMPTY_GLASS_DIST_UM, MIN_EMPTY_UM2, NUCLEUS_MIN_UM2 = 2.0, 36.0, 5.0
EIGHT = np.ones((3, 3), bool)


def read_image(path):
    with pyczi.open_czi(path) as doc:
        ch = doc.metadata["ImageDocument"]["Metadata"]["Information"]["Image"]["Dimensions"]["Channels"]["Channel"]
        ch = ch if isinstance(ch, list) else [ch]
        box = doc.total_bounding_box_no_pyramid
        ex = [int(round(float(c["ExcitationWavelength"]))) for c in ch]
        planes = {k: doc.read(plane={"C": box["C"][0] + ex.index(w), "Z": box.get("Z", (0, 1))[0],
                                     "T": box.get("T", (0, 1))[0]})[..., 0] for k, w in EXCITATION.items()}
        items = doc.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
        px = next(float(i["Value"]) * 1e6 for i in (items if isinstance(items, list) else [items]) if i["@Id"] == "X")
        c561 = ch[ex.index(561)]
        setting = f'{c561.get("DetectorSettings", {}).get("Gain", "")}/' \
                  f'{c561.get("LightSourcesSettings", {}).get("LightSourceSettings", {}).get("Attenuation", "")}'
    return planes, px, setting


def triangle(values):
    hist = np.bincount(values, minlength=65536).astype(float)
    n = len(hist)
    nz = np.flatnonzero(hist)
    lo, hi, peak = nz[0], nz[-1], int(np.argmax(hist))
    flip = peak - lo < hi - peak
    if flip:
        hist, lo, peak = hist[::-1], n - hi - 1, n - peak - 1
    width = peak - lo
    x = np.arange(width)
    norm = np.hypot(hist[peak], width)
    level = int(np.argmax((hist[peak] / norm) * x - (width / norm) * hist[x + lo])) + lo
    return float(n - level - 1 if flip else level)


def marker_objects(binary, px):
    lab, n = ndi.label(binary, structure=EIGHT)
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= MIN_OBJECT_UM2 / (px * px)
    keep[0] = False
    lab, n = ndi.label(keep[lab], structure=EIGHT)
    if n == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    cent = np.rint(np.array(ndi.center_of_mass(np.ones_like(lab), lab, np.arange(1, n + 1)))).astype(int)
    return cent, np.bincount(lab.ravel())[1:] * px * px


def polygon_mask(xs, ys, h, w):
    x1, y1 = np.asarray(xs, float), np.asarray(ys, float)
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    ry1, ry2 = np.floor(y1 + 0.5).astype(int), np.floor(y2 + 0.5).astype(int)
    k = ry1 != ry2
    x1, y1, x2, y2, ry1, ry2 = x1[k], y1[k], x2[k], y2[k], ry1[k], ry2[k]
    s = ry1 > ry2
    x1, x2 = np.where(s, x2, x1), np.where(s, x1, x2)
    y1, y2 = np.where(s, y2, y1), np.where(s, y1, y2)
    ry1, ry2 = np.where(s, ry2, ry1), np.where(s, ry1, ry2)
    slope = (x2 - x1) / (y2 - y1)
    mask = np.zeros((h, w), bool)
    if len(ry1) == 0:
        return mask
    for y in range(max(ry1.min(), 0), min(ry2.max(), h)):
        a = (ry1 <= y) & (ry2 > y)
        if a.any():
            xc = np.sort(x1[a] + (y - y1[a] + 0.5) * slope[a] + 1e-8)
            for i in range(0, len(xc) - 1, 2):
                mask[y, int(np.clip(np.floor(xc[i] + 0.5), 0, w)):int(np.clip(np.floor(xc[i + 1] + 0.5), 0, w))] = True
    return mask


def read_cells(zip_path, h, w):
    rois = roifile.roiread(zip_path)
    out = []
    for r in (rois if isinstance(rois, list) else [rois]):
        c = r.coordinates()
        m = polygon_mask(c[:, 0], c[:, 1], h, w)
        if m.any():
            out.append((r.name, m))
    return out


def otsu(values):
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    return centers[np.argmax(w0 * w1 * (m0 / np.maximum(w0, 1) - (m0[-1] - m0) / np.maximum(w1, 1)) ** 2)]


def bg_subtract(img, fraction):
    v = np.sort(img.ravel())
    low = v[: max(1, int(v.size * fraction))].astype(np.int64)
    back = np.bincount(low - low.min()).argmax() + low.min()
    return np.clip(img.astype(np.float32) - back, 0, None)


def nuclei_mask(dapi, px, s):
    d = bg_subtract(dapi, s["background_fraction"])
    m = d > (s["nucleus_threshold"] or filters.threshold_otsu(d))
    if s["nucleus_local_ratio"]:
        m &= d > s["nucleus_local_ratio"] * ndi.gaussian_filter(d, s["nucleus_local_sigma_um"] / px)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, structure=np.ones((3, 3)), iterations=1))
    lab, n = ndi.label(m)
    if n:
        ok = np.bincount(lab.ravel()) >= s["min_nucleus_area_um2"] / (px * px)
        ok[0] = False
        m = ok[lab]
    return m


def empty_glass(img, cells, px, s):
    allc = np.zeros(img["lc3b"].shape, bool)
    for _, m in cells:
        allc |= m
    far = ~ndi.binary_dilation(allc, iterations=int(round(EMPTY_GLASS_DIST_UM / px)))
    gfp = ndi.gaussian_filter(bg_subtract(img["lc3b"], s["background_fraction"]), s["mask_smooth_um"] / px) > s["cell_threshold"]
    gfp = ndi.binary_dilation(gfp, iterations=int(round(1.0 / px)))
    nuc = ndi.binary_dilation(nuclei_mask(img["dapi"], px, s), iterations=int(round(2.0 / px)))
    return far & ~gfp & ~nuc


def nucleus(dapi, cell, px):
    lab, _ = ndi.label(ndi.binary_fill_holes((dapi > otsu(dapi[cell])) & cell), structure=EIGHT)
    keep = np.bincount(lab.ravel()) >= NUCLEUS_MIN_UM2 / (px * px)
    keep[0] = False
    return keep[lab]


def lc3b_mask(lc3b, nuc, cell, px):
    lc = (lc3b > LC3B_THRESHOLD) & cell
    if nuc.any():
        lc &= ~(nuc & ~(lc3b > NUCLEUS_K * np.median(lc3b[nuc])))
    lab, n = ndi.label(lc, structure=EIGHT)
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= MIN_OBJECT_UM2 / (px * px)
    keep[0] = False
    return keep[lab]


def glass_table(images, zips, settings):
    rows = []
    for path in images:
        img, px, setting = read_image(path)
        cells = read_cells(zips[path], *img["lc3b"].shape)
        e = empty_glass(img, cells, px, settings) if cells else np.zeros(img["lc3b"].shape, bool)
        r = dict(path=path, setting=setting, glass_um2=float(e.sum() * px * px), n_px=int(e.sum()))
        for k in ("561", "marker"):
            sm = ndi.gaussian_filter(img[k].astype(np.float64), SIGMA_GLASS_UM / px)
            r[f"glass_{k}"] = float(sm[e].mean()) if e.any() else np.nan
        r["glass_561_raw"] = float(img["561"][e].mean()) if e.any() else np.nan
        r["glass_sd_561"] = float(ndi.gaussian_filter(img["561"].astype(np.float64), SIGMA_GLASS_UM / px)[e].std()) if e.any() else np.nan
        rows.append(r)
        print("glass", os.path.basename(path), flush=True)
    g = pd.DataFrame(rows)
    g["File"] = [os.path.splitext(os.path.basename(p))[0] for p in g.path]
    g["Experiment"] = g.File.str.split("_").str[0]
    g["Group"] = [os.path.basename(os.path.dirname(p)) for p in g.path]
    own = g.glass_um2 >= MIN_EMPTY_UM2
    for c in ("glass_561", "glass_marker", "glass_561_raw", "glass_sd_561"):
        sl = g[own].groupby(["Experiment", "Group", "setting"]).apply(
            lambda d: np.average(d[c], weights=d.n_px if c in ("glass_561", "glass_marker") else d.glass_um2), include_groups=False)
        key = list(zip(g.Experiment, g.Group, g.setting))
        g[c] = np.where(own, g[c], [sl.get(k_, np.nan) for k_ in key])
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--outlines", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not a.folder:
        import tkinter
        from tkinter import filedialog
        tkinter.Tk().withdraw()
        a.folder = filedialog.askdirectory(title="Image folder (<group>/*.czi)")
        if not a.folder:
            sys.exit("No folder chosen.")
        a.outlines = filedialog.askdirectory(title="Cell outlines folder - Cancel = same as image folder") or ""
    root, oroot = os.path.abspath(a.folder), os.path.abspath(a.outlines or a.folder)
    out = a.out or os.path.join(root, f"RESULTS_vesicles_{datetime.now():%Y%m%d_%H%M%S}.xlsx")
    if os.path.exists(out):
        sys.exit(f"{out} exists already - not overwritten.")
    settings_file = os.path.join(oroot, "auto_cells_settings.json")
    if not os.path.exists(settings_file):
        sys.exit(f"No cell outlines in {oroot} - run compaction_index.py batch first, "
                 "or choose the folder with auto_cells_settings.json.")
    settings = json.load(open(settings_file, encoding="utf-8"))
    images = []
    for d, sub, files in os.walk(root):
        sub[:] = sorted(s for s in sub if not s.startswith(("_EXCLUDED", "RESULTS_")))
        images += [os.path.join(d, f) for f in sorted(files) if f.lower().endswith(".czi")]
    zips = {p: os.path.join(oroot, os.path.splitext(os.path.relpath(p, root))[0] + ".zip") for p in images}
    G = glass_table(images, zips, settings).set_index("path")
    rows = []
    for path in images:
        g = G.loc[path]
        img, px, _ = read_image(path)
        cells = read_cells(zips[path], *img["lc3b"].shape)
        if not cells:
            continue
        union = np.zeros(img["marker"].shape, bool)
        for _, m in cells:
            union |= m
        thr = triangle(img["marker"][union])
        for name, cell2d in cells:
            if not np.median(img["561"][cell2d].astype(np.float64)) - g.glass_561_raw > LRRK2_POSITIVE_K * g.glass_sd_561:
                continue
            ys, xs = np.nonzero(cell2d)
            y0, y1, x0, x1 = max(ys.min() - 3, 0), ys.max() + 4, max(xs.min() - 3, 0), xs.max() + 4
            cell = cell2d[y0:y1, x0:x1]
            nuc = nucleus(img["dapi"][y0:y1, x0:x1], cell, px)
            lc = lc3b_mask(img["lc3b"][y0:y1, x0:x1], nuc, cell, px)
            cent, area = marker_objects((img["marker"][y0:y1, x0:x1] > thr) & cell, px)
            band = (area >= VESICLE_UM2[0]) & (area <= VESICLE_UM2[1])
            on = lc[cent[:, 0], cent[:, 1]] if len(cent) else np.zeros(0, bool)
            rows.append(dict(Group=g.Group, Experiment=g.Experiment, File=g.File, Cell=name, marker_threshold=thr,
                             n_marker_objects=len(cent), n_vesicles=int(band.sum()),
                             n_vesicles_on_LC3B=int((band & on).sum())))
        print("cells", g.File, flush=True)
    C = pd.DataFrame(rows)
    per = []
    for (grp, ex), d in C.groupby(["Group", "Experiment"]):
        v = d[d.n_vesicles >= MIN_VESICLES]
        per.append(dict(Group=grp, Experiment=ex, cells=len(d), cells_used=len(v), vesicles=int(v.n_vesicles.sum()),
                        vesicles_on_LC3B=int(v.n_vesicles_on_LC3B.sum()),
                        pct_vesicles_on_LC3B=100 * v.n_vesicles_on_LC3B.sum() / v.n_vesicles.sum()))
    S = pd.DataFrame({"setting": ["LC3B threshold", "marker threshold", "nucleus k", "min object (um2)", "vesicle size (um2)",
                                  "min vesicles per cell", "LRRK2-positive rule", "run"],
                      "value": [LC3B_THRESHOLD, "Triangle per image (all outlined cells)", NUCLEUS_K, MIN_OBJECT_UM2,
                                f"{VESICLE_UM2[0]}-{VESICLE_UM2[1]}", MIN_VESICLES, f"cell median 561 > glass + {LRRK2_POSITIVE_K} SD",
                                f"{datetime.now():%Y-%m-%d %H:%M}, {len(images)} images"]})
    with pd.ExcelWriter(out) as w:
        C.to_excel(w, sheet_name="per cell", index=False)
        pd.DataFrame(per).to_excel(w, sheet_name="per group x experiment", index=False)
        S.to_excel(w, sheet_name="settings", index=False)
    print("saved", out)


if __name__ == "__main__":
    main()

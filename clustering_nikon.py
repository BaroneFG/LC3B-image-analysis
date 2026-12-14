# Copyright (c) 2026 Francesco G. Barone, PhD
# MIT License

import argparse
import os
import re
import sys
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd
from nd2reader import ND2Reader
from scipy import ndimage as ndi
from skimage import morphology, segmentation

warnings.filterwarnings("ignore")
R_DISK = 50
SIGMA = 20
MIN_PX = 5000
MAX_RATIO = 20


def bg_uint16(img):
    v = np.sort(img.ravel())[: img.size // 2].astype(np.int64)
    back = np.bincount(v - v.min()).argmax() + v.min()
    return np.clip(img.astype(np.int64) - back, 0, 65535).astype(np.uint16)


def imgaussfilt_uint16(img, sigma):
    out = ndi.gaussian_filter(img.astype(np.float64), sigma, mode="nearest", truncate=2.0)
    return np.clip(np.round(out), 0, 65535).astype(np.uint16)


def dilate_disk(bw, r=R_DISK):
    return ndi.distance_transform_edt(~bw) <= r if bw.any() else bw.copy()


def erode_disk(bw, r=R_DISK):
    p = np.pad(bw, 1, constant_values=False)
    return (ndi.distance_transform_edt(p) > r)[1:-1, 1:-1]


def lrrk2_region(g):
    bwg = morphology.remove_small_objects(g > 50, min_size=5, connectivity=2)
    bwg = ndi.binary_fill_holes(erode_disk(dilate_disk(bwg)))
    bwg = morphology.remove_small_objects(bwg, min_size=100, connectivity=2)
    return dilate_disk(bwg)


def objects_and_ratios(lc3, g, use_mask, sigma=20, min_px=5000, gate=None):
    bwr = morphology.remove_small_objects(lc3 > 200, min_size=5000, connectivity=2)
    bwcells = morphology.remove_small_objects(bwr & lrrk2_region(g), min_size=5000, connectivity=2) if use_mask else bwr
    if bwcells.sum() < 1000:
        return [], "mask < 1000 px"
    ws = segmentation.watershed(-imgaussfilt_uint16(lc3, sigma).astype(np.float64), connectivity=2)
    line = ndi.maximum_filter(ws, size=3, mode="nearest") != ws
    bwcells3 = morphology.remove_small_objects(bwcells & ~line, min_size=min_px, connectivity=2)
    if bwcells3.sum() < 1000:
        return [], "objects < 1000 px"
    lab, n = ndi.label(bwcells3, structure=np.ones((3, 3)))
    rd = lc3.astype(np.float64)
    H, W = lc3.shape
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        y0, x0 = max(sl[0].start - 1, 0), max(sl[1].start - 1, 0)
        y1, x1 = min(sl[0].stop + 1, H), min(sl[1].stop + 1, W)
        obj = lab[y0:y1, x0:x1] == k
        r_ = rd[y0:y1, x0:x1]
        filled = ndi.binary_fill_holes(obj)
        if gate is not None and g[y0:y1, x0:x1][filled].mean() < gate:
            continue
        med = np.median(r_[filled])
        wgt = np.clip(r_ * filled - med, 0, None) * filled
        if wgt.sum() <= 0:
            continue
        yy, xx = np.nonzero(filled)
        cy = (wgt[yy, xx] * (yy + y0 + 1)).sum() / wgt[yy, xx].sum()
        cx = (wgt[yy, xx] * (xx + x0 + 1)).sum() / wgt[yy, xx].sum()
        oy, ox = np.nonzero(obj)
        idx = (ox + x0) * H + (oy + y0) + 1
        ypx = idx - np.floor(idx / H) * H
        xpx = np.floor(idx / H)
        ring = np.ceil(np.sqrt((xpx - cx) ** 2 + (ypx - cy) ** 2)).astype(int)
        vals = r_[oy, ox]
        inner = [vals[ring == i].mean() for i in range(1, 8) if (ring == i).any()]
        outer = [vals[ring == i].mean() for i in range(26, 33) if (ring == i).any()]
        ratio = np.nanmean(inner) / np.nanmean(outer) if inner and outer and np.nanmean(outer) > 0 else np.nan
        out.append(dict(area_px=int(obj.sum()), ratio=ratio))
    return out, ""


def task(job):
    well, path, v = job
    objs, frames = [], []
    with ND2Reader(path) as r:
        ch = r.metadata["channels"]
        for t in range(1, r.sizes["t"] + 1):
            lc3 = bg_uint16(np.asarray(r.get_frame_2D(c=ch.index("CSU 488"), t=t - 1, v=v)).astype(np.uint16))
            g = bg_uint16(np.asarray(r.get_frame_2D(c=ch.index("CSU 561"), t=t - 1, v=v)).astype(np.uint16))
            o, _ = objects_and_ratios(lc3, g, True, SIGMA, MIN_PX)
            objs += [dict(well=well, position=v + 1, t_index=t, object=i + 1, **x) for i, x in enumerate(o)]
            frames.append(dict(well=well, position=v + 1, t_index=t))
    return objs, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("nd2_folder", nargs="?")
    ap.add_argument("plate_map", nargs="?")
    ap.add_argument("--first-image-h", type=float, default=0.0)
    ap.add_argument("--interval-h", type=float, default=0.5)
    ap.add_argument("--out")
    a = ap.parse_args()
    if not a.nd2_folder:
        import tkinter
        from tkinter import filedialog
        tkinter.Tk().withdraw()
        a.nd2_folder = filedialog.askdirectory(title="Folder with the .nd2 files (one per well)")
        if not a.nd2_folder:
            sys.exit("No folder chosen.")
        a.plate_map = filedialog.askopenfilename(title="Plate map csv (well, condition) - Cancel = all wells",
                                                 filetypes=[("csv", "*.csv")]) or None
    files = {re.match(r"Well([A-H]\d{2})", f).group(1): os.path.join(a.nd2_folder, f)
             for f in sorted(os.listdir(a.nd2_folder)) if re.match(r"Well([A-H]\d{2})_Channel.+_Seq\d{4}\.nd2$", f)}
    pm = None
    if a.plate_map:
        pm = pd.read_csv(a.plate_map, dtype=str).fillna("")
        pm.columns = [c.strip().lower() for c in pm.columns]
        pm = pm.apply(lambda s: s.str.strip())
        pm = pm[(pm.condition != "") & (pm.condition.str.lower() != "ignore")]
    wells = list(pm.well) if pm is not None else sorted(files)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.nd2_folder)),
                                "RESULTS_clustering_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(out):
        sys.exit(f"{out} exists already - not overwritten.")
    jobs = []
    for w in wells:
        with ND2Reader(files[w]) as r:
            jobs += [(w, files[w], v) for v in range(r.sizes["v"])]
    objs, frames = [], []
    with Pool(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
        for i, (o, f) in enumerate(pool.imap_unordered(task, jobs), 1):
            objs += o
            frames += f
            print(f"{i}/{len(jobs)} fields", flush=True)
    objs, frames = pd.DataFrame(objs), pd.DataFrame(frames)
    for d in (objs, frames):
        d.insert(3, "time_h", a.first_image_h + (d.t_index - 1) * a.interval_h)
    objs = objs.sort_values(["well", "position", "t_index", "object"])
    ok = objs.dropna(subset=["ratio"])
    ok = ok[ok.ratio <= MAX_RATIO]
    w = ok.groupby(["well", "t_index", "time_h"]).ratio.agg(clustering_ratio="mean", objects="size").reset_index()
    grid = frames[["well", "t_index", "time_h"]].drop_duplicates()
    w = grid.merge(w, on=["well", "t_index", "time_h"], how="left").fillna({"objects": 0})
    if pm is not None:
        w = w.merge(pm[["well", "condition"]], on="well")
        w = w[["condition", "well", "t_index", "time_h", "clustering_ratio", "objects"]]
    w = w.sort_values(["well", "t_index"])
    os.makedirs(out)
    objs.to_csv(os.path.join(out, "objects.csv"), index=False)
    w.to_csv(os.path.join(out, "per_well.csv"), index=False)
    print(f"{len(frames)} images, {len(objs)} objects -> saved {out}")

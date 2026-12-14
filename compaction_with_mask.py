# Copyright (c) 2026 Francesco G. Barone, PhD
# MIT License

import glob
import os
import re
import sys
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd
import roifile
import tifffile
from scipy import ndimage as ndi
from skimage import morphology
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.measure import regionprops

SIGMAS_PX = (1.5, 2.5, 4.0)
K = 5
RIM_UM = 1.0
MIN_OBJ_UM2 = 0.015
NUCLEUS_K = 3.0
TOPHAT_UM = 2.0
MIN_PUNCTA = 3
MIN_CELL_UM2 = 500
PAD = 20
EIGHT = np.ones((3, 3), bool)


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


def dispersion(w, pix, L):
    rr, cc = np.nonzero(pix)
    wv = w[pix]
    if wv.sum() <= 0:
        return np.nan
    r0, c0 = (rr * wv).sum() / wv.sum(), (cc * wv).sum() / wv.sum()
    return float((wv * np.hypot(rr - r0, cc - c0)).sum() / wv.sum() / L)


def blob_strength(img):
    out = np.full(img.shape, -np.inf)
    for s in SIGMAS_PX:
        H = hessian_matrix(img, sigma=s, order="rc", use_gaussian_derivatives=True)
        out = np.maximum(out, -hessian_matrix_eigvals(H)[0] * s ** 2)
    return out


def background(img, fraction=0.10):
    v = np.sort(img.ravel())
    low = v[: max(1, int(v.size * fraction))].astype(np.int64)
    return float(np.bincount(low - low.min()).argmax() + low.min())


def read_rois(path, h, w):
    if not os.path.exists(path):
        return []
    return [(r.name, polygon_mask(r.coordinates()[:, 0], r.coordinates()[:, 1], h, w)) for r in roifile.roiread(path)]


def analyse_cell(I, th, cell, nuc, px, bg):
    inner = ndi.binary_erosion(cell, iterations=int(round(RIM_UM / px)))
    sig = np.clip(ndi.gaussian_filter(I, 1.0) - bg, 0, None)
    bright_nuc = nuc & (sig > NUCLEUS_K * np.median(sig[nuc])) if nuc.any() else nuc
    area = inner & ~(nuc & ~bright_nuc)
    B = blob_strength(I)
    ref = B[inner & ~nuc]
    med = np.median(ref)
    thr = med + K * 1.4826 * np.median(np.abs(ref - med))
    lab, _ = ndi.label((B > thr) & area, structure=EIGHT)
    size = np.bincount(lab.ravel())
    keep = size >= MIN_OBJ_UM2 / px ** 2
    keep[0] = False
    m = keep[lab]
    n = int(keep.sum())
    L = regionprops(cell.astype(np.uint8))[0].axis_major_length
    w = np.where(m, th, 0.0)
    D_u = dispersion(np.ones_like(I), area, L)
    ci = D_u / dispersion(w, area, L) - 1.0 if n >= MIN_PUNCTA and w[area].sum() > 0 else np.nan
    return dict(puncta_number=n, puncta_area_um2=m.sum() * px ** 2, analysed_area_um2=area.sum() * px ** 2,
                pct_signal_in_puncta=w[area].sum() / max(th[area].sum(), 1e-9) * 100,
                compaction_index=ci), m


def analyse_image(job):
    condition, replicate, mip_path, mask_dir = job
    roi_dir = os.path.dirname(mip_path)
    base = os.path.basename(mip_path)[:-len(".ome.tif")]
    with tifffile.TiffFile(mip_path) as tf:
        img = tf.asarray().astype(np.float64)
        px = float(re.search(r'PhysicalSizeX="([^"]+)"', tf.ome_metadata).group(1))
    h, w = img.shape
    th = morphology.white_tophat(ndi.gaussian_filter(img, 1.0),
                                 morphology.disk(int(round(TOPHAT_UM / px)), decomposition="sequence"))
    nuc2d = np.zeros((h, w), bool)
    for _, m in read_rois(os.path.join(roi_dir, base + "_nucleus.zip"), h, w):
        nuc2d |= m
    bg = background(img)
    labels = np.zeros((h, w), np.uint16)
    rows = []
    for i, (name, cell2d) in enumerate(read_rois(os.path.join(roi_dir, base + "_cells.zip"), h, w), 1):
        area = cell2d.sum() * px ** 2
        if area < MIN_CELL_UM2:
            continue
        ys, xs = np.nonzero(cell2d)
        sl = np.s_[max(ys.min() - PAD, 0):min(ys.max() + PAD + 1, h), max(xs.min() - PAD, 0):min(xs.max() + PAD + 1, w)]
        res, m = analyse_cell(img[sl], th[sl], cell2d[sl], nuc2d[sl] & cell2d[sl], px, bg)
        labels[sl][m] = i
        rows.append(dict(condition=condition, replicate=replicate, image=base[:-len("_MIP")], cell=name,
                         cell_area_um2=area, **res))
    tifffile.imwrite(os.path.join(mask_dir, base + "_puncta.tif"), labels, compression="zlib")
    return rows



if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = os.path.abspath(sys.argv[1])
    else:
        import tkinter
        from tkinter import filedialog
        tkinter.Tk().withdraw()
        data = filedialog.askdirectory(title="DATA folder (<condition>/<replicate>/ with MIPs and outlines)")
        if not data:
            sys.exit("No folder chosen.")
    out = os.path.join(os.path.dirname(os.path.abspath(data)),
                       "RESULTS_compaction_with_mask_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    mask_dir = os.path.join(out, "puncta_masks")
    os.makedirs(mask_dir)
    jobs = [(os.path.basename(os.path.dirname(os.path.dirname(p))), os.path.basename(os.path.dirname(p)), p, mask_dir)
            for p in sorted(glob.glob(os.path.join(data, "*", "*", "*_MIP.ome.tif")))]
    with Pool(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
        cells = pd.DataFrame([row for rows in pool.map(analyse_image, jobs) for row in rows])

    g = cells.groupby(["condition", "replicate", "image"])
    images = pd.DataFrame({"cells": g.size(), "compaction_index": g.compaction_index.mean(),
                           "puncta_number": g.puncta_number.sum(), "analysed_area_um2": g.analysed_area_um2.sum(),
                           "pct_signal_in_puncta": g.pct_signal_in_puncta.mean()}).reset_index()
    images["puncta_per_100um2"] = images.puncta_number / images.analysed_area_um2 * 100
    readouts = ["compaction_index", "puncta_per_100um2", "pct_signal_in_puncta"]
    replicates = images.groupby(["condition", "replicate"]).agg(
        images=("image", "size"), **{v: (v, "mean") for v in readouts}).reset_index()

    with pd.ExcelWriter(os.path.join(out, "results.xlsx")) as xw:
        images.to_excel(xw, sheet_name="per_image", index=False)
        replicates.to_excel(xw, sheet_name="per_replicate", index=False)
        cells.to_excel(xw, sheet_name="per_cell", index=False)
    print("saved", out)

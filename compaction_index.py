# Copyright (c) 2026 Francesco G. Barone, PhD
# MIT License

import json
import os
import re
import sys
import tkinter
from datetime import datetime
from tkinter import filedialog

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import roifile
from pylibCZIrw import czi as pyczi
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation
from skimage.measure import regionprops

matplotlib.use("Agg")

if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] not in ("batch", "compaction")):
    sys.exit("Usage: py compaction_index.py batch|compaction [image folder] [output folder]")
MODE = sys.argv[1] if __name__ == "__main__" else "batch"
IMAGE_FOLDER = sys.argv[2] if __name__ == "__main__" and len(sys.argv) > 2 else ""

OVERWRITE = False
PIXEL_SIZE_UM = None
CHANNEL_BY_EXCITATION = {1: 561, 2: 633, 3: 488, 4: 405}

DEFAULTS = {
    "seg_channel": 3,
    "nucleus_channel": 4,
    "use_dapi_seeds": True,
    "background_fraction": 0.10,
    "cell_threshold": 100.0,
    "mask_smooth_um": 0.2,
    "split_method": "intensity",
    "ignore_bright_um": 4.0,
    "split_smooth_um": 1.3997863247863336,
    "seed_contrast": 0.1,
    "nucleus_threshold": 0,
    "nucleus_local_ratio": 1.25,
    "nucleus_local_sigma_um": 10.0,
    "min_nucleus_area_um2": 20.0,
    "min_cell_area_um2": 220.0,
    "exclude_edge_cells": False,
}
COLOR_CHANNELS = {3: "#1baf7a", 4: "#4a6fd6", 1: "#eb6834", 2: "#a050d0"}
INCLUDE_SUBFOLDERS = True


IMAGE_EXTS = (".czi",)
SETTINGS_FILE = "auto_cells_settings.json"

CZI_CHANNEL_ORDER = {}


# Segmentation
def channels(doc):
    ch = doc.metadata["ImageDocument"]["Metadata"]["Information"]["Image"]["Dimensions"]["Channels"]["Channel"]
    return ch if isinstance(ch, list) else [ch]


def czi_excitations(doc):
    try:
        ch = channels(doc)
    except (KeyError, TypeError):
        return []
    ex = []
    for c in ch:
        try:
            ex.append(int(round(float(c["ExcitationWavelength"]))))
        except (KeyError, TypeError, ValueError):
            ex.append(None)
    return ex


def channel_permutation(path, ex, nc):
    if not CHANNEL_BY_EXCITATION:
        return list(range(nc))
    keys = sorted(CHANNEL_BY_EXCITATION)
    want = [CHANNEL_BY_EXCITATION[k] for k in keys]
    name = os.path.basename(path)
    if keys != list(range(1, len(keys) + 1)):
        sys.exit(f"CHANNEL_BY_EXCITATION keys must be 1..n, got {keys}")
    if len(ex) != nc or None in ex:
        sys.exit(f"STOP: {name}: the image has {nc} channel(s) but the metadata gives excitation "
                 f"wavelengths {ex}. Channels cannot be matched by wavelength.")
    if len(set(ex)) != len(ex):
        sys.exit(f"STOP: {name}: two channels have the same excitation wavelength {ex}; cannot tell them apart.")
    if sorted(ex) != sorted(want):
        sys.exit(f"STOP: {name}: excitation wavelengths in the file {ex} do not match "
                 f"CHANNEL_BY_EXCITATION {CHANNEL_BY_EXCITATION}.")
    return [ex.index(w) for w in want]


def read_czi(path):
    out = []
    with pyczi.open_czi(path) as doc:
        box = doc.total_bounding_box_no_pyramid
        nc = box.get("C", (0, 1))[1] - box.get("C", (0, 1))[0]
        nz = box.get("Z", (0, 1))[1] - box.get("Z", (0, 1))[0]
        c0 = box.get("C", (0, 1))[0]
        z0 = box.get("Z", (0, 1))[0]
        t0 = box.get("T", (0, 1))[0]
        ex = czi_excitations(doc)
        order = channel_permutation(path, ex, nc)
        CZI_CHANNEL_ORDER[path] = ex
        scenes = doc.scenes_bounding_rectangle_no_pyramid or {}
        scene_ids = sorted(scenes.keys()) if len(scenes) > 1 else [None]
        for s in scene_ids:
            planes = []
            for c in order:
                zs = []
                for z in range(nz):
                    plane = {"C": c0 + c, "Z": z0 + z, "T": t0}
                    if s is None:
                        a = doc.read(plane=plane)
                    else:
                        a = doc.read(plane=plane, scene=s, roi=scenes[s])
                    zs.append(a[..., 0])
                planes.append(np.stack(zs))
            label = "1" if s is None else str(s + 1)
            out.append((label, np.stack(planes)))
    return out


def channel_order_note(path):
    ex = CZI_CHANNEL_ORDER.get(path)
    if not ex:
        return "channels by position"
    want = [CHANNEL_BY_EXCITATION[k] for k in sorted(CHANNEL_BY_EXCITATION)] if CHANNEL_BY_EXCITATION else ex
    return f"file order {'/'.join(map(str, ex))} nm" + (" -> REORDERED" if ex != want else "")


def pixel_size_um(path):
    try:
        with pyczi.open_czi(path) as doc:
            items = doc.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
        items = items if isinstance(items, list) else [items]
        for it in items:
            if it.get("@Id") == "X" and float(it.get("Value", 0)) > 0:
                return float(it["Value"]) * 1e6
    except Exception:
        pass
    return PIXEL_SIZE_UM


def list_images(root):
    files = []
    for d, subdirs, fs in os.walk(root):
        subdirs[:] = [s for s in sorted(subdirs) if not s.startswith(("Coloc_", "AutoCells_", "_EXCLUDED"))]
        if d != root and not INCLUDE_SUBFOLDERS:
            continue
        files += [os.path.join(d, f) for f in sorted(fs) if f.lower().endswith(IMAGE_EXTS) and not f.startswith(".")]
    return files


def load_settings(root, required=False):
    s = dict(DEFAULTS)
    p = os.path.join(root, SETTINGS_FILE)
    if required and not os.path.exists(p):
        sys.exit(f"{SETTINGS_FILE} not found in {root}: run 'batch' on this folder first.")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            s.update(json.load(f))
    return s


def bg_subtract(img, fraction=0.5):
    v = np.sort(img.ravel())
    low = v[: max(1, int(v.size * fraction))].astype(np.int64)
    back = np.bincount(low - low.min()).argmax() + low.min()
    return np.clip(img.astype(np.float32) - back, 0, None), float(back)


def plane(arr, ch):
    return arr[ch - 1].max(axis=0)


def nuclei_mask(dapi, px, s):
    d, _ = bg_subtract(dapi, s["background_fraction"])
    thr = s["nucleus_threshold"] or filters.threshold_otsu(d)
    m = d > thr
    if s["nucleus_local_ratio"]:
        local = ndi.gaussian_filter(d, s["nucleus_local_sigma_um"] / px)
        m &= d > s["nucleus_local_ratio"] * local
    m = ndi.binary_closing(m, structure=np.ones((3, 3)), iterations=1)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        sizes = np.bincount(lab.ravel())
        ok = sizes >= s["min_nucleus_area_um2"] / (px * px)
        ok[0] = False
        m = ok[lab]
    return m


def flatten_bright(img, px, radius_um, step_um=0.25):
    if not radius_um:
        return img
    f = max(1, int(round(step_um / px)))
    small = ndi.gaussian_filter(img, f / 2)[::f, ::f] if f > 1 else img
    r = max(1, int(round(radius_um / (px * f))))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    o = ndi.grey_opening(small, footprint=(yy ** 2 + xx ** 2) <= r * r)
    H, W = img.shape
    return ndi.zoom(o, (H / o.shape[0], W / o.shape[1]), order=1)[:H, :W] if f > 1 else o


def segment(arr, px, s):
    seg, back = bg_subtract(plane(arr, s["seg_channel"]), s["background_fraction"])
    sm = ndi.gaussian_filter(seg, s["mask_smooth_um"] / px) if s["mask_smooth_um"] else seg
    mask = np.pad(sm > s["cell_threshold"], 4, mode="edge")
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=2))[4:-4, 4:-4]
    flat = flatten_bright(seg, px, s.get("ignore_bright_um", 0))
    inside = mask if mask.any() else np.ones_like(mask)

    def combined(sigma_um):
        sp = ndi.gaussian_filter(flat, sigma_um / px)
        g = filters.sobel(sp)
        return g / (np.percentile(g[inside], 99) + 1e-9) - sp / (np.percentile(sp[inside], 99) + 1e-9)

    nuc = np.zeros(mask.shape, bool)
    use_dapi = s["use_dapi_seeds"] and s["nucleus_channel"] and s["nucleus_channel"] <= arr.shape[0]
    if use_dapi:
        nuc = nuclei_mask(plane(arr, s["nucleus_channel"]), px, s)
        markers, _ = ndi.label(nuc & mask)
    else:
        L = combined(max(s["split_smooth_um"], 1.0))
        L = np.where(mask, L, L[inside].max() + 1)
        h = float(s["seed_contrast"])
        rec = morphology.reconstruction(L + h, L, method="erosion")
        markers, _ = ndi.label(((rec - L) >= h * 0.999) & mask)
    split = ndi.gaussian_filter(flat, s["split_smooth_um"] / px)
    if s["split_method"] == "intensity":
        land = -split
    elif s["split_method"] == "distance":
        land = ndi.distance_transform_edt(markers == 0)
    elif s["split_method"] == "gradient":
        land = filters.sobel(split)
    else:
        land = combined(s["split_smooth_um"])
    lab = segmentation.watershed(land, markers, mask=mask)
    out = np.zeros_like(lab)
    min_px = s["min_cell_area_um2"] / (px * px)
    H, W = lab.shape
    k = 0
    n_small = n_edge = 0
    for r in measure.regionprops(lab):
        r0, c0, r1, c1 = r.bbox
        m = ndi.binary_fill_holes(r.image)
        if m.sum() < min_px:
            n_small += 1
            continue
        if s["exclude_edge_cells"] and (r0 <= 1 or c0 <= 1 or r1 >= H - 1 or c1 >= W - 1):
            n_edge += 1
            continue
        k += 1
        out[r0:r1, c0:c1][m] = k
    return out, nuc, mask, {"background": back, "n_cells": k, "n_too_small": n_small, "n_edge": n_edge}


def labels_to_rois(lab):
    rois = []
    for r in measure.regionprops(lab):
        r0, c0, r1, c1 = r.bbox
        m = np.pad(r.image, 1).astype(float)
        cs = measure.find_contours(m, 0.5)
        if not cs:
            continue
        c = max(cs, key=len)
        c = measure.approximate_polygon(c, tolerance=0.25)
        y = c[:, 0] + r0 - 1 + 0.5
        x = c[:, 1] + c0 - 1 + 0.5
        roi = roifile.ImagejRoi.frompoints(np.column_stack([x, y])[:-1])
        roi.name = f"cell{len(rois) + 1}"
        rois.append(roi)
    return rois


def save_zip(path, rois):
    if os.path.exists(path):
        os.remove(path)
    roifile.roiwrite(path, rois)


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def composite(arr, s):
    chans = [c for c in (s["seg_channel"], s["nucleus_channel"]) if c and c <= arr.shape[0]]
    rgb = np.zeros(arr.shape[2:] + (3,))
    for c in chans:
        p = plane(arr, c).astype(float)
        lo, hi = np.percentile(p, 1), np.percentile(p, 99.5)
        v = np.clip((p - lo) / max(hi - lo, 1), 0, 1)
        if c == s["seg_channel"]:
            v = np.sqrt(v)
        else:
            v = 0.6 * v
        rgb += v[..., None] * hex_rgb(COLOR_CHANNELS.get(c, "#ffffff"))
    return np.clip(rgb, 0, 1)


def draw(ax, rgb, lab, nuc, title, rejected=()):
    ax.clear()
    if rejected:
        rgb = rgb.copy()
        rej_mask = np.isin(lab, list(rejected))
        rgb[rej_mask] = 0.5 * rgb[rej_mask] + 0.5 * np.array([0.9, 0.1, 0.1])
    ax.imshow(rgb, interpolation="nearest")
    if nuc is not None and nuc.any():
        ax.contour(nuc, levels=[0.5], colors="#7fb2ff", linewidths=0.6)
    if lab.max():
        ax.contour(segmentation.find_boundaries(lab, mode="inner"), levels=[0.5], colors="yellow", linewidths=0.8)
        for r in measure.regionprops(lab):
            y, x = r.centroid
            rej = r.label in rejected
            ax.text(x, y, "X" if rej else str(r.label), color="#ff3b3b" if rej else "white",
                    fontsize=11 if rej else 8, ha="center", va="center", fontweight="bold")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def time_label(path, root):
    rel = os.path.relpath(os.path.dirname(path), root)
    return "" if rel in (".", "") else rel.split(os.sep)[0]


def batch(root, files):
    s = load_settings(root)
    if not os.path.exists(os.path.join(root, SETTINGS_FILE)):
        with open(os.path.join(root, SETTINGS_FILE), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    qc = os.path.join(root, f"AutoCells_QC_{stamp}")
    os.makedirs(qc, exist_ok=True)
    rows, log = [], [f"auto_cells batch {stamp}", json.dumps(s, indent=2), ""]
    for k, path in enumerate(files, 1):
        rel = os.path.relpath(path, root)
        series = read_czi(path)
        px = pixel_size_um(path)
        if not px:
            sys.exit(f"No pixel size in {rel}; set PIXEL_SIZE_UM.")
        stem = os.path.splitext(path)[0]
        for slabel, arr in series:
            zpath = (stem if len(series) == 1 else f"{stem}_s{slabel}") + ".zip"
            if os.path.exists(zpath) and not OVERWRITE:
                log.append(f"[{k}/{len(files)}] {rel}: {os.path.basename(zpath)} exists - kept (OVERWRITE = False)")
                print(log[-1])
                continue
            lab, nuc, mask, inf = segment(arr, px, s)
            rois = labels_to_rois(lab)
            save_zip(zpath, rois)
            for r in measure.regionprops(lab):
                rows.append({"File": os.path.basename(stem), "Folder": time_label(path, root), "Series": slabel,
                             "Cell": f"cell{r.label}", "area_um2": r.area * px * px, "background": inf["background"],
                             "has_nucleus": bool(nuc[lab == r.label].any()) if s["use_dapi_seeds"] else np.nan})
            fig, ax = plt.subplots(figsize=(8, 8))
            draw(ax, composite(arr, s), lab, nuc if s["use_dapi_seeds"] else None,
                 f"{rel}  ·  {inf['n_cells']} cells")
            safe = re.sub(r"[^\w.\-]+", "_", os.path.splitext(rel)[0] + (f"_s{slabel}" if len(series) > 1 else ""))
            fig.savefig(os.path.join(qc, safe + ".png"), dpi=90, bbox_inches="tight")
            plt.close(fig)
            log.append(f"[{k}/{len(files)}] {rel}: {inf['n_cells']} cells (removed {inf['n_too_small']} small, "
                       f"{inf['n_edge']} at border), background {inf['background']:.0f} -> {os.path.basename(zpath)}"
                       f"  [{channel_order_note(path)}]")
            print(log[-1])
    if rows:
        df = pd.DataFrame(rows)
        df.round(2).to_csv(os.path.join(qc, "cells.csv"), index=False)
        g = df.groupby("Folder")["area_um2"]
        summ = pd.DataFrame({"n_cells": g.size(), "median_area_um2": g.median(), "mean_area_um2": g.mean()})
        summ.round(1).to_csv(os.path.join(qc, "cell_area_by_time.csv"))
        t = summ.index.to_series().str.extract(r"(-?\d+(?:\.\d+)?)")[0].astype(float)
        order = t.sort_values().index if t.notna().all() else summ.index
        fig, ax = plt.subplots(figsize=(5, 3.6))
        data = [df.loc[df["Folder"] == f, "area_um2"] for f in order]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(list(order))
        ax.set_ylabel("cell area (µm²)")
        ax.set_title("Cell area per time point (mask must not shrink over time)", fontsize=9, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(qc, "cell_area_by_time.png"), dpi=130)
        plt.close(fig)
        log.append("\n" + summ.round(1).to_string())
    with open(os.path.join(qc, "auto_cells_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"\nDone. QC in {qc}")
    return qc


def ask_folder(title):
    tkinter.Tk().withdraw()
    return filedialog.askdirectory(title=title)


def main():
    folder = IMAGE_FOLDER or ask_folder("Image folder (sub-folders per time point)")
    if not folder:
        sys.exit("No folder chosen.")
    root = os.path.abspath(folder)
    if not os.path.isdir(root):
        sys.exit(f"Image folder not found:\n  {root}")
    files = list_images(root)
    if not files:
        sys.exit("No .czi images found.")
    return batch(root, files)


# Compaction index
MARKER_NAME = "marker"
NUCLEUS_K = 3.0
EXCLUDE = []
EXCITATION = {"561": 561, "marker": 633, "lc3b": 488, "dapi": 405}
EMPTY_GLASS_DIST_UM = 2.0
MIN_EMPTY_UM2 = 36.0
NUCLEUS_MIN_UM2 = 5.0
EIGHT = np.ones((3, 3), bool)


def read_czi_channels(path):
    with pyczi.open_czi(path) as doc:
        box = doc.total_bounding_box_no_pyramid
        ex = [int(round(float(c["ExcitationWavelength"]))) for c in channels(doc)]
        planes = {k: doc.read(plane={"C": box["C"][0] + ex.index(w), "Z": box.get("Z", (0, 1))[0],
                                     "T": box.get("T", (0, 1))[0]})[..., 0] for k, w in EXCITATION.items()}
        items = doc.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
        px = next(float(i["Value"]) * 1e6 for i in (items if isinstance(items, list) else [items]) if i["@Id"] == "X")
        c561 = next(c for c in channels(doc) if int(round(float(c["ExcitationWavelength"]))) == 561)
        setting = f'{c561.get("DetectorSettings", {}).get("Gain", "")}/' \
                  f'{c561.get("LightSourcesSettings", {}).get("LightSourceSettings", {}).get("Attenuation", "")}'
    return planes, px, setting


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


def read_cells(path, h, w):
    rois = roifile.roiread(os.path.splitext(path)[0] + ".zip")
    cells = []
    for r in (rois if isinstance(rois, list) else [rois]):
        c = r.coordinates()
        m = polygon_mask(c[:, 0], c[:, 1], h, w)
        if m.any():
            cells.append((r.name, m))
    return cells


def otsu(values):
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    between = w0 * w1 * (m0 / np.maximum(w0, 1) - (m0[-1] - m0) / np.maximum(w1, 1)) ** 2
    return centers[np.argmax(between)]


def empty_glass(img, cells, px, settings):
    allcells = np.zeros(img["lc3b"].shape, bool)
    for _, m in cells:
        allcells |= m
    far = ~ndi.binary_dilation(allcells, iterations=int(round(EMPTY_GLASS_DIST_UM / px)))
    seg, _ = bg_subtract(img["lc3b"], settings["background_fraction"])
    gfp = ndi.gaussian_filter(seg, settings["mask_smooth_um"] / px) > settings["cell_threshold"]
    gfp = ndi.binary_dilation(gfp, iterations=int(round(1.0 / px)))
    nuc = ndi.binary_dilation(nuclei_mask(img["dapi"], px, settings), iterations=int(round(2.0 / px)))
    return far & ~gfp & ~nuc


def nucleus(dapi, cell, px):
    m = ndi.binary_fill_holes((dapi > otsu(dapi[cell])) & cell)
    lab, n = ndi.label(m, structure=EIGHT)
    size = np.bincount(lab.ravel())
    keep = size >= NUCLEUS_MIN_UM2 / (px * px)
    keep[0] = False
    return keep[lab]


def dispersion(w, pix, L):
    rr, cc_ = np.nonzero(pix)
    wv = w[pix]
    if wv.sum() <= 0:
        return np.nan
    r0, c0 = (rr * wv).sum() / wv.sum(), (cc_ * wv).sum() / wv.sum()
    return float((wv * np.hypot(rr - r0, cc_ - c0)).sum() / wv.sum() / L)


def analyse_cell(full, dapi_full, cell2d, px):
    ys, xs = np.nonzero(cell2d)
    y0, y1, x0, x1 = max(ys.min() - 3, 0), ys.max() + 4, max(xs.min() - 3, 0), xs.max() + 4
    cell = cell2d[y0:y1, x0:x1]
    nuc = nucleus(dapi_full[y0:y1, x0:x1], cell, px)
    L = regionprops(cell.astype(np.uint8))[0].axis_major_length
    out = {}
    for ch, I in full.items():
        I = I[y0:y1, x0:x1].astype(np.float64)
        keep_nuc = nuc & (I > NUCLEUS_K * np.median(I[nuc])) if nuc.any() else nuc
        pix = cell & ~(nuc & ~keep_nuc)
        D = dispersion(np.clip(I - np.median(I[pix]), 0, None), pix, L)
        D_uniform = dispersion(np.ones_like(I), pix, L)
        out[ch] = dict(dispersion_index=D, dispersion_uniform=D_uniform, compaction_ratio=D_uniform / D,
                       compaction_index=D_uniform / D - 1.0)
    return out


def compaction(IMAGE_FOLDER, OUTPUT_FOLDER=""):
    if not IMAGE_FOLDER:
        IMAGE_FOLDER = ask_folder("Image folder (sub-folders per time point)")
        if not IMAGE_FOLDER:
            sys.exit("No folder chosen.")
        OUTPUT_FOLDER = ask_folder("Output folder - Cancel = inside the image folder") or ""
        if OUTPUT_FOLDER:
            OUTPUT_FOLDER = os.path.join(OUTPUT_FOLDER, "RESULTS_compaction_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    OUT = OUTPUT_FOLDER or os.path.join(IMAGE_FOLDER, "RESULTS_compaction_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists already - not overwritten.")

    images = []
    for d, sub, files in os.walk(IMAGE_FOLDER):
        sub[:] = sorted(s for s in sub if not s.startswith(("_EXCLUDED", "RESULTS_", "Coloc_")))
        images += [os.path.join(d, f) for f in sorted(files)
                   if f.lower().endswith(".czi") and not any(x in f for x in EXCLUDE)]
    if not images:
        sys.exit(f"No .czi images in {IMAGE_FOLDER}")
    settings = load_settings(IMAGE_FOLDER, required=True)
    os.makedirs(OUT)
    log = open(os.path.join(OUT, "log.txt"), "w", encoding="utf-8")
    log.write(f"compaction_index  {datetime.now():%Y-%m-%d %H:%M}\nIMAGE_FOLDER {IMAGE_FOLDER}\nnucleus k {NUCLEUS_K}, "
              f"background fraction {settings['background_fraction']}, excluded {EXCLUDE}\n{len(images)} images\n")


    info = []
    for path in images:
        img, px, setting = read_czi_channels(path)
        cells = read_cells(path, *img["lc3b"].shape)
        e = empty_glass(img, cells, px, settings)
        name = os.path.splitext(os.path.basename(path))[0]
        info.append(dict(path=path, File=name, Experiment=re.search(r"(FBExp\d+\.\d+)", name).group(1),
                         Time_label=os.path.relpath(os.path.dirname(path), IMAGE_FOLDER).split(os.sep)[0],
                         setting=setting, empty_px=int(e.sum()), empty_um2=float(e.sum() * px * px),
                         bg_image=float(img["561"][e].astype(np.float64).mean()) if e.any() else np.nan))
        print("background", name, flush=True)
    info = pd.DataFrame(info)
    ok = info[info.empty_um2 >= MIN_EMPTY_UM2]
    slide = ok.groupby(["Experiment", "Time_label", "setting"]).apply(
        lambda g: np.average(g.bg_image, weights=g.empty_px)).rename("bg_slide").reset_index()
    info = info.merge(slide, on=["Experiment", "Time_label", "setting"], how="left")
    info["background"] = np.where(info.empty_um2 >= MIN_EMPTY_UM2, info.bg_image, info.bg_slide)


    rows = []
    for r in info.itertuples():
        img, px, _ = read_czi_channels(r.path)
        cells = read_cells(r.path, *img["lc3b"].shape)
        full = {"LC3B": bg_subtract(img["lc3b"], settings["background_fraction"])[0],
                MARKER_NAME: bg_subtract(img["marker"], settings["background_fraction"])[0]}
        for cell_name, m in cells:
            if img["561"][m].astype(np.float64).mean() - r.background <= 0:
                continue
            for ch, v in analyse_cell(full, img["dapi"], m, px).items():
                rows.append(dict(Channel=ch, Experiment=r.Experiment,
                                 Time=float(re.search(r"\d+(?:\.\d+)?", r.Time_label).group()), File=r.File, Cell=cell_name, **v))
        print("cells", r.File, flush=True)
    cells = pd.DataFrame(rows)
    cells.to_csv(os.path.join(OUT, "compaction_per_cell.csv"), index=False)
    g = cells.groupby(["Channel", "Experiment", "Time"])
    pe = g[["compaction_index", "compaction_ratio"]].mean()
    pe["cells"] = g.compaction_index.count()
    pe.reset_index().to_csv(os.path.join(OUT, "compaction_per_experiment.csv"), index=False)
    log.write(f"{len(cells) // 2} cells (561-positive)\nsaved {OUT}\n")
    log.close()
    print("saved", OUT)


if __name__ == "__main__":
    if MODE == "compaction":
        compaction(IMAGE_FOLDER, sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        main()

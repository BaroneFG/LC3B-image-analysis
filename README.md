[README.md](https://github.com/user-attachments/files/36302786/README.md)
# Analysis code for Barone et al. 2026 - LRRK2/STING

<sub>**Author:** Francesco G. Barone, PhD - **Version:** v1</sub>

Code for LC3B compaction index, clustering ratio, object-based colocalization and marker enrichment analysis.

## Scripts

| Script | Purpose |
|---|---|
| `compaction_index.py` | Cell segmentation and LC3B compaction index per cell in Airyscan images (.czi). The compaction index is a clustering metric that measures how closely LC3B signal is gathered around its centre, accounting for cell size and shape. |
| `compaction_with_mask.py` | LC3B compaction index within the LC3B puncta mask in iMGL |
| `clustering_nikon.py` | LC3B clustering ratio per object and per well in Nikon time-lapse images (.nd2) |
| `LC3B_enrichment.py` | Enrichment of marker signal at LC3B structures in Airyscan images, using segmentation from `compaction_index.py` |
| `LC3B_associated_vesicles_fraction.py` | Fraction of marker vesicles associated with LC3B in Airyscan images, using segmentation from `compaction_index.py` |

## Requirements

Requires Python 3.12 with numpy, scipy, scikit-image, pandas,  matplotlib, tifffile, pylibCZIrw, nd2reader, roifile and openpyxl.

License: MIT, see `LICENSE`.

## Citation

The manuscript citation will be added when the preprint is available.

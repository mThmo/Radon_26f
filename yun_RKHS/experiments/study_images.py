"""Test images for experiments/krpg_study.jl (bd blkMgc-ga2), from data already on disk (see ../data/README.md).

Writes ../data/study_images/<name>.npy (float32, square, values in [0, 1], zero outside the inscribed disc), a preview
<name>.png and manifest.csv (name, file, p_max). Run with the system Python (needs h5py):  python experiments/study_images.py
  chest_lodopab_<k>  LoDoPaB-CT ground-truth slices (LIDC-IDRI chest CT; ODC-By 1.0), three different patients;
                     slice 100 is upper abdomen (kidneys) and is named abdomen_lodopab_100
  apple_<id>         Apple CT ground truth (CWI; CC BY 4.0)
  cell               scikit-image's 'cell' microscopy image (public domain), as an attenuation map
  head_ct            scikit-image's 'brain' test stack (a head CT, slice 4), ../data/downloads/brain.tiff
  amoeba             two Amoeba proteus, light micrograph (Fritzmann2002, CC BY-SA 4.0), ../data/downloads/; attenuation
                     -log(I / I_background) (Beer-Lambert), cropped to the two cells
Sources and licences of the downloads: ../data/downloads/SOURCES.md
"""
import os, csv
import numpy as np
import h5py, tifffile
from PIL import Image
import skimage.data

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data"); OUT = os.path.join(DATA, "study_images"); os.makedirs(OUT, exist_ok=True)
LODOPAB_SLICES = [int(s) for s in os.environ.get("STUDY_LODOPAB", "10,45,100").split(",")]
ABDOMEN = {100}                          # checked by eye in the previews (kidneys, bowel)


def finish(a):
    """Centre-crop to a square, scale to [0, 1], zero outside the inscribed disc."""
    a = np.asarray(a, dtype=np.float64); h, w = a.shape; s = min(h, w)
    a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    a = a - a.min(); a = a / a.max()
    yy, xx = np.mgrid[:s, :s]; a[np.hypot(xx - (s - 1) / 2, yy - (s - 1) / 2) > s / 2 - 1] = 0.0
    return a.astype(np.float32)


rows = []
with h5py.File(os.path.join(DATA, "lodopab", "ground_truth_test_000.hdf5"), "r") as f:
    ids = open(os.path.join(DATA, "lodopab", "patient_ids_rand_test.csv")).read().split()
    for k in LODOPAB_SLICES:
        part = "abdomen" if k in ABDOMEN else "chest"                      # LoDoPaB slices also include upper abdomen
        rows.append((f"{part}_lodopab_{k}", finish(f["data"][k]), 7.0, f"patient {ids[k]}"))
rows.append(("apple_31101_214", finish(tifffile.imread(os.path.join(DATA, "apple_ct", "ground_truth", "31101_214.tif"))), 5.0, ""))
rows.append(("cell", finish(skimage.data.cell()), 5.0, ""))
head = tifffile.imread(os.path.join(DATA, "downloads", "brain.tiff"))[4].astype(float)
rows.append(("head_ct", finish(np.minimum(head, np.percentile(head, 99.9))), 5.0, "slice 4 of 10, clipped at the 99.9th percentile"))
am = np.asarray(Image.open(os.path.join(DATA, "downloads", "amoeba_proteus_light_microscope.jpg")).convert("L"), float)[900:1700, 700:1500]
rows.append(("amoeba", finish(np.maximum(-np.log(np.maximum(am, 1.0) / np.median(am)), 0.0)), 5.0, "crop [900:1700, 700:1500]"))

with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["name", "file", "p_max"])
    for name, a, pm, note in rows:
        np.save(os.path.join(OUT, f"{name}.npy"), a)
        Image.fromarray((255 * a).astype(np.uint8)).save(os.path.join(OUT, f"{name}.png"))
        wr.writerow([name, f"{name}.npy", pm]); print(name, a.shape, note)

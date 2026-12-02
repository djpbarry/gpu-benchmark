"""Print the shape, dtype, metadata and value range of TIFF files (stage 3 data check).

For each file: size on disk, each series' shape, axes and dtype, compression, ImageJ metadata
(channels, slices, spacing, unit), and the XY pixel size from the resolution tags. Values are
summarised from up to --sample-planes evenly spaced planes, so multi-GB volumes are not read in
full: min/max, percentiles, and whether a 16-bit file holds only 12-bit values (max <= 4095).
Files whose names suggest labels (seg, GT, label, mask) also get the number of distinct values
in the sample; with --full the whole array is read and labels are counted exactly.

Usage: pixi run python inspect_tiff.py PATH [PATH ...]   (files or directories, searched recursively)
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import tifffile

LABEL_NAME = re.compile(r"seg|gt|label|mask", re.IGNORECASE)


def xy_pixel_size_um(page):
    """Pixel size from the resolution tags, in µm, or None."""
    tags = page.tags
    if "XResolution" not in tags:
        return None
    num, den = tags["XResolution"].value
    if num == 0:
        return None
    px = den / num  # units per pixel
    unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else 2
    unit = int(unit)
    if unit == 2:      # inch
        return px * 25400
    if unit == 3:      # cm
        return px * 10000
    return px          # no unit: ImageJ stores µm here when its metadata unit is micron


def plane_stack(path, series_index, series, n_planes, full):
    """Return (array, description) of the planes to summarise."""
    shape = series.shape
    yx = shape[-2:]
    n_total = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
    if full or n_total <= n_planes:
        return series.asarray(), "all planes"
    idx = np.linspace(0, n_total - 1, n_planes).round().astype(int)
    try:
        # Uncompressed contiguous data, including ImageJ files over 4 GB that have one IFD.
        mm = tifffile.memmap(path, series=series_index, mode="r")
        planes = np.asarray(mm.reshape(n_total, *yx)[idx])
        how = "memmap"
    except Exception:
        # Compressed or non-contiguous data: read pages one at a time.
        planes = np.stack([series.pages[i].asarray() for i in idx])
        how = "pages"
    return planes, f"{len(idx)} of {n_total} planes, {how}"


def describe(path, n_planes, full):
    print(f"== {path}  ({os.path.getsize(path) / 2**20:.1f} MiB on disk)")
    with tifffile.TiffFile(path) as tf:
        page = tf.pages.first
        # Enum or plain int: files without a PhotometricInterpretation tag give int 0.
        def name(v):
            return getattr(v, "name", v)
        print(f"  pages in file: {len(tf.pages)}  compression={name(page.compression)}  "
              f"photometric={name(page.photometric)}  bigtiff={tf.is_bigtiff}")
        px = xy_pixel_size_um(page)
        unit = page.tags["ResolutionUnit"].value if "ResolutionUnit" in page.tags else None
        unit = getattr(unit, "name", unit)
        print(f"  XY pixel size from tags: {px:.4f} um (ResolutionUnit={unit})" if px
              else "  XY pixel size from tags: none")
        if tf.is_imagej:
            md = tf.imagej_metadata or {}
            keep = {k: md[k] for k in ("channels", "slices", "frames", "spacing", "unit",
                                       "finterval", "hyperstack", "mode", "min", "max")
                    if k in md}
            print(f"  ImageJ metadata: {keep}")
        if tf.is_ome:
            print("  OME-XML present (first 300 chars):")
            print("   ", tf.ome_metadata[:300].replace("\n", " "))
        if page.description and not (tf.is_imagej or tf.is_ome):
            print(f"  ImageDescription: {page.description[:200]!r}")

        for i, s in enumerate(tf.series):
            nbytes = int(np.prod(s.shape)) * s.dtype.itemsize
            print(f"  series {i}: shape={s.shape} axes={s.axes} dtype={s.dtype} "
                  f"({nbytes / 2**30:.2f} GiB uncompressed)")
            if s.dtype.kind not in "biuf":
                continue
            a, how = plane_stack(path, i, s, n_planes, full)
            p = np.percentile(a, [1, 50, 99, 99.9])
            print(f"    values ({how}): min={a.min()} max={a.max()} "
                  f"p1/50/99/99.9={' / '.join(f'{x:g}' for x in p)}")
            if s.dtype == np.uint16:
                print(f"    fits in 12 bits: {bool(a.max() <= 4095)}")
            if LABEL_NAME.search(Path(path).name) and s.dtype.kind in "biu":
                values = np.unique(a)
                n = len(values) - int(values[0] == 0)
                print(f"    distinct non-zero values ({how}): {n}"
                      + ("" if full else " (sample only; use --full for an exact count)"))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="+")
    p.add_argument("--sample-planes", type=int, default=16)
    p.add_argument("--full", action="store_true", help="read whole arrays (needs RAM)")
    args = p.parse_args()

    files = []
    for path in map(Path, args.paths):
        if path.is_dir():
            files += sorted(f for f in path.rglob("*") if f.suffix.lower() in (".tif", ".tiff"))
        else:
            files.append(path)
    for f in files:
        try:
            describe(str(f), args.sample_planes, args.full)
        except Exception as e:  # keep going with the other files
            print(f"  ERROR: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

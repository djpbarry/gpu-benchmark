"""Print the structure and contents of HDF5 files (stage 3 data check, brief §7 decision 13).

For every group and dataset: path, attributes, and for datasets shape, dtype, chunking,
compression and value range. uint8 and float datasets (intensities) get percentiles, and their
values are listed if there are few (e.g. a binary mask). Wider integer datasets are treated as
label images: distinct values are listed if few, otherwise object-size statistics are given,
with 0 as background.

Usage: pixi run python inspect_h5.py FILE.h5 [FILE.h5 ...]
"""

import argparse

import h5py
import numpy as np

LIST_VALUES_UP_TO = 10


def fmt_attrs(obj, indent):
    for k, v in obj.attrs.items():
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        print(f"{indent}@{k} = {v!r}")


def describe_dataset(name, ds):
    print(f"  dataset /{name}")
    print(f"    shape={ds.shape} dtype={ds.dtype} chunks={ds.chunks} "
          f"compression={ds.compression} size={ds.size * ds.dtype.itemsize / 2**20:.1f} MiB")
    fmt_attrs(ds, "    ")
    if ds.size == 0 or ds.dtype.kind not in "biuf":
        return
    a = ds[()]
    print(f"    min={a.min()} max={a.max()} mean={a.mean():.3f}")
    if ds.dtype.kind not in "biu" or ds.dtype.itemsize == 1:
        # Intensities (raw images are uint8 or float); labels are wider integers.
        p = np.percentile(a, [1, 50, 99, 99.9])
        print(f"    percentiles 1/50/99/99.9: {' / '.join(f'{x:g}' for x in p)}")
        if ds.dtype.kind in "biu":
            n = len(np.unique(a))
            print(f"    distinct values: {n}")
            if n <= LIST_VALUES_UP_TO:
                for v, c in zip(*np.unique(a, return_counts=True)):
                    print(f"      {v}: {c} voxels ({100 * c / a.size:.2f}%)")
        return
    values, counts = np.unique(a, return_counts=True)
    print(f"    distinct values: {len(values)}")
    if len(values) <= LIST_VALUES_UP_TO:
        for v, c in zip(values, counts):
            print(f"      {v}: {c} voxels ({100 * c / a.size:.2f}%)")
        return
    fg = values != 0
    sizes = counts[fg]
    n_bg = int(counts[~fg].sum())
    print(f"    background (0): {n_bg} voxels ({100 * n_bg / a.size:.2f}%)")
    print(f"    labels != 0: {len(sizes)}; object size (voxels) min={sizes.min()} "
          f"median={int(np.median(sizes))} max={sizes.max()}")
    # Per-axis extent of the largest objects helps tell cells from merged background regions.
    for v in values[fg][np.argsort(sizes)[-3:][::-1]]:
        idx = np.nonzero(a == v)
        extent = tuple(int(i.max() - i.min() + 1) for i in idx)
        print(f"      label {v}: {int((a == v).sum())} voxels, bounding box {extent}")


def inspect(path):
    print(f"== {path}")
    with h5py.File(path, "r") as f:
        print("  root attributes:")
        fmt_attrs(f, "    ")

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                print(f"  group /{name}")
                fmt_attrs(obj, "    ")
            elif isinstance(obj, h5py.Dataset):
                describe_dataset(name, obj)

        f.visititems(visit)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    args = p.parse_args()
    for path in args.files:
        try:
            inspect(path)
        except Exception as e:  # keep going with the other files
            print(f"  ERROR: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

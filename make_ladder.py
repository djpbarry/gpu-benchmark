"""Cut a ladder of crop sizes from one two-channel volume (stage 3, brief §3.1 and decision 14).

Inputs are two single-channel ZYX TIFFs on the same voxel grid: a nuclear stain and a membrane /
cell-wall marker (e.g. S-BIAD1026 volume 420: `420_n_stain_TO-PRO-3.tif` + `420_cellwall.tif`).
Each crop is written as a ZCYX OME-TIFF at the source dtype (in native byte order; ImageJ
sources are big-endian), with **channel 0 = nuclear and
channel 1 = membrane**, so the benchmark configurations are:
  nuclei only:  benchmark.py --channels 0 --task nuclei
  both:         benchmark.py --channels 1 0 --task both
All crops are centred on the same point (default: the volume centre; set --center). Crops are
written plane by plane, so the full volume does not have to fit in memory. A sidecar
`ladder.csv` lists each crop's file, shape, origin in the source, pixel sizes and the ladders it
belongs to.

Default ladder (decision 14; sizes larger than the volume are clipped, duplicates merged):
  XY ladder at Z=120:     256², 512², 1024², min(Y,X)², full Y×X
  Z ladder at XY=1024²:   30, 60, 120, 240, full Z
  full volume
Override with --size Z Y X (repeatable; 0 means the full extent), which replaces the default.

Usage:
  pixi run python make_ladder.py --nuclear N.tif --membrane M.tif --outdir DIR [--xy-um 0.0632 --z-um 0.2289]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile

XY_LADDER_Z = 120
XY_LADDER = (256, 512, 1024)
Z_LADDER_XY = 1024
Z_LADDER = (30, 60, 120, 240)
CHANNEL_NAMES = ("nuclear", "membrane")


def open_volume(path):
    """Memory-map an uncompressed ZYX TIFF; fall back to reading it into memory."""
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        print(f"  {path}: not memory-mappable (compressed?), reading into memory")
        return tifffile.imread(path)


def source_pixel_sizes(path):
    """(xy_um, z_um) from an ImageJ TIFF: resolution tags + ImageJ unit/spacing. None if unknown."""
    with tifffile.TiffFile(path) as tf:
        md = tf.imagej_metadata or {}
        tags = tf.pages.first.tags
        unit = str(md.get("unit", "")).lower()
        microns = unit in ("micron", "microns", "um", "µm", "\\u00b5m")
        xy = None
        if microns and "XResolution" in tags:
            num, den = tags["XResolution"].value
            xy = den / num if num else None
        z = md.get("spacing") if microns else None
        return xy, z


def ladder_sizes(shape, explicit):
    """[(Z, Y, X), set_of_ladder_names] for each crop, clipped to the volume and merged."""
    Z, Y, X = shape
    if explicit:
        wanted = [((z or Z, y or Y, x or X), "custom") for z, y, x in explicit]
    else:
        side = min(Y, X)
        wanted = [((XY_LADDER_Z, s, s), "xy") for s in (*XY_LADDER, side)]
        wanted.append(((XY_LADDER_Z, Y, X), "xy"))
        wanted += [((z, Z_LADDER_XY, Z_LADDER_XY), "z") for z in (*Z_LADDER, Z)]
        wanted.append(((Z, Y, X), "full"))
    sizes = {}
    for (z, y, x), name in wanted:
        key = (min(z, Z), min(y, Y), min(x, X))
        sizes.setdefault(key, set()).add(name)
    return sorted(sizes.items(), key=lambda kv: (np.prod(kv[0]), kv[0]))


def native(dtype):
    """Same type in native byte order: ImageJ writes big-endian, which torch can't take."""
    return dtype.newbyteorder("=")


def crop_origin(shape, size, center):
    return tuple(int(np.clip(c - s // 2, 0, n - s)) for n, s, c in zip(shape, size, center))


def write_crop(path, nuclear, membrane, origin, size, xy_um, z_um):
    sl = tuple(slice(o, o + s) for o, s in zip(origin, size))
    n, m = nuclear[sl], membrane[sl]
    shape = (size[0], 2, size[1], size[2])
    dtype = native(nuclear.dtype)
    nbytes = int(np.prod(shape)) * dtype.itemsize

    def planes():
        for z in range(size[0]):
            yield np.ascontiguousarray(n[z], dtype=dtype)
            yield np.ascontiguousarray(m[z], dtype=dtype)

    tifffile.imwrite(
        path, planes(), shape=shape, dtype=dtype, ome=True,
        bigtiff=nbytes > 2**31, photometric="minisblack",
        # Resolution tags in cm, so benchmark.read_xy_pixel_size can read them too.
        resolution=(1e4 / xy_um, 1e4 / xy_um), resolutionunit="CENTIMETER",
        metadata={"axes": "ZCYX", "PhysicalSizeX": xy_um, "PhysicalSizeY": xy_um,
                  "PhysicalSizeZ": z_um, "Channel": {"Name": list(CHANNEL_NAMES)}},
    )
    return nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nuclear", type=Path, required=True)
    p.add_argument("--membrane", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--xy-um", type=float, help="default: from the nuclear file's tags")
    p.add_argument("--z-um", type=float, help="default: from the nuclear file's ImageJ spacing")
    p.add_argument("--center", type=int, nargs=3, metavar=("Z", "Y", "X"),
                   help="crop centre in source voxels (default: volume centre)")
    p.add_argument("--size", type=int, nargs=3, action="append", metavar=("Z", "Y", "X"),
                   help="crop size; repeatable; 0 = full extent. Replaces the default ladder.")
    p.add_argument("--prefix", help="output file prefix (default: nuclear file stem up to '_')")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the crops without writing")
    args = p.parse_args()

    nuclear, membrane = open_volume(args.nuclear), open_volume(args.membrane)
    for name, v in (("nuclear", nuclear), ("membrane", membrane)):
        if v.ndim != 3:
            raise SystemExit(f"{name} volume must be ZYX, got shape {v.shape}")
    if nuclear.shape != membrane.shape or nuclear.dtype != membrane.dtype:
        raise SystemExit(f"channel mismatch: nuclear {nuclear.shape} {nuclear.dtype}, "
                         f"membrane {membrane.shape} {membrane.dtype}. Which end of Z differs "
                         "is unknown, so this script does not guess; crop the inputs first.")

    xy_file, z_file = source_pixel_sizes(args.nuclear)
    xy_um, z_um = args.xy_um or xy_file, args.z_um or z_file
    if not xy_um or not z_um:
        raise SystemExit(f"pixel size unknown (from file: xy={xy_file}, z={z_file}); "
                         "pass --xy-um and --z-um")
    shape = nuclear.shape
    center = tuple(args.center) if args.center else tuple(n // 2 for n in shape)
    prefix = args.prefix or args.nuclear.stem.split("_")[0]
    print(f"source {shape} {nuclear.dtype}, xy={xy_um:.4f} um, z={z_um:.4f} um, centre {center}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for size, ladders in ladder_sizes(shape, args.size):
        origin = crop_origin(shape, size, center)
        out = args.outdir / f"{prefix}_z{size[0]}_y{size[1]}_x{size[2]}.ome.tif"
        gvox = np.prod(size) / 1e9
        print(f"  {'/'.join(sorted(ladders)):8s} {size} origin {origin} ({gvox:.3f} G voxels) -> {out.name}")
        if args.dry_run:
            continue
        if out.exists() and not args.overwrite:
            print("    exists, skipped (use --overwrite)")
            nbytes = int(np.prod(size)) * 2 * nuclear.dtype.itemsize
        else:
            nbytes = write_crop(out, nuclear, membrane, origin, size, xy_um, z_um)
        rows.append({
            "file": out.name, "ladders": ";".join(sorted(ladders)),
            "size_z": size[0], "size_y": size[1], "size_x": size[2],
            "voxels_per_channel": int(np.prod(size)),
            "origin_z": origin[0], "origin_y": origin[1], "origin_x": origin[2],
            "xy_um": xy_um, "z_step_um": z_um, "channels": 2,
            "channel_names": ";".join(CHANNEL_NAMES), "dtype": str(native(nuclear.dtype)),
            "bytes_uncompressed": nbytes,
            "source_file": f"{args.nuclear};{args.membrane}", "timepoint": "",
        })

    if rows:
        csv_path = args.outdir / "ladder.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {csv_path} ({len(rows)} crops)")


if __name__ == "__main__":
    main()

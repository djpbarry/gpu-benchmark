"""List and download files from the PlantSeg lateral-root OSF component (brief §7 decision 13).

Lists every folder and file (with sizes) in OSF component 2rszy. With --download, fetches the
smallest file from each named folder into --outdir. Uses only the public OSF API (no login).

Examples:
  pixi run python fetch_osf_lateral_root.py                                  # list only
  pixi run python fetch_osf_lateral_root.py --download train nuclei --outdir /path/to/data
"""

import argparse
import json
import os
import shutil
import urllib.request

ROOT = "https://api.osf.io/v2/nodes/2rszy/files/osfstorage/"
UA = {"User-Agent": "gpu-benchmark-data-check"}


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return json.load(r)


def list_all(url):
    """Follow the API's pagination (10 items per page by default)."""
    items = []
    while url:
        d = get_json(url)
        items += d["data"]
        url = d["links"].get("next")
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--download", nargs="*", default=[], metavar="FOLDER",
                   help="download the smallest file from each of these folders")
    p.add_argument("--outdir", default=".")
    args = p.parse_args()

    folders = {}
    for item in list_all(ROOT):
        a = item["attributes"]
        if a["kind"] == "folder":
            files = list_all(item["relationships"]["files"]["links"]["related"]["href"])
            folders[a["name"]] = files
            print(f"{a['name']}/  ({len(files)} files)")
            for f in sorted(files, key=lambda f: f["attributes"]["size"] or 0):
                fa = f["attributes"]
                print(f"  {fa['size'] / 2**20:8.1f} MiB  {fa['name']}")
        else:
            folders.setdefault("", []).append(item)
            print(f"{a['size'] / 2**20:8.1f} MiB  {a['name']}")

    for name in args.download:
        files = [f for f in folders.get(name, []) if f["attributes"]["kind"] == "file"]
        if not files:
            print(f"no files in folder {name!r}")
            continue
        f = min(files, key=lambda f: f["attributes"]["size"])
        dest = os.path.join(args.outdir, f["attributes"]["name"])
        if os.path.exists(dest) and os.path.getsize(dest) == f["attributes"]["size"]:
            print(f"already have {dest}")
            continue
        os.makedirs(args.outdir, exist_ok=True)
        print(f"downloading {f['attributes']['name']} -> {dest}")
        req = urllib.request.Request(f["links"]["download"], headers=UA)
        with urllib.request.urlopen(req, timeout=600) as r, open(dest + ".part", "wb") as out:
            shutil.copyfileobj(r, out)
        os.replace(dest + ".part", dest)


if __name__ == "__main__":
    main()

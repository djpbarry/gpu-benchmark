"""List and download files from the PlantSeg lateral-root OSF component (brief §7 decision 13).

OSF component 2rszy (LateralRootPrimordia) has no files of its own. Its data sits in child
components named train, val, test and nuclei, each with files at the root of its osfstorage.
This lists every child and its files (with sizes). With --download, fetches the smallest file
from each named child into --outdir. Uses only the public OSF API (no login).

Examples:
  pixi run python fetch_osf_lateral_root.py                                  # list only
  pixi run python fetch_osf_lateral_root.py --download train nuclei --outdir /path/to/data
"""

import argparse
import json
import os
import shutil
import time
import urllib.error
import urllib.request

API = "https://api.osf.io/v2/nodes/"
NODE = "2rszy"
UA = {"User-Agent": "gpu-benchmark-data-check"}
RETRY_WAITS_S = (5, 20, 60)


def open_url(url, timeout):
    """urlopen with retries on 5xx (OSF returned a transient 500 from the HPC)."""
    for wait in RETRY_WAITS_S + (None,):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                          timeout=timeout)
        except urllib.error.HTTPError as e:
            body = e.read(500).decode(errors="replace")
            print(f"HTTP {e.code} from {url}: {body}")
            if e.code < 500 or wait is None:
                raise
            print(f"retrying in {wait} s")
            time.sleep(wait)


def get_json(url):
    with open_url(url, timeout=120) as r:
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
                   help="download the smallest file from each of these child components")
    p.add_argument("--outdir", default=".")
    args = p.parse_args()

    folders = {}
    for child in list_all(f"{API}{NODE}/children/"):
        title = child["attributes"]["title"]
        items = list_all(f"{API}{child['id']}/files/osfstorage/")
        files = [f for f in items if f["attributes"]["kind"] == "file"]
        folders[title] = files
        others = len(items) - len(files)
        print(f"{title}/  (node {child['id']}, {len(files)} files"
              + (f", {others} subfolders not listed" if others else "") + ")")
        for f in sorted(files, key=lambda f: f["attributes"]["size"] or 0):
            fa = f["attributes"]
            print(f"  {fa['size'] / 2**20:8.1f} MiB  {fa['name']}")

    for name in args.download:
        files = folders.get(name, [])
        if not files:
            print(f"no files in child component {name!r}")
            continue
        f = min(files, key=lambda f: f["attributes"]["size"])
        dest = os.path.join(args.outdir, f["attributes"]["name"])
        if os.path.exists(dest) and os.path.getsize(dest) == f["attributes"]["size"]:
            print(f"already have {dest}")
            continue
        os.makedirs(args.outdir, exist_ok=True)
        print(f"downloading {f['attributes']['name']} -> {dest}")
        with open_url(f["links"]["download"], timeout=600) as r, open(dest + ".part", "wb") as out:
            shutil.copyfileobj(r, out)
        os.replace(dest + ".part", dest)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Data download instructions and optional fetcher.

Run with --print-only (default) to see sources, licences and checksums
without downloading anything. Run with --download DIR to fetch the Open
Food Facts bulk export and the Zenodo record metadata into DIR. Braesco
supplementary tables are publisher material: download them manually from
the article page and place them in DIR/braesco/.

Licences: Open Food Facts ODbL 1.0 / DbCL 1.0 (share-alike for derived
databases). Menichetti Zenodo deposit: other-open, no named licence
recorded, cite and do not assume redistribution rights. Braesco
supplementary tables: publisher terms, do not redistribute.
"""
import argparse, hashlib, json, os, sys, urllib.request

SOURCES = """
1. Open Food Facts bulk export (snapshot analysed: downloaded 2026-12-09,
   4,954,788 products)
   URL: https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz
   SHA-256 of analysed snapshot: 9e3834866cca24a8af0be7d537fc09a2eda030d5f5ba4f6eccf185727c1e49e4
   Note: the live export changes daily; a later download will not match
   this checksum or the exact counts. Licence: ODbL 1.0, contents DbCL 1.0.
2. FNDDS training data and Menichetti et al. source data
   Zenodo record 7736993, DOI 10.5281/zenodo.7736993
   API: https://zenodo.org/api/records/7736993
   Contains the FNDDS 2009-2010 training file (99 log-nutrients) used for
   the 2,971-food external set and the source-data sheet listing the
   exact 2,484 manual food codes. Sodium inverts to grams per 100 g;
   do not divide by 1,000 (see manuscript Section 3.5 unit audit).
3. Braesco et al. (2022) expert assignment counts
   Article DOI 10.1038/s41430-022-01099-1, publisher supplementary
   tables: 120 marketed foods x 159 evaluators, 111 generic foods x 177
   evaluators. Download manually from the article page.
4. MiniLM encoder sentence-transformers/all-MiniLM-L6-v2
   Model repository terms apply; cite Reimers and Gurevych (2019) and
   Wang et al. (2020).
"""

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", metavar="DIR",
                    help="download OFF export and Zenodo metadata to DIR")
    args = ap.parse_args()
    print(SOURCES)
    if not args.download:
        print("Print-only mode. Nothing downloaded.")
        return
    os.makedirs(args.download, exist_ok=True)
    off = os.path.join(args.download, "en.openfoodfacts.org.products.csv.gz")
    if not os.path.exists(off):
        print("Downloading Open Food Facts export (about 1.5 GB)...")
        urllib.request.urlretrieve(
            "https://static.openfoodfacts.org/data/"
            "en.openfoodfacts.org.products.csv.gz", off)
    print("OFF export SHA-256:", sha256(off))
    meta = os.path.join(args.download, "zenodo_7736993.json")
    urllib.request.urlretrieve("https://zenodo.org/api/records/7736993", meta)
    rec = json.load(open(meta))
    print("Zenodo files:")
    for f in rec.get("files", []):
        print(" ", f.get("key"), f.get("size"), f.get("checksum"))
    print("Download the FNDDS training file and source data from the record,")
    print("and Braesco supplementary tables from the article page, manually.")

if __name__ == "__main__":
    main()

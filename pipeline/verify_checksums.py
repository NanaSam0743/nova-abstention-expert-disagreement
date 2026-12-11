#!/usr/bin/env python3
"""Verify SHA256SUMS in the package root. Usage: python verify_checksums.py"""
import hashlib, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    sums = os.path.join(ROOT, "SHA256SUMS")
    bad = 0; total = 0
    for line in open(sums):
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        path = os.path.join(ROOT, rel)
        total += 1
        if not os.path.exists(path) or sha256(path) != digest:
            print("MISMATCH", rel); bad += 1
    print(f"{total - bad}/{total} files verified")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()

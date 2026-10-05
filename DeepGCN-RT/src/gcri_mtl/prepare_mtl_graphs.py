#!/usr/bin/env python
import argparse
from pathlib import Path

from gcri_mtl import prepare_graphs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/gcri_mtl_graphs"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_graphs(args.pagtn_root, args.cache_root, args.force)


if __name__ == "__main__":
    main()

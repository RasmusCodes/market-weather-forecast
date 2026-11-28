"""Build the processed data store: python scripts/build_data.py [--only equity rates ...]"""
from __future__ import annotations

import argparse
import json

from mwf.data.build import build_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="equity rates credit commodities spx semis compustat")
    args = ap.parse_args()
    print(json.dumps(build_all(args.only), indent=1))


if __name__ == "__main__":
    main()

"""Build the processed data store: python scripts/build_data.py [--only equity rates ...] [--refresh]

Open data (Fama/French, US Treasury, EIA, the semiconductor panel) is downloaded into data/raw when no
local copy exists; --refresh downloads it again. Licensed tables are skipped without local copies.
"""
from __future__ import annotations

import argparse
import json

from mwf.data.build import build_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="equity rates credit commodities spx semis compustat")
    ap.add_argument("--refresh", action="store_true", help="download the open data again")
    args = ap.parse_args()
    print(json.dumps(build_all(args.only, refresh=args.refresh), indent=1))


if __name__ == "__main__":
    main()

"""Regenerate every bundled data fixture deterministically (no network, no torch needed).

    python scripts/build_assets.py            # writes assets/scenarios, reference, shift, battery, answer_keys
    python scripts/build_assets.py --manifest # also refreshes assets/MANIFEST.json (SHA-256 of every asset)

Models are produced separately by scripts/train_models.py (needs torch) and scripts/derive_models.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvia.scenarios.build import DEMO_SEED, build_demo_assets  # noqa: E402
from cvia.scenarios.manifest import write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", default=str(ROOT / "assets"))
    ap.add_argument("--seed", type=int, default=DEMO_SEED)
    ap.add_argument("--manifest", action="store_true", help="refresh assets/MANIFEST.json")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()
    assets = Path(args.assets)
    if not args.manifest_only:
        t = time.time()
        build_demo_assets(assets, seed=args.seed)
        print(f"fixtures written to {assets} in {time.time() - t:.1f}s")
    if args.manifest or args.manifest_only:
        m = write_manifest(assets)
        print(f"MANIFEST.json: {len(m['files'])} files, digest {m['digest'][:16]}")


if __name__ == "__main__":
    main()

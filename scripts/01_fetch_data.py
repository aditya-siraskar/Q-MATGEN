"""
Phase 1 — Data Acquisition
Fetches crystal structures from Materials Project and JARVIS-DFT.
Run: python scripts/01_fetch_data.py
"""

import os
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.phase1_data.mp_fetcher import MaterialsProjectFetcher
from src.phase1_data.jarvis_fetcher import JARVISFetcher


def main():
    mp_key = os.getenv("MP_API_KEY")
    if not mp_key:
        print("ERROR: Set MP_API_KEY in .env")
        sys.exit(1)

    print("=" * 60)
    print("Phase 1: Fetching Materials Project data...")
    print("=" * 60)
    mp = MaterialsProjectFetcher(api_key=mp_key, save_dir="data/raw/mp")
    mp_records = mp.fetch_wide_bandgap(
        min_bandgap=2.0, max_ehull=0.05, max_nsites=50
    )
    print(f"[MP] Done. {len(mp_records)} structures.")

    print("\n" + "=" * 60)
    print("Phase 1: Fetching JARVIS-DFT data...")
    print("=" * 60)
    jarvis = JARVISFetcher(save_dir="data/raw/jarvis")
    jarvis_records = jarvis.fetch(max_samples=50_000, max_ehull=0.3)
    print(f"[JARVIS] Done. {len(jarvis_records)} structures.")

    print("\n[Phase 1] Data acquisition complete.")
    print(f"  MP structures    : {len(mp_records)}")
    print(f"  JARVIS structures: {len(jarvis_records)}")
    print(f"  Total            : {len(mp_records) + len(jarvis_records)}")


if __name__ == "__main__":
    main()

"""Run all factor computations in sequence and print summary statistics."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import pandas as pd
from data_utils import DataManager
import config

# Import all factor computation functions
from factor.mom3 import compute_mom3
from factor.mom12 import compute_mom12
from factor.ctr18 import compute_ctr18
from factor.ctr36 import compute_ctr36
from factor.r52wh import compute_r52wh
from factor.ivol import compute_ivol
from factor.skewness import compute_skewness
from factor.max_ret import compute_max_ret
from factor.es import compute_es
from factor.basis import compute_basis
from factor.basm3 import compute_basm3
from factor.basm12 import compute_basm12
from factor.betacmkt import compute_betacmkt
from factor.volm import compute_volm
from factor.opni import compute_opni
from factor.aliq import compute_aliq


FACTORS = [
    ("MOM3", compute_mom3),
    ("MOM12", compute_mom12),
    ("CTR18", compute_ctr18),
    ("CTR36", compute_ctr36),
    ("R52WH", compute_r52wh),
    ("IVOL", compute_ivol),
    ("SKEWNESS", compute_skewness),
    ("MAX", compute_max_ret),
    ("ES", compute_es),
    ("BASIS", compute_basis),
    ("BASM3", compute_basm3),
    ("BASM12", compute_basm12),
    ("BETACMKT", compute_betacmkt),
    ("VOLM", compute_volm),
    ("OPNI", compute_opni),
    ("ALIQ", compute_aliq),
]


def main():
    dm = DataManager()
    os.makedirs(config.FACTOR_OUTPUT_DIR, exist_ok=True)

    summary_rows = []
    total_start = time.time()

    for name, func in FACTORS:
        print(f"\n{'='*60}")
        print(f"Computing {name}...")
        t0 = time.time()
        try:
            df = func(dm)
            elapsed = time.time() - t0
            out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{name}.parquet")
            df.to_parquet(out, index=False)

            stats = df[name].describe()
            summary_rows.append({
                "factor": name,
                "rows": len(df),
                "symbols": df["symbol"].nunique(),
                "date_min": str(df["year_month"].min()),
                "date_max": str(df["year_month"].max()),
                "mean": f"{stats['mean']:.6f}",
                "std": f"{stats['std']:.6f}",
                "time_sec": f"{elapsed:.1f}",
            })
            print(f"  ✓ {name}: {len(df)} rows, {df['symbol'].nunique()} symbols, {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            summary_rows.append({
                "factor": name, "rows": 0, "symbols": 0,
                "date_min": "", "date_max": "",
                "mean": "", "std": "", "time_sec": f"{elapsed:.1f}",
            })
            print(f"  ✗ {name} FAILED: {e}")

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"ALL FACTORS COMPLETE — total time: {total_elapsed:.1f}s")
    print(f"{'='*60}\n")

    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

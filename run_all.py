"""Run every code-based step of the segmentation, in order (about 3 minutes).

    uv run python run_all.py            # all steps
    uv run python run_all.py --from 6   # start at step 6 (earlier outputs must exist)
"""

import argparse
import importlib
import time

STEPS = {
    2: "step02_understand",
    3: "step03_clean",
    4: "step04_columns",
    5: "step05_prepare",
    6: "step06_kmeans",
    7: "step07_options",
    8: "step08_stability",
    9: "step09_profiles",
    10: "step10_targets",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="start", type=int, default=2, choices=sorted(STEPS))
    a = p.parse_args()
    for n, module in STEPS.items():
        if n < a.start:
            continue
        print(f"\n{'=' * 70}\nStep {n}: {module}\n{'=' * 70}")
        t = time.time()
        importlib.import_module(f"segmentation.{module}").main()
        print(f"[step {n} done in {time.time() - t:.0f} s]")


if __name__ == "__main__":
    main()

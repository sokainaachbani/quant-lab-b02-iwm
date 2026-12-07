"""
D05 - Run the Optuna studies (Train only)
B02 - IWM

Usage (from the repository root):

    python -m src.optimization.run_optimization
    python -m src.optimization.run_optimization --models ridge lstm
    python -m src.optimization.run_optimization --export-only

Only Train (2018-2022) is loaded. Validation and Test are not read.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import optuna

from src.ml_common import load_xy
from src.models.registry import OPTIMIZABLE_KEYS, get_spec
from src.optimization import config
from src.optimization.study_manager import export_studies, run_study


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=OPTIMIZABLE_KEYS)
    parser.add_argument("--n-trials", type=int, default=config.N_TRIALS)
    parser.add_argument("--storage", default=config.STORAGE_URL)
    parser.add_argument(
        "--output-dir", default=str(config.OPTIMIZATION_DIR)
    )
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    specs = [get_spec(key) for key in args.models]
    not_optimizable = [s.key for s in specs if not s.optimizable]
    if not_optimizable:
        raise ValueError(f"Modèles sans optimisation : {not_optimizable}")

    print("=" * 70)
    print("D05 - OPTUNA OPTIMIZATION | B02 - IWM")
    print("=" * 70)

    X_train, y_train, _ = load_xy("train")

    print(
        f"[OK] Train : {len(X_train)} obs | "
        f"{X_train.index.min().date()} -> {X_train.index.max().date()}"
    )
    print("[OK] Validation et Test : NON chargés")
    print(f"[OK] Stockage : {args.storage}")
    print(f"[OK] Essais par étude : {args.n_trials}")

    if not args.export_only:
        for spec in specs:
            start = time.perf_counter()
            run_study(
                spec, X_train, y_train,
                n_trials=args.n_trials, storage_url=args.storage,
            )
            print(
                f"[DONE] {spec.name} en {time.perf_counter() - start:.1f}s",
                flush=True,
            )

    _, summary_df, _ = export_studies(
        specs, args.output_dir, storage_url=args.storage
    )

    print("\n" + "=" * 70)
    print("RESUME OPTUNA")
    print("=" * 70)
    print(summary_df[[
        "Model", "N_Trials", "COMPLETE", "PRUNED", "FAIL",
        "Best_Trial", "Best_CV_MAE",
    ]].to_string(index=False))

    if not args.no_figures:
        from src.optimization.plots import plot_all_studies

        plot_all_studies(
            specs,
            Path(args.output_dir) / "figures",
            storage_url=args.storage,
        )

    print("\n[SUCCES] Optimisation terminée.")


if __name__ == "__main__":
    main()

"""
main.py — CLI Entry Point

Online Shoppers Purchasing Intention — ML Classification Pipeline

Usage examples:
    # Run the Decision Tree model (default)
    python main.py

    # Run both models with standard scaling across 5 splits
    python main.py --model both --scaler standard --splits 5

    # Run EDA visualizations only
    python main.py --eda

    # Run feature selection only
    python main.py --feature-selection

    # Full pipeline: EDA + feature selection + both models + robust scaler
    python main.py --eda --feature-selection --model both --scaler robust

    # Logistic regression with minmax normalization
    python main.py --model logistic --scaler minmax

Run python main.py --help for the full list of options.
"""

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

import eda
import feature_selection
import preprocessing
import models


DATASET_PATH = 'dataset.csv'

FEATURE_COLS = list(range(0, 17))  # columns 0-16
TARGET_COL = [17]                  # column 17: Revenue


def parse_args():
    parser = argparse.ArgumentParser(
        description='Online Shoppers Purchasing Intention — ML Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # --- EDA ---
    parser.add_argument(
        '--eda',
        action='store_true',
        help='Run exploratory data analysis plots (class frequencies, histograms, percentile charts)'
    )
    parser.add_argument(
        '--eda-split', type=int, default=1, metavar='N',
        help='Which split (1-10) to use for class frequency plots (default: 1)'
    )

    # --- Feature selection ---
    parser.add_argument(
        '--feature-selection',
        action='store_true',
        dest='feature_selection',
        help='Run Point-Biserial correlation and Chi-Squared feature selection tests'
    )

    # --- Model ---
    parser.add_argument(
        '--model',
        choices=['logistic', 'decision_tree', 'both'],
        default='decision_tree',
        help='Which classifier to train and evaluate (default: decision_tree)'
    )
    parser.add_argument(
        '--max-depth', type=int, default=6, metavar='D',
        help='Maximum depth for the Decision Tree (default: 6)'
    )
    parser.add_argument(
        '--splits', type=int, default=10, metavar='N',
        help='Number of train/test splits to evaluate (1-10, default: 10)'
    )

    # --- Preprocessing ---
    parser.add_argument(
        '--scaler',
        choices=['none', 'minmax', 'standard', 'robust'],
        default='none',
        help='Feature scaling method to apply (default: none)'
    )

    # --- Skip model training ---
    parser.add_argument(
        '--no-model',
        action='store_true',
        help='Skip model training entirely (useful when only running EDA or feature selection)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading dataset...")
    fulldata = pd.read_csv(DATASET_PATH)
    data = pd.read_csv(DATASET_PATH, usecols=FEATURE_COLS)
    target = pd.read_csv(DATASET_PATH, usecols=TARGET_COL)

    # ── EDA ──────────────────────────────────────────────────────────────────
    if args.eda:
        print("\n[EDA] Running exploratory data analysis...")

        # Use one raw split (before encoding) for class frequency plots
        seed = args.eda_split
        if not (1 <= seed <= 10):
            print("  Warning: --eda-split must be between 1 and 10. Using split 1.")
            seed = 1

        X_tr, X_te, y_tr, y_te = train_test_split(
            data, target, test_size=0.2, random_state=seed
        )
        print(f"\n  [1/3] Class frequency plots (split {seed})...")
        eda.plot_class_frequencies(X_tr, X_te, y_tr, y_te, show_target=False)
        eda.plot_class_frequencies(X_tr, X_te, y_tr, y_te, show_target=True)

        print("\n  [2/3] Histograms (full dataset)...")
        eda.plot_histograms(fulldata)

        print("\n  [3/3] Percentile distribution charts (full dataset)...")
        eda.plot_percentile_distributions(fulldata)

    # ── Feature Selection ─────────────────────────────────────────────────────
    if args.feature_selection:
        print("\n[Feature Selection] Running statistical tests on full dataset...")

        print("\n  Point-Biserial Correlation (numeric features vs Revenue):")
        significant_numeric = feature_selection.point_biserial_selection(fulldata)

        print("\n  Pearson Chi-Squared Test (categorical features vs Revenue):")
        significant_categorical = feature_selection.chi_squared_selection(fulldata)

        print(f"\n  Significant numeric features:      {significant_numeric}")
        print(f"  Significant categorical features:  {significant_categorical}")

    # ── Model Training ────────────────────────────────────────────────────────
    if not args.no_model:
        print("\n[Preprocessing] Encoding categorical features...")
        data_encoded, target_encoded = preprocessing.encode_labels(data, target.iloc[:, 0])

        if args.scaler != 'none':
            data_encoded = preprocessing.scale_features(data_encoded, args.scaler)

        n = max(1, min(args.splits, 10))
        print(f"\n[Splits] Generating {n} train/test split(s)...")
        split_list = models.run_splits(data_encoded, target_encoded, n_splits=n)

        if args.model in ('logistic', 'both'):
            models.run_logistic_regression(split_list)

        if args.model in ('decision_tree', 'both'):
            models.run_decision_tree(split_list, max_depth=args.max_depth)

    print("\nDone.")


if __name__ == '__main__':
    main()
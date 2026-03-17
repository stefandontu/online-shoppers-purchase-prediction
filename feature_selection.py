"""
feature_selection.py — Statistical Feature Selection

Uses Point-Biserial correlation (for numeric features) and Pearson
Chi-Squared tests (for categorical features) to identify features
that are statistically significantly correlated with the target variable.

Only features with p-value <= 0.05 are considered significant.
"""

import scipy as sc
import pandas as pd
import matplotlib.pyplot as plt


def point_biserial_selection(data: pd.DataFrame):
    """
    Compute Point-Biserial correlation between each numeric feature and
    the binary target 'Revenue'. Plots a bar chart of statistically
    significant correlations (p-value <= 0.05).

    Returns a list of significant numeric feature names.
    """
    numeric_features = [
        'Administrative', 'Administrative_Duration',
        'Informational', 'Informational_Duration',
        'ProductRelated', 'ProductRelated_Duration',
        'BounceRates', 'ExitRates', 'PageValues',
    ]

    significant_features = []
    statistics = []

    for feature in numeric_features:
        result = sc.stats.pointbiserialr(data['Revenue'], data[feature])
        print(f"  {feature}: r={result.statistic:.4f}, p={result.pvalue:.4f}", end='')
        if result.pvalue <= 0.05:
            significant_features.append(feature)
            statistics.append(result.statistic)
            print(" ✓ significant")
        else:
            print(" ✗ not significant")

    plt.bar(significant_features, statistics)
    for i, (feat, stat) in enumerate(zip(significant_features, statistics)):
        plt.text(i, stat, f'{stat:.3f}', ha='center', va='bottom', fontsize=8)
    plt.title('Point-Biserial Correlation with Revenue (p ≤ 0.05)')
    plt.xlabel('Feature')
    plt.ylabel('Correlation coefficient')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.show()

    return significant_features


def chi_squared_selection(data: pd.DataFrame):
    """
    Compute Pearson Chi-Squared test between each categorical feature and
    the binary target 'Revenue'. Plots a bar chart of statistically
    significant associations (p-value <= 0.05).

    Returns a list of significant categorical feature names.
    """
    categorical_features = [
        'SpecialDay', 'Month', 'OperatingSystems',
        'Browser', 'Region', 'TrafficType',
        'VisitorType', 'Weekend',
    ]

    significant_features = []
    statistics = []

    for feature in categorical_features:
        contingency_table = pd.crosstab(data[feature], data['Revenue'], margins=True)
        result = sc.stats.chi2_contingency(contingency_table)
        print(f"  {feature}: chi2={result.statistic:.4f}, p={result.pvalue:.4f}", end='')
        if result.pvalue <= 0.05:
            significant_features.append(feature)
            statistics.append(result.statistic)
            print(" ✓ significant")
        else:
            print(" ✗ not significant")

    plt.bar(significant_features, statistics)
    for i, (feat, stat) in enumerate(zip(significant_features, statistics)):
        plt.text(i, stat, f'{stat:.1f}', ha='center', va='bottom', fontsize=8)
    plt.title('Chi-Squared Statistic vs Revenue (p ≤ 0.05)')
    plt.xlabel('Feature')
    plt.ylabel('Chi-squared statistic')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.show()

    return significant_features

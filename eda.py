"""
eda.py — Exploratory Data Analysis

Functions to visualize feature distributions and class frequencies
across training and test splits.
"""

import pandas as pd
import matplotlib.pyplot as plt


def plot_class_frequencies(train_data: pd.DataFrame, test_data: pd.DataFrame,
                           result_train: pd.DataFrame, result_test: pd.DataFrame,
                           show_target: bool = False):
    """
    Plot class frequency bar charts for each categorical feature,
    comparing training and test sets.

    If show_target=True, plots only the target variable (Revenue) distribution.
    """
    if not show_target:
        features = {
            'SpecialDay': ('SpecialDay', train_data, test_data),
            'Month': ('Month', train_data, test_data),
            'OperatingSystems': ('OperatingSystems', train_data, test_data),
            'Browser': ('Browser', train_data, test_data),
            'Region': ('Region', train_data, test_data),
            'TrafficType': ('TrafficType', train_data, test_data),
            'VisitorType': ('VisitorType', train_data, test_data),
            'Weekend': ('Weekend', train_data, test_data),
        }
        for col, (label, tr, te) in features.items():
            df = pd.DataFrame({
                'Training Set': tr[col].value_counts(),
                'Test Set': te[col].value_counts()
            })
            df.plot.bar(title=f'Class Frequency — {label}')
            plt.xlabel(label)
            plt.ylabel('Count')
            plt.tight_layout()
        plt.show()
    else:
        graph = pd.DataFrame({
            'Training Set': result_train.iloc[:, 0].value_counts(),
            'Test Set': result_test.iloc[:, 0].value_counts()
        })
        graph.plot.bar(title='Class Frequency — Revenue (Target)')
        plt.xlabel('Revenue')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()


def plot_percentile_distributions(data: pd.DataFrame):
    """
    Plot decile-wise (10-bucket) distribution of each numeric feature
    as bar charts.
    """
    numeric_cols = {
        'Administrative': 'Number of administrative page visits (deciles)',
        'Administrative_Duration': 'Time spent on administrative pages (deciles)',
        'Informational': 'Number of informational page visits (deciles)',
        'Informational_Duration': 'Time spent on informational pages (deciles)',
        'ProductRelated': 'Number of product-related page visits (deciles)',
        'ProductRelated_Duration': 'Time spent on product-related pages (deciles)',
        'ExitRates': 'Exit rates (deciles)',
        'BounceRates': 'Bounce rates (deciles)',
        'PageValues': 'Page values (deciles)',
    }

    for col, title in numeric_cols.items():
        values = data[col].to_list()
        v_min, v_max = min(values), max(values)
        v_range = v_max - v_min
        counts = []
        for i in range(1, 11):
            lower = v_min + ((i - 1) / 10) * v_range
            upper = v_min + (i / 10) * v_range
            counts.append(sum(lower <= x <= upper for x in values))

        plt.bar(range(1, 11), counts)
        plt.title(title)
        plt.xlabel('Decile')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()


def plot_histograms(data: pd.DataFrame):
    """
    Plot histograms and bar charts for all features in the full dataset.
    """
    data['SpecialDay'].plot.hist(bins=5, title='SpecialDay')
    plt.xlabel('SpecialDay')
    plt.tight_layout()
    plt.show()

    month_counts = data['Month'].value_counts()
    plt.bar(month_counts.index, month_counts.values)
    plt.title('Month')
    plt.xlabel('Month')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    data['OperatingSystems'].plot.hist(bins=8, title='OperatingSystems')
    plt.xlabel('OperatingSystems')
    plt.tight_layout()
    plt.show()

    data['Browser'].plot.hist(bins=13, title='Browser')
    plt.xlabel('Browser')
    plt.tight_layout()
    plt.show()

    data['Region'].plot.hist(bins=9, title='Region')
    plt.xlabel('Region')
    plt.tight_layout()
    plt.show()

    data['TrafficType'].plot.hist(bins=20, title='TrafficType')
    plt.xlabel('TrafficType')
    plt.tight_layout()
    plt.show()

    vt_counts = data['VisitorType'].value_counts()
    plt.bar(vt_counts.index, vt_counts.values)
    plt.title('VisitorType')
    plt.xlabel('VisitorType')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    wk_counts = data['Weekend'].value_counts()
    plt.bar(wk_counts.index, wk_counts.values)
    plt.title('Weekend')
    plt.xlabel('Weekend')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    rev_counts = data['Revenue'].value_counts()
    plt.bar(rev_counts.index, rev_counts.values)
    plt.title('Revenue (Target)')
    plt.xlabel('Revenue')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

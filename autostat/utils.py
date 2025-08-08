import pandas as pd
import numpy as np
from scipy import stats

NUMERIC_KINDS = (np.number,)

def infer_column_type(series: pd.Series, categorical_threshold=0.05):
    """
    Return 'numeric' or 'categorical' or 'ordinal' (simple heuristic).
    categorical_threshold: if unique / len < threshold -> categorical
    """
    if pd.api.types.is_numeric_dtype(series):
        unique_ratio = series.nunique(dropna=True) / max(1, len(series))
        if unique_ratio < categorical_threshold:
            return "categorical"
        return "numeric"
    else:
        return "categorical"

def check_normality(series: pd.Series, alpha=0.05):
    """Shapiro-Wilk normality test (requires n between 3 and 5000). Falls back to D'Agostino if needed."""
    try:
        clean = series.dropna()
        if len(clean) < 3:
            return False, None
        if len(clean) <= 5000:
            stat, p = stats.shapiro(clean)
            return p > alpha, p
        else:
            stat, p = stats.normaltest(clean)
            return p > alpha, p
    except Exception:
        return False, None

def check_equal_variance(*groups, alpha=0.05):
    """Levene test for homogeneity of variances."""
    groups_clean = [g.dropna() for g in groups]
    try:
        stat, p = stats.levene(*groups_clean)
        return p > alpha, p
    except Exception:
        return False, None

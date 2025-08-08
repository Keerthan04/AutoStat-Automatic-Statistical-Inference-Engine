import numpy as np
import pandas as pd
from scipy import stats
import pingouin as pg
from statsmodels.stats.weightstats import ttest_ind as ttest_welch
from typing import Tuple, Dict, Any
from .utils import infer_column_type, check_normality, check_equal_variance

def choose_test(x: pd.Series, y: pd.Series, paired=False):
    """
    Heuristic decision tree for which test to choose.
    Returns a string test_key.
    """
    tx = infer_column_type(x)
    ty = infer_column_type(y)

    # numeric vs numeric -> correlation or regression
    if tx == "numeric" and ty == "numeric":
        # use Pearson if both approx normal else Spearman
        nx, _ = check_normality(x)
        ny, _ = check_normality(y)
        return "pearson" if nx and ny else "spearman"

    # numeric dependent vs categorical independent -> compare groups
    if tx == "numeric" and ty == "categorical":
        # two groups? more groups?
        groups = y.dropna().unique()
        if len(groups) == 2:
            # choose t-test (Welch if unequal var) or Mann-Whitney if non-normal
            grp1 = x[y == groups[0]]
            grp2 = x[y == groups[1]]
            normal1, p1 = check_normality(grp1)
            normal2, p2 = check_normality(grp2)
            equal_var, pv = check_equal_variance(grp1, grp2)
            if normal1 and normal2:
                return "t_test" if equal_var else "welch"
            else:
                return "mannwhitney"
        else:
            # 3+ groups: ANOVA if normal else Kruskal-Wallis
            all_groups = [x[y == g] for g in groups]
            normals = [check_normality(g)[0] for g in all_groups]
            if all(normals):
                return "anova"
            else:
                return "kruskal"
    # categorical vs categorical -> chi-square or fisher
    if tx == "categorical" and ty == "categorical":
        ct = pd.crosstab(x, y)
        # use Fisher for small tables
        if ct.size <= 4:
            return "fisher"
        return "chi2"

    # fallback
    return "unknown"

def run_test(x: pd.Series, y: pd.Series, test_key: str, paired=False) -> Dict[str, Any]:
    """
    Run the chosen test and return a results dict containing:
    - test_name, statistic, p_value, effect_size, ci_low, ci_high (where applicable), interpretation
    """
    res = {"test": test_key, "statistic": None, "p_value": None, "effect_size": None, "ci": (None, None)}
    x_clean = x.dropna()
    y_clean = y.dropna()

    if test_key in ("pearson", "spearman"):
        fn = stats.pearsonr if test_key == "pearson" else stats.spearmanr
        stat, p = fn(x_clean, y_clean)
        res.update({"statistic": float(stat), "p_value": float(p)})
        # effect size = correlation
        res["effect_size"] = float(stat)
        return res

    if test_key == "t_test":
        # independent t-test (equal var assumed)
        stat, p = stats.ttest_ind(x_clean, y_clean, equal_var=True, nan_policy="omit")
        res.update({"statistic": float(stat), "p_value": float(p)})
        res["effect_size"] = cohen_d(x_clean, y_clean)
        return res

    if test_key == "welch":
        stat, p = stats.ttest_ind(x_clean, y_clean, equal_var=False, nan_policy="omit")
        res.update({"statistic": float(stat), "p_value": float(p)})
        res["effect_size"] = cohen_d(x_clean, y_clean)
        return res

    if test_key == "mannwhitney":
        stat, p = stats.mannwhitneyu(x_clean, y_clean, alternative="two-sided")
        res.update({"statistic": float(stat), "p_value": float(p)})
        res["effect_size"] = rank_biserial(x_clean, y_clean)
        return res

    if test_key == "anova":
        groups = [x[y == g] for g in y.dropna().unique()]
        stat, p = stats.f_oneway(*groups)
        res.update({"statistic": float(stat), "p_value": float(p)})
        # effect size: eta squared via pingouin
        try:
            pg_res = pg.anova(dv=x.name, between=y.name, data=pd.concat([x, y], axis=1))
            res["effect_size"] = float(pg_res["np2"][0])  # partial eta2
        except Exception:
            res["effect_size"] = None
        return res

    if test_key == "kruskal":
        groups = [x[y == g] for g in y.dropna().unique()]
        stat, p = stats.kruskal(*groups)
        res.update({"statistic": float(stat), "p_value": float(p)})
        return res

    if test_key == "chi2":
        ct = pd.crosstab(x, y)
        stat, p, dof, expected = stats.chi2_contingency(ct)
        res.update({"statistic": float(stat), "p_value": float(p)})
        res["effect_size"] = cramers_v(ct)
        return res

    if test_key == "fisher":
        from scipy.stats import fisher_exact
        ct = pd.crosstab(x, y)
        # fisher_exact requires 2x2
        if ct.shape == (2,2):
            stat, p = fisher_exact(ct)
            res.update({"statistic": float(stat), "p_value": float(p)})
            res["effect_size"] = cramers_v(ct)
            return res
        else:
            res.update({"statistic": None, "p_value": None})
            return res

    return res

def cohen_d(a, b):
    """Cohen's d for independent samples"""
    a = np.array(a.dropna())
    b = np.array(b.dropna())
    na, nb = len(a), len(b)
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    s = np.sqrt(((na - 1) * sa**2 + (nb - 1) * sb**2) / (na + nb - 2))
    if s == 0:
        return 0.0
    d = (a.mean() - b.mean()) / s
    return float(d)

def rank_biserial(a, b):
    """A quick rank-biserial effect size for Mann-Whitney"""
    try:
        res = pg.compute_effsize(a, b, eftype="rbc")
        return float(res)
    except Exception:
        return None

def cramers_v(ct):
    """Cramer's V effect size for contingency table"""
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(k-1, r-1)))))


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import io
import base64

def plot_boxplot(data: pd.DataFrame, numeric_col: str, group_col: str):
    fig, ax = plt.subplots()
    sns.boxplot(x=group_col, y=numeric_col, data=data, ax=ax)
    ax.set_title(f"Boxplot of {numeric_col} by {group_col}")
    return fig

def plot_hist(data: pd.Series):
    fig, ax = plt.subplots()
    sns.histplot(data.dropna(), kde=True, ax=ax)
    ax.set_title(f"Histogram of {data.name}")
    return fig

def plot_scatter(x, y):
    fig, ax = plt.subplots()
    sns.scatterplot(x=x, y=y, ax=ax)
    ax.set_title(f"Scatter: {x.name} vs {y.name}")
    return fig

def plot_contingency_heatmap(x, y):
    ct = pd.crosstab(x, y)
    fig, ax = plt.subplots()
    sns.heatmap(ct, annot=True, fmt="d", ax=ax, cmap="Blues")
    ax.set_title("Contingency Table")
    return fig

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return buf

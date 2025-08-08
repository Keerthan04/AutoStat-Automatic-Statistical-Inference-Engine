# AutoStat — Automatic Statistical Inference Engine

## Description

AutoStat is an automatic statistical inference engine built with Python and Streamlit. It automatically selects and performs appropriate statistical tests (t-tests, ANOVA, Chi-square, etc.) based on uploaded data, calculates effect sizes, generates visualizations (boxplots, histograms, scatter plots), and provides quick HTML export of results. The tool is designed to streamline statistical analysis by automatically choosing the right test for your data without requiring deep statistical knowledge.

## Quick start
1. Create a Python virtualenv (recommended).
2. `pip install -r requirements.txt`
3. `streamlit run app.py`
4. Upload `data/sample.csv` and pick two columns.

## Features
- Auto test selection (t-test, Welch, Mann-Whitney, ANOVA, Chi-square, Fisher etc.)
- Effect sizes: Cohen's d, Cramer's V, rank-biserial
- Plots: boxplot, histogram, scatter, contingency heatmap
- Quick HTML export

## Next steps / Improvements
- Better UI (React + Shadcn UI)
- Add PDF export, report templating
- Add automated suggestions & Bayesian tests

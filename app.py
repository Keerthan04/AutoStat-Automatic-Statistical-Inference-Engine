import streamlit as st
import pandas as pd
from autostat.utils import infer_column_type, check_normality
from autostat.stats_core import choose_test, run_test
from autostat import viz

st.set_page_config(page_title="AutoStat — Automatic Statistical Inference", layout="wide")

st.title("AutoStat — Automatic Statistical Inference Engine")
st.markdown("Upload a dataset, pick two columns (or let the app auto-suggest) and get a full statistical summary with interpretation.")

uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
if uploaded is not None:
    try:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        st.stop()

    st.sidebar.header("Data preview & settings")
    st.sidebar.write(df.head(5))
    if st.sidebar.checkbox("Show data types"):
        st.sidebar.write(df.dtypes)

    all_cols = df.columns.tolist()
    col1 = st.selectbox("Primary column (X) — numeric or categorical", options=all_cols, index=0)
    col2 = st.selectbox("Secondary column (Y) — numeric or categorical", options=all_cols, index=1)

    x = df[col1]
    y = df[col2]

    st.write("## Inferred column types")
    t1 = infer_column_type(x)
    t2 = infer_column_type(y)
    st.write(f"- **{col1}**: {t1}")
    st.write(f"- **{col2}**: {t2}")

    key_manual = st.selectbox("Analysis goal (auto-chosen recommended)", options=["Auto", "Compare groups", "Correlation/Association"], index=0)

    if key_manual == "Auto":
        test_key = choose_test(x, y)
    elif key_manual == "Compare groups":
        test_key = choose_test(x, y)  # still choose appropriate compare-test
    else:
        test_key = choose_test(x, y)

    st.write(f"**Selected test:** `{test_key}`")

    if st.button("Run analysis"):
        with st.spinner("Running statistical tests..."):
            results = run_test(x, y, test_key)
        st.success("Done")

        st.write("### Results")
        st.write(f"- **Test:** {results.get('test')}")
        st.write(f"- **Statistic:** {results.get('statistic')}")
        st.write(f"- **p-value:** {results.get('p_value')}")
        st.write(f"- **Effect size:** {results.get('effect_size')}")
        ci = results.get("ci", (None, None))
        if ci[0] is not None:
            st.write(f"- **95% CI:** {ci}")

        # Natural language interpretation
        pv = results.get("p_value")
        if pv is not None:
            alpha = 0.05
            if pv < alpha:
                st.success(f"Result is statistically significant at α={alpha} (p={pv:.4f}).")
            else:
                st.info(f"No statistically significant result at α={alpha} (p={pv:.4f}).")
        else:
            st.warning("p-value not available for this test.")

        st.write("### Plots")
        # choose plots based on type
        if infer_column_type(x) == "numeric" and infer_column_type(y) == "categorical":
            fig = viz.plot_boxplot(pd.concat([x, y], axis=1).rename(columns={x.name: x.name, y.name: y.name}),
                                   numeric_col=x.name, group_col=y.name)
            st.pyplot(fig)
            st.pyplot(viz.plot_hist(x))
        elif infer_column_type(x) == "numeric" and infer_column_type(y) == "numeric":
            st.pyplot(viz.plot_scatter(x, y))
            st.pyplot(viz.plot_hist(x))
            st.pyplot(viz.plot_hist(y))
        elif infer_column_type(x) == "categorical" and infer_column_type(y) == "categorical":
            st.pyplot(viz.plot_contingency_heatmap(x, y))
        else:
            st.write("No auto-plot available for this combination.")

        st.markdown("---")
        st.write("### Export")
        st.write("Download a quick HTML summary (basic):")
        html = f"""
        <html><body>
        <h2>AutoStat Report</h2>
        <p><b>Columns:</b> {x.name} vs {y.name}</p>
        <p><b>Test:</b> {results.get('test')}</p>
        <p><b>Statistic:</b> {results.get('statistic')}</p>
        <p><b>p-value:</b> {results.get('p_value')}</p>
        <p><b>Effect size:</b> {results.get('effect_size')}</p>
        </body></html>
        """
        st.download_button("Download HTML summary", data=html, file_name="autostat_report.html", mime="text/html")

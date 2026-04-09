import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import io

st.set_page_config(
    page_title="Auto EDA Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
    <style>
    .main { background-color: #f8fafc; }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        text-align: center;
    }
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1a56a0;
        border-bottom: 2px solid #1a56a0;
        padding-bottom: 6px;
        margin-bottom: 16px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📊 Automated EDA Dashboard")
st.markdown("Upload any CSV file and get instant exploratory data analysis — charts, statistics and insights in seconds.")
st.markdown("---")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    missing_total = df.isnull().sum().sum()
    missing_pct = round((missing_total / df.size) * 100, 2)
    duplicates = df.duplicated().sum()

    # ── DATASET OVERVIEW ──
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Numeric", len(numeric_cols))
    col4.metric("Categorical", len(categorical_cols))
    col5.metric("Missing Values", f"{missing_pct}%")

    st.markdown("---")

    # ── DATA PREVIEW ──
    with st.expander("Preview Data (first 50 rows)", expanded=False):
        st.dataframe(df.head(50), width='stretch')

    # ── MISSING VALUES & DUPLICATES ──
    st.markdown('<div class="section-header">Data Quality</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ["Column", "Missing Count"]
        missing_df["Missing %"] = round((missing_df["Missing Count"] / len(df)) * 100, 2)
        missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
        if len(missing_df) > 0:
            st.write("**Columns with missing values**")
            st.dataframe(missing_df, width='stretch', hide_index=True)
        else:
            st.success("No missing values found.")

    with col_b:
        st.write("**Data quality summary**")
        quality_data = {
            "Check": ["Total rows", "Duplicate rows", "Missing cells", "Complete rows"],
            "Value": [
                f"{len(df):,}",
                f"{duplicates:,} ({round(duplicates/len(df)*100,1)}%)",
                f"{missing_total:,} ({missing_pct}%)",
                f"{len(df.dropna()):,} ({round(len(df.dropna())/len(df)*100,1)}%)"
            ]
        }
        st.dataframe(pd.DataFrame(quality_data), width='stretch', hide_index=True)

    st.markdown("---")

    # ── STATISTICAL SUMMARY ──
    if len(numeric_cols) > 0:
        st.markdown('<div class="section-header">Statistical Summary</div>', unsafe_allow_html=True)
        desc = df[numeric_cols].describe().T.round(3)
        desc["skewness"] = df[numeric_cols].skew().round(3)
        st.dataframe(desc, width='stretch')
        st.markdown("---")

    # ── DISTRIBUTION CHARTS ──
    if len(numeric_cols) > 0:
        st.markdown('<div class="section-header">Numeric Distributions</div>', unsafe_allow_html=True)
        cols_to_plot = numeric_cols[:6]
        n_cols = min(3, len(cols_to_plot))
        n_rows = (len(cols_to_plot) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]

        for i, col in enumerate(cols_to_plot):
            axes[i].hist(df[col].dropna(), bins=30, color="#1a56a0", alpha=0.8, edgecolor="white")
            axes[i].set_title(col, fontsize=12, fontweight="bold")
            axes[i].set_xlabel("")
            axes[i].spines["top"].set_visible(False)
            axes[i].spines["right"].set_visible(False)

        for j in range(len(cols_to_plot), len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown("---")

    # ── CORRELATION HEATMAP ──
    if len(numeric_cols) >= 2:
        st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
        corr_cols = numeric_cols[:12]
        corr = df[corr_cols].corr()

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax2, linewidths=0.5,
            cbar_kws={"shrink": 0.8}
        )
        ax2.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()
        st.markdown("---")

    # ── CATEGORICAL CHARTS ──
    if len(categorical_cols) > 0:
        st.markdown('<div class="section-header">Categorical Distributions</div>', unsafe_allow_html=True)
        cat_cols_plot = [c for c in categorical_cols if df[c].nunique() <= 20][:4]

        if cat_cols_plot:
            cols_grid = st.columns(min(2, len(cat_cols_plot)))
            for i, col in enumerate(cat_cols_plot):
                with cols_grid[i % 2]:
                    val_counts = df[col].value_counts().head(10).reset_index()
                    val_counts.columns = [col, "Count"]
                    fig3 = px.bar(
                        val_counts, x=col, y="Count",
                        title=f"Distribution of {col}",
                        color="Count",
                        color_continuous_scale="Blues",
                        template="plotly_white"
                    )
                    fig3.update_layout(showlegend=False, coloraxis_showscale=False, height=350)
                    st.plotly_chart(fig3, width='stretch')
        st.markdown("---")

    # ── OUTLIER DETECTION ──
    if len(numeric_cols) > 0:
        st.markdown('<div class="section-header">Outlier Detection (IQR Method)</div>', unsafe_allow_html=True)
        outlier_data = []
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)][col]
            outlier_data.append({
                "Column": col,
                "Outliers": len(outliers),
                "Outlier %": round(len(outliers) / len(df) * 100, 2),
                "Lower Bound": round(Q1 - 1.5 * IQR, 3),
                "Upper Bound": round(Q3 + 1.5 * IQR, 3)
            })
        outlier_df = pd.DataFrame(outlier_data).sort_values("Outliers", ascending=False)
        st.dataframe(outlier_df, width='stretch', hide_index=True)
        st.markdown("---")

    # ── AUTO INSIGHTS ──
    st.markdown('<div class="section-header">Auto Insights</div>', unsafe_allow_html=True)
    insights = []

    if missing_pct > 5:
        insights.append(f"**High missing data:** {missing_pct}% of cells are missing. Consider imputation or dropping sparse columns.")
    elif missing_pct > 0:
        insights.append(f"**Low missing data:** Only {missing_pct}% missing — dataset is fairly complete.")
    else:
        insights.append("**No missing values** — dataset is complete.")

    if duplicates > 0:
        insights.append(f"**Duplicate rows detected:** {duplicates} duplicate rows ({round(duplicates/len(df)*100,1)}%) — consider removing before modelling.")

    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr().abs()
        corr_matrix_vals = corr_matrix.to_numpy().copy()
        np.fill_diagonal(corr_matrix_vals, 0)
        max_corr = corr_matrix_vals.max()
        if max_corr > 0.85:
            idx = np.unravel_index(corr_matrix_vals.argmax(), corr_matrix_vals.shape)
            pair = (numeric_cols[idx[0]], numeric_cols[idx[1]])
            insights.append(f"**High multicollinearity:** '{pair[0]}' and '{pair[1]}' have a correlation of {round(max_corr, 2)} — may cause issues in linear models.")
        elif max_corr > 0.6:
            idx = np.unravel_index(corr_matrix_vals.argmax(), corr_matrix_vals.shape)
            pair = (numeric_cols[idx[0]], numeric_cols[idx[1]])
            insights.append(f"**Moderate correlation:** '{pair[0]}' and '{pair[1]}' show a correlation of {round(max_corr, 2)}.")
    for col in numeric_cols:
        skew = df[col].skew()
        if abs(skew) > 2:
            insights.append(f"**Highly skewed:** '{col}' has skewness of {round(skew, 2)} — consider log transformation before modelling.")
            break

    for insight in insights:
        st.markdown(f"- {insight}")

    st.markdown("---")

    # ── DOWNLOAD REPORT ──
    st.markdown('<div class="section-header">Download Summary Report</div>', unsafe_allow_html=True)
    report_lines = [
        "AUTO EDA REPORT",
        "=" * 50,
        f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns",
        f"Numeric columns: {len(numeric_cols)}",
        f"Categorical columns: {len(categorical_cols)}",
        f"Missing values: {missing_pct}%",
        f"Duplicate rows: {duplicates}",
        "",
        "STATISTICAL SUMMARY",
        "=" * 50,
    ]
    if len(numeric_cols) > 0:
        report_lines.append(df[numeric_cols].describe().to_string())

    report_lines += ["", "AUTO INSIGHTS", "=" * 50]
    for ins in insights:
        clean = ins.replace("**", "")
        report_lines.append(f"- {clean}")

    report_text = "\n".join(report_lines)
    st.download_button(
        label="Download Report as .txt",
        data=report_text,
        file_name="eda_report.txt",
        mime="text/plain"
    )

else:
    st.info("Upload a CSV file above to get started. Try the IBM Telco churn dataset or any dataset you have.")

    st.markdown("---")
    st.markdown("**Built by Ahmed Asef Daiyan** — MSc ML/AI, Ulster University")
    st.markdown("Freelance data analysis and ML services on [Upwork](https://www.upwork.com/freelancers/~010cff33f13e86388b) and [Fiverr](https://www.fiverr.com/asefda007)")
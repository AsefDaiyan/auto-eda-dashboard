# Automated EDA Dashboard

A Streamlit web app that takes any CSV file and instantly runs a full exploratory data analysis on it. No code required, no setup, just upload and explore.

**Live demo:** [auto-eda-dashboard-by-asef.streamlit.app](https://auto-eda-dashboard-by-asef.streamlit.app)

---

## What it does

Upload any CSV file and within seconds you get a complete picture of your data. The app handles everything from a clean 4-column Iris dataset to a messy 10,000-row financial spreadsheet with missing values and outliers.

Here is what runs automatically the moment you upload a file:

**Dataset overview** — row and column counts, numeric vs categorical breakdown, and missing value percentage at a glance.

**Data quality report** — a full table of which columns have missing values and how many, alongside duplicate row detection. No surprises when you get to modelling.

**Statistical summary** — mean, standard deviation, quartiles, min, max and skewness for every numeric column in one table. Skewness is included because it matters for model choice and is almost always missing from basic EDA tools.

**Numeric distributions** — histogram for each numeric column so you can immediately see whether a column is normally distributed, right-skewed, bimodal, or something else entirely.

**Correlation heatmap** — a lower-triangle heatmap of feature correlations. Multicollinearity between features is flagged automatically in the insights section if detected.

**Categorical distributions** — bar charts for each categorical column with 20 or fewer unique values. Columns with hundreds of unique values are skipped automatically to keep the output clean.

**Outlier detection** — IQR-based outlier analysis for every numeric column, showing the count, percentage, and boundary values. Useful before deciding whether to cap, transform or remove extreme values.

**Auto insights** — a written summary at the bottom that flags the most important things found in the data: high missing values, duplicate rows, multicollinearity, and heavily skewed features. Each insight explains what it means and suggests a next step.

**Download report** — a plain text summary of the full analysis that you can save and share.

---

## Tested dataset types

The app has been tested and verified against 13 different dataset types including all-numeric datasets, all-categorical datasets, datasets with extreme missing values, high-dimensional datasets with 30 features, large datasets with 10,000 rows, datasets with extreme outliers, zero-variance columns, negative financial values, and small datasets with as few as 15 rows. It handles all of them without errors.

---

## Running locally

Clone the repo and install the dependencies:

```bash
git clone https://github.com/AsefDaiyan/auto-eda-dashboard.git
cd auto-eda-dashboard
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # macOS and Linux
pip install -r requirements.txt
streamlit run app.py
```

Open your browser at `http://localhost:8501` and upload any CSV file to get started.

---

## Tech stack

Python, Streamlit, Pandas, NumPy, Matplotlib, Seaborn, Plotly

---

## About

Built by Ahmed Asef Daiyan, MSc Computer Science (ML/AI) at Ulster University.

Available for freelance data analysis and machine learning projects on [Upwork](https://www.upwork.com/freelancers/~010cff33f13e86388b) and [Fiverr](https://www.fiverr.com/asefda007).

Other projects: [github.com/AsefDaiyan](https://github.com/AsefDaiyan) and [huggingface.co/asefDaiyan](https://huggingface.co/asefDaiyan)

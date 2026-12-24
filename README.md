# Data Analysis Studio

**An interactive, modular Python-based platform for data analysis, visualization, statistical analysis, and basic machine learning.**

Data Analysis Studio brings essential data analysis workflows together in one Streamlit application. Import datasets, explore their structure, clean data, create interactive visualizations, perform statistical analysis, train basic machine learning models, and export your results.

## Features

### 1. Data Import
- Import CSV, Excel, JSON, and Parquet files.
- Validate supported file formats.
- Manage datasets within the application session.
- Maximum upload size: 200 MB.

### 2. Data Exploration
- Dataset overview and preview.
- Column information and data types.
- Descriptive statistics.
- Missing-value analysis.
- Duplicate-row analysis.
- Unique-value counts.

### 3. Data Cleaning
- Handle missing values using drop, mean, median, mode, or constant strategies.
- Remove duplicate rows.
- Rename and drop columns.
- Convert column data types.
- Detect and handle outliers using IQR-based removal or capping.
- Preview changes before confirming them.

### 4. Data Visualization
Create interactive Plotly visualizations:
- Histograms.
- Box plots.
- Bar charts.
- Line charts.
- Scatter plots.
- Correlation heatmaps.

### 5. Statistical Analysis
- Correlation analysis.
- Hypothesis testing.
- Distribution analysis.
- Confidence intervals.

### 6. Basic Machine Learning
- Regression using Linear Regression.
- Classification using Logistic Regression.
- Train/test splitting.
- Model evaluation.
- Prediction interface.

### 7. Reporting & Export
- Dataset summary.
- Export datasets as CSV, Excel, JSON, and Parquet.
- Export interactive charts as HTML.
- Generate and download Markdown analysis reports.

## Technology Stack

| Area | Technologies |
|---|---|
| Application | Python, Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Statistical Analysis | SciPy, Statsmodels |
| Machine Learning | Scikit-learn |
| File Handling | OpenPyXL, PyArrow |
| Testing | Pytest |
| Code Quality | Ruff |

## Project Structure

```text
data-analysis-studio/
├── app.py
├── pages/
│   ├── 1_Data_Import.py
│   ├── 2_Data_Exploration.py
│   ├── 3_Data_Cleaning.py
│   ├── 4_Data_Visualization.py
│   ├── 5_Statistical_Analysis.py
│   ├── 6_Machine_Learning.py
│   └── 7_Reporting_&_Export.py
├── src/
│   ├── core/
│   ├── data/
│   ├── analysis/
│   ├── cleaning/
│   ├── visualization/
│   ├── statistics/
│   ├── ml/
│   └── reporting/
├── tests/
├── docs/
│   └── ROADMAP.md
├── requirements.txt
├── pytest.ini
└── README.md
```

## Installation

### Prerequisites
- Python 3.13 or compatible Python version.
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/Yash-et/data-analysis-studio.git
cd data-analysis-studio
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default browser.

## Running Tests

Run the complete test suite:

```bash
pytest -v
```

Run code-quality checks:

```bash
ruff check .
```

## Development Roadmap

| Version | Focus |
|---|---|
| v1.0 | Balanced Data Analysis Studio |
| v2.0 | Advanced exploratory data analysis and automated profiling |
| v3.0 | Advanced statistical modeling, feature engineering, and machine learning |

See [docs/ROADMAP.md](docs/ROADMAP.md) for milestone details.

## Project Status

**Version:** 1.0.0  
**Status:** Final integration and release preparation.

## Repository

[GitHub - Yash-et/data-analysis-studio](https://github.com/Yash-et/data-analysis-studio)
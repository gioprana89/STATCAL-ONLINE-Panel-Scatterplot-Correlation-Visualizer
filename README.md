# STATCAL ONLINE - Panel Scatterplot Correlation Visualizer

A Python Streamlit application for creating publication-ready multi-panel scatterplots from panel datasets.

## Features

- Upload Excel files (`.xlsx`, `.xls`)
- Training data link to Google Drive
- Select one dependent variable and multiple independent variables
- Filter observations by categorical variables such as `Year`, `Company`, `Source Code`, or `Sector`
- Create multi-panel scatterplots where each panel represents one independent variable against the dependent variable
- Customize point marker, size, transparency, edge color, background theme, and category colors
- Optionally display company names or other labels on scatterplot points
- Add linear trendlines
- Calculate Pearson or Spearman correlations with p-values and significance decisions
- Export high-resolution PNG charts at 300, 600, 900, 1200, or 1500 DPI
- Export descriptive statistics, correlation table, scatterplot data, and filtered data to Excel

## Run

```bash
pip install -r requirements.txt
python -m streamlit run main.py
```

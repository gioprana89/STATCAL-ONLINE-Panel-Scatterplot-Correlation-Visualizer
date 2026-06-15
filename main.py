import math
import re
import warnings
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="STATCAL ONLINE - Panel Scatterplot Correlation Visualizer",
    page_icon="📊",
    layout="wide",
)


# =====================================================
# CONSTANTS
# =====================================================

APP_NAME = "STATCAL ONLINE"
APP_TITLE = "Panel Scatterplot Correlation Visualizer"
APP_UPDATED = "Last updated on June 15, 2026"
WEBSITE_URL = "https://statcal.com/"
TRAINING_DATA_URL = "https://drive.google.com/drive/folders/1lg3RDAAfX7ua-zwCTktSqkd4Oa36yZ0R?usp=sharing"
LOGO_PATH = Path("logo_statcal.png")
SAMPLE_DATA_PATH = Path("data_sektor_energi.xlsx")
BRAND_COLOR = "1F4E79"

STATISTICS_COLUMNS = ["N", "Minimum", "Maximum", "Mean", "Standard Deviation"]

COLOR_PALETTES = {
    "Scopus Blue Orange": ["#1F4E79", "#E97132", "#70AD47", "#FFC000", "#7030A0", "#00A6A6", "#C00000", "#595959"],
    "Nature Publication": ["#1B7837", "#762A83", "#5AAE61", "#9970AB", "#A6DBA0", "#C2A5CF", "#00441B", "#40004B"],
    "Finance Professional": ["#0B3C49", "#3282B8", "#BBE1FA", "#F9A03F", "#D1495B", "#00798C", "#30638E", "#003D5B"],
    "Economics Journal": ["#003F5C", "#BC5090", "#FFA600", "#58508D", "#FF6361", "#2F4B7C", "#A05195", "#D45087"],
    "Black Gray Academic": ["#000000", "#404040", "#666666", "#808080", "#A6A6A6", "#BFBFBF", "#595959", "#262626"],
    "High Contrast Q1": ["#2166AC", "#B2182B", "#4D9221", "#762A83", "#D6604D", "#1B7837", "#4393C3", "#9970AB"],
}

THEMES = {
    "White Publication": {
        "figure_facecolor": "white",
        "axes_facecolor": "white",
        "text_color": "#111111",
        "grid_color": "#D9D9D9",
        "spine_color": "#222222",
    },
    "Light Gray Editorial": {
        "figure_facecolor": "#F7F7F7",
        "axes_facecolor": "#FFFFFF",
        "text_color": "#111111",
        "grid_color": "#D0D0D0",
        "spine_color": "#333333",
    },
    "Warm Ivory Journal": {
        "figure_facecolor": "#FBF7EF",
        "axes_facecolor": "#FFFDF8",
        "text_color": "#1F1F1F",
        "grid_color": "#DDD4C4",
        "spine_color": "#3A3A3A",
    },
    "Cool Blue Scientific": {
        "figure_facecolor": "#F3F7FB",
        "axes_facecolor": "#FFFFFF",
        "text_color": "#0B1F33",
        "grid_color": "#C8D6E5",
        "spine_color": "#1F4E79",
    },
    "Dark Navy Presentation": {
        "figure_facecolor": "#0B1320",
        "axes_facecolor": "#111C2E",
        "text_color": "#FFFFFF",
        "grid_color": "#3B4A5F",
        "spine_color": "#B8C7D9",
    },
}

MARKERS = {
    "Circle": "o",
    "Square": "s",
    "Triangle Up": "^",
    "Diamond": "D",
    "Pentagon": "P",
    "X": "X",
    "Triangle Down": "v",
    "Star": "*",
}


# =====================================================
# GENERAL HELPERS
# =====================================================

def safe_streamlit_image(image_path: Path, width: int = 220) -> None:
    try:
        st.image(str(image_path), width=width)
    except Exception:
        st.markdown("### STATCAL")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(col)).strip() for col in df.columns]
    df = df.dropna(how="all")

    unnamed_cols = [col for col in df.columns if str(col).lower().startswith("unnamed")]
    for col in unnamed_cols:
        if df[col].isna().all():
            df = df.drop(columns=[col])
    return df


def make_arrow_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Convert mixed object columns to string so st.dataframe avoids PyArrow conversion errors."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if safe_df[col].dtype == "object":
            safe_df[col] = safe_df[col].astype(str).replace({"nan": "", "None": "", "NaT": ""})
    return safe_df


def to_numeric_series(series: pd.Series) -> pd.Series:
    """
    Convert values to numeric.
    Supports commas, unicode minus signs, parentheses for negative values,
    percentages, and suffixes such as K, M, B, and T.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    text = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("−", "-", regex=False)
        .str.replace("—", "", regex=False)
        .str.strip()
    )

    text = text.replace({
        "": pd.NA,
        "nan": pd.NA,
        "None": pd.NA,
        "NaT": pd.NA,
        "-": pd.NA,
        "N/A": pd.NA,
        "NA": pd.NA,
        "n/a": pd.NA,
        "na": pd.NA,
    })

    def convert_value(value):
        if pd.isna(value):
            return np.nan

        value = str(value).strip()
        if not value:
            return np.nan

        negative = False
        if value.startswith("(") and value.endswith(")"):
            negative = True
            value = value[1:-1].strip()

        multiplier = 1.0
        last_char = value[-1:].lower()
        if last_char == "k":
            multiplier = 1_000.0
            value = value[:-1]
        elif last_char == "m":
            multiplier = 1_000_000.0
            value = value[:-1]
        elif last_char == "b":
            multiplier = 1_000_000_000.0
            value = value[:-1]
        elif last_char == "t":
            multiplier = 1_000_000_000_000.0
            value = value[:-1]

        value = value.replace("%", "").strip()

        try:
            number = float(value) * multiplier
            return -number if negative else number
        except Exception:
            return np.nan

    return text.map(convert_value)


def detect_numeric_columns(df: pd.DataFrame, min_valid_ratio: float = 0.45) -> List[str]:
    numeric_cols = []
    for col in df.columns:
        s = df[col]
        non_null = s.notna().sum()
        if non_null == 0:
            continue
        numeric_s = to_numeric_series(s)
        valid_ratio = numeric_s.notna().sum() / max(non_null, 1)
        if valid_ratio >= min_valid_ratio:
            numeric_cols.append(col)
    return numeric_cols


def default_numeric_columns(columns: List[str]) -> List[str]:
    excluded = {"year", "tahun", "date", "time", "period", "periode"}
    preferred = [col for col in columns if str(col).strip().lower() not in excluded]
    return preferred[:4] if preferred else columns[:4]


def default_filter_columns(columns: List[str]) -> List[str]:
    preferred_terms = ["year", "tahun", "company", "source code", "ticker", "code", "sector", "sektor"]
    defaults = []
    for term in preferred_terms:
        for col in columns:
            lower = str(col).strip().lower()
            if term == lower or term in lower:
                if col not in defaults:
                    defaults.append(col)
    return defaults[:3]


def sorted_unique_values(series: pd.Series) -> List:
    values = series.dropna().unique().tolist()
    try:
        return sorted(values)
    except Exception:
        return sorted(values, key=lambda x: str(x).lower())


def preferred_option(options: List[str], candidates: List[str], fallback_index: int = 0) -> int:
    for candidate in candidates:
        for idx, option in enumerate(options):
            if str(option).strip().lower() == candidate.lower():
                return idx
    return fallback_index


def apply_category_filters(df: pd.DataFrame, filter_cols: List[str]) -> pd.DataFrame:
    filtered = df.copy()
    for col in filter_cols:
        if col not in filtered.columns:
            continue

        values = sorted_unique_values(filtered[col])
        if not values:
            continue

        selected_values = st.sidebar.multiselect(
            f"Select values for: {col}",
            options=values,
            default=values,
            format_func=lambda x: str(x),
        )

        if selected_values:
            filtered = filtered[filtered[col].isin(selected_values)]
        else:
            filtered = filtered.iloc[0:0]

    return filtered


def prepare_numeric_dataframe(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    numeric_df = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        numeric_df[col] = to_numeric_series(df[col])
    return numeric_df


def get_palette_color_list(palette_name: str) -> List[str]:
    return COLOR_PALETTES.get(palette_name, COLOR_PALETTES["Scopus Blue Orange"])


def get_theme(theme_name: str) -> Dict[str, str]:
    return THEMES.get(theme_name, THEMES["White Publication"])


def format_numeric_label(value: float, decimal_digits: int, compact: bool = False) -> str:
    if pd.isna(value) or not np.isfinite(value):
        return ""
    if compact:
        abs_value = abs(value)
        if abs_value >= 1_000_000_000_000:
            return f"{value / 1_000_000_000_000:.{decimal_digits}f}T"
        if abs_value >= 1_000_000_000:
            return f"{value / 1_000_000_000:.{decimal_digits}f}B"
        if abs_value >= 1_000_000:
            return f"{value / 1_000_000:.{decimal_digits}f}M"
        if abs_value >= 1_000:
            return f"{value / 1_000:.{decimal_digits}f}K"
    return f"{value:.{decimal_digits}f}"


def significance_label(p_value: float, alpha: float) -> str:
    if pd.isna(p_value):
        return "Not available"
    return "Significant" if p_value < alpha else "Not significant"


def significance_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.10:
        return "†"
    return ""


# =====================================================
# STATISTICS AND CORRELATION
# =====================================================

def compute_descriptive_statistics(df: pd.DataFrame, numeric_cols: List[str], decimal_digits: int) -> pd.DataFrame:
    numeric_df = prepare_numeric_dataframe(df, numeric_cols)
    rows = []
    for col in numeric_cols:
        s = numeric_df[col].dropna()
        rows.append({
            "Variable": col,
            "N": int(s.count()),
            "Minimum": s.min() if len(s) else np.nan,
            "Maximum": s.max() if len(s) else np.nan,
            "Mean": s.mean() if len(s) else np.nan,
            "Standard Deviation": s.std(ddof=1) if len(s) > 1 else np.nan,
        })
    result = pd.DataFrame(rows)
    for col in STATISTICS_COLUMNS[1:]:
        if col in result.columns:
            result[col] = result[col].round(decimal_digits)
    return result


def compute_correlation_table(
    df: pd.DataFrame,
    dependent_var: str,
    independent_vars: List[str],
    method: str,
    alpha: float,
    decimal_digits: int,
) -> pd.DataFrame:
    rows = []
    y_all = to_numeric_series(df[dependent_var])

    for x_var in independent_vars:
        x_all = to_numeric_series(df[x_var])
        pair_df = pd.DataFrame({"X": x_all, "Y": y_all}).dropna()
        n = len(pair_df)
        r_value = np.nan
        p_value = np.nan

        if n >= 3 and pair_df["X"].nunique() > 1 and pair_df["Y"].nunique() > 1:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if method == "Pearson":
                        r_value, p_value = stats.pearsonr(pair_df["X"], pair_df["Y"])
                    else:
                        r_value, p_value = stats.spearmanr(pair_df["X"], pair_df["Y"])
            except Exception:
                r_value = np.nan
                p_value = np.nan

        rows.append({
            "Dependent Variable": dependent_var,
            "Independent Variable": x_var,
            "Method": method,
            "N": n,
            "Correlation": round(r_value, decimal_digits) if pd.notna(r_value) else np.nan,
            "P-value": round(p_value, decimal_digits) if pd.notna(p_value) else np.nan,
            "Significance": significance_label(p_value, alpha),
            "Stars": significance_stars(p_value),
        })

    return pd.DataFrame(rows)


def build_scatter_long_data(
    df: pd.DataFrame,
    dependent_var: str,
    independent_vars: List[str],
    label_col: Optional[str],
    color_by: Optional[str],
) -> pd.DataFrame:
    rows = []
    y = to_numeric_series(df[dependent_var])

    for x_var in independent_vars:
        if x_var not in df.columns:
            continue

        x = to_numeric_series(df[x_var])
        temp = pd.DataFrame({
            "Independent Variable": x_var,
            "X": x,
            "Y": y,
        })

        if label_col and label_col != "None" and label_col in df.columns:
            temp["Label"] = df[label_col].fillna("Missing").astype(str)
        else:
            temp["Label"] = ""

        if color_by and color_by != "None" and color_by in df.columns:
            temp["Category"] = df[color_by].fillna("Missing").astype(str)
        else:
            temp["Category"] = "All data"

        temp = temp.dropna(subset=["X", "Y"])
        rows.append(temp)

    if not rows:
        return pd.DataFrame(columns=["Independent Variable", "X", "Y", "Label", "Category"])

    return pd.concat(rows, ignore_index=True)


# =====================================================
# EXCEL EXPORT
# =====================================================

def style_excel_workbook(workbook) -> None:
    header_fill = PatternFill(start_color=BRAND_COLOR, end_color=BRAND_COLOR, fill_type="solid")
    white_font = Font(color="FFFFFF", bold=True)
    thin_border = Border(
        left=Side(style="thin", color="D9E2F3"),
        right=Side(style="thin", color="D9E2F3"),
        top=Side(style="thin", color="D9E2F3"),
        bottom=Side(style="thin", color="D9E2F3"),
    )

    for sheet_name in workbook.sheetnames:
        ws = workbook[sheet_name]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        for cell in ws[1]:
            cell.font = white_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border

        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = thin_border

        for col_idx in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col_idx)
            max_length = 0
            for cell in ws[col_letter]:
                if cell.value is not None:
                    max_length = max(max_length, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 45)


def dataframe_to_excel_bytes(
    descriptive_stats: pd.DataFrame,
    correlation_table: pd.DataFrame,
    scatter_long_data: pd.DataFrame,
    filtered_df: pd.DataFrame,
    metadata: Dict,
) -> bytes:
    output = BytesIO()
    metadata_df = pd.DataFrame([{"Item": key, "Value": value} for key, value in metadata.items()])

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        metadata_df.to_excel(writer, sheet_name="Metadata", index=False)
        descriptive_stats.to_excel(writer, sheet_name="Descriptive Statistics", index=False)
        correlation_table.to_excel(writer, sheet_name="Correlation and P-values", index=False)
        scatter_long_data.to_excel(writer, sheet_name="Scatterplot Data", index=False)
        filtered_df.to_excel(writer, sheet_name="Filtered Data", index=False)
        style_excel_workbook(writer.book)

    output.seek(0)
    return output.getvalue()


# =====================================================
# FIGURE EXPORT AND CHART STYLE
# =====================================================

def fig_to_png_bytes(fig, dpi: int, transparent_background: bool = False) -> bytes:
    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="none" if transparent_background else fig.get_facecolor(),
        transparent=transparent_background,
    )
    buffer.seek(0)
    return buffer.getvalue()


def apply_common_chart_style(ax, theme: Dict[str, str], show_grid: bool) -> None:
    ax.set_facecolor(theme["axes_facecolor"])
    ax.tick_params(axis="both", colors=theme["text_color"])
    ax.xaxis.label.set_color(theme["text_color"])
    ax.yaxis.label.set_color(theme["text_color"])
    ax.title.set_color(theme["text_color"])

    if show_grid:
        ax.grid(axis="both", linestyle="--", linewidth=0.6, alpha=0.45, color=theme["grid_color"])
        ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(theme["spine_color"])
    ax.spines["left"].set_color(theme["spine_color"])


def add_linear_trendline(ax, x_values: np.ndarray, y_values: np.ndarray, color: str, line_width: float) -> None:
    finite_mask = np.isfinite(x_values) & np.isfinite(y_values)
    if finite_mask.sum() < 2:
        return
    if np.unique(x_values[finite_mask]).size < 2:
        return
    coef = np.polyfit(x_values[finite_mask], y_values[finite_mask], 1)
    x_line = np.linspace(np.nanmin(x_values[finite_mask]), np.nanmax(x_values[finite_mask]), 100)
    y_line = coef[0] * x_line + coef[1]
    ax.plot(x_line, y_line, color=color, linewidth=line_width, linestyle="--", label="Linear trend")


def create_panel_scatterplot(
    scatter_df: pd.DataFrame,
    correlation_table: pd.DataFrame,
    dependent_var: str,
    independent_vars: List[str],
    title: str,
    subtitle: str,
    x_label_prefix: str,
    y_label: str,
    figure_width: float,
    figure_height: float,
    panel_columns: int,
    share_y_axis: bool,
    theme_name: str,
    font_family: str,
    point_colors: Dict[str, str],
    single_point_color: str,
    trendline_color: str,
    add_trendline: bool,
    trendline_width: float,
    marker_style: str,
    point_size: int,
    point_alpha: float,
    edge_color: str,
    edge_width: float,
    show_point_labels: bool,
    max_point_labels: int,
    show_correlation_in_panel: bool,
    title_font_size: int,
    subtitle_font_size: int,
    panel_title_font_size: int,
    axis_font_size: int,
    tick_font_size: int,
    legend_font_size: int,
    point_label_font_size: int,
    show_grid: bool,
    legend_position: str,
    decimal_digits: int,
) -> plt.Figure:
    plt.rcParams["font.family"] = font_family
    theme = get_theme(theme_name)

    panel_vars = [x for x in independent_vars if x in scatter_df["Independent Variable"].unique()]
    n_panels = len(panel_vars)
    ncols = max(1, min(panel_columns, n_panels))
    nrows = math.ceil(n_panels / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(figure_width, figure_height),
        sharey=share_y_axis,
        squeeze=False,
    )
    fig.patch.set_facecolor(theme["figure_facecolor"])

    legend_handles = []
    legend_labels = []

    for panel_idx, x_var in enumerate(panel_vars):
        row = panel_idx // ncols
        col = panel_idx % ncols
        ax = axes[row][col]
        ax.set_facecolor(theme["axes_facecolor"])

        panel_df = scatter_df[scatter_df["Independent Variable"] == x_var].copy()
        categories = sorted(panel_df["Category"].dropna().astype(str).unique().tolist(), key=lambda v: str(v).lower())

        if len(categories) <= 1 and categories == ["All data"]:
            sc = ax.scatter(
                panel_df["X"],
                panel_df["Y"],
                s=point_size,
                alpha=point_alpha,
                marker=marker_style,
                color=single_point_color,
                edgecolor=edge_color,
                linewidth=edge_width,
            )
        else:
            for category in categories:
                cat_df = panel_df[panel_df["Category"].astype(str) == category]
                color = point_colors.get(str(category), single_point_color)
                sc = ax.scatter(
                    cat_df["X"],
                    cat_df["Y"],
                    s=point_size,
                    alpha=point_alpha,
                    marker=marker_style,
                    color=color,
                    edgecolor=edge_color,
                    linewidth=edge_width,
                    label=str(category),
                )
                if str(category) not in legend_labels:
                    legend_handles.append(sc)
                    legend_labels.append(str(category))

        if add_trendline:
            add_linear_trendline(
                ax,
                panel_df["X"].to_numpy(dtype=float),
                panel_df["Y"].to_numpy(dtype=float),
                trendline_color,
                trendline_width,
            )

        if show_point_labels and "Label" in panel_df.columns:
            label_df = panel_df.head(max_point_labels)
            for _, r in label_df.iterrows():
                if str(r.get("Label", "")).strip():
                    ax.annotate(
                        str(r["Label"]),
                        (r["X"], r["Y"]),
                        textcoords="offset points",
                        xytext=(5, 4),
                        ha="left",
                        fontsize=point_label_font_size,
                        color=theme["text_color"],
                    )

        panel_title = f"{x_var} vs {dependent_var}"
        if show_correlation_in_panel:
            corr_row = correlation_table[correlation_table["Independent Variable"] == x_var]
            if not corr_row.empty:
                r_value = corr_row.iloc[0]["Correlation"]
                p_value = corr_row.iloc[0]["P-value"]
                stars = corr_row.iloc[0]["Stars"]
                if pd.notna(r_value) and pd.notna(p_value):
                    panel_title += f"\nr = {r_value:.{decimal_digits}f}, p = {p_value:.{decimal_digits}f}{stars}"

        ax.set_title(panel_title, fontsize=panel_title_font_size, fontweight="bold", color=theme["text_color"], pad=10)
        ax.set_xlabel(x_label_prefix or x_var, fontsize=axis_font_size, labelpad=8, color=theme["text_color"])
        ax.set_ylabel(y_label or dependent_var, fontsize=axis_font_size, labelpad=8, color=theme["text_color"])
        ax.tick_params(axis="both", labelsize=tick_font_size, colors=theme["text_color"])
        apply_common_chart_style(ax, theme, show_grid)

    for panel_idx in range(n_panels, nrows * ncols):
        row = panel_idx // ncols
        col = panel_idx % ncols
        axes[row][col].axis("off")

    fig.suptitle(title, fontsize=title_font_size, fontweight="bold", color=theme["text_color"], y=0.995)
    if subtitle.strip():
        fig.text(0.5, 0.965, subtitle, ha="center", va="top", fontsize=subtitle_font_size, color=theme["text_color"])

    if legend_handles:
        if legend_position == "Outside right":
            legend = fig.legend(
                legend_handles,
                legend_labels,
                loc="upper left",
                bbox_to_anchor=(1.005, 0.94),
                frameon=True,
                fontsize=legend_font_size,
            )
            fig.tight_layout(rect=[0, 0, 0.86, 0.93])
        elif legend_position == "Bottom":
            legend = fig.legend(
                legend_handles,
                legend_labels,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.005),
                ncol=min(4, len(legend_labels)),
                frameon=True,
                fontsize=legend_font_size,
            )
            fig.tight_layout(rect=[0, 0.06, 1, 0.93])
        else:
            legend = fig.legend(
                legend_handles,
                legend_labels,
                loc="upper right",
                frameon=True,
                fontsize=legend_font_size,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.93])

        legend.get_frame().set_alpha(0.88)
        for text in legend.get_texts():
            text.set_color(theme["text_color"])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.93])

    return fig


# =====================================================
# USER INTERFACE: HEADER
# =====================================================

with st.container():
    left, right = st.columns([1, 4])
    with left:
        if LOGO_PATH.exists():
            safe_streamlit_image(LOGO_PATH, width=220)
        else:
            st.markdown("### STATCAL")
    with right:
        st.title(APP_NAME)
        st.subheader(APP_TITLE)
        st.caption(
            "A Python Streamlit application for creating publication-ready multi-panel scatterplots from panel datasets. "
            "Users can select one dependent variable and multiple independent variables, filter data by categorical variables, "
            "display point labels such as company names, compute correlation coefficients and p-values, and export high-resolution PNG figures."
        )

st.markdown(
    f"""
    **Website:** [{WEBSITE_URL}]({WEBSITE_URL})  
    **Training Data / Sample Data:** [Open Google Drive Folder]({TRAINING_DATA_URL})  
    **{APP_UPDATED}**  
    **Purpose:** Upload panel data, select dependent and independent variables, create multi-panel scatterplots, calculate correlations with p-values, and export publication-ready figures.

    ---
    """
)


# =====================================================
# USER INTERFACE: DATA INPUT
# =====================================================

st.sidebar.header("1. Data Input")
st.sidebar.markdown(f"**Training Data / Sample Data:** [Open Google Drive Folder]({TRAINING_DATA_URL})")
st.sidebar.caption("Download the sample Excel dataset from Google Drive, then upload it using the menu below.")

uploaded_file = st.sidebar.file_uploader(
    "Upload Excel file",
    type=["xlsx", "xls"],
    help="Upload panel data in Excel format. The application will detect numeric variables automatically.",
)

use_sample_data = False
if uploaded_file is None and SAMPLE_DATA_PATH.exists():
    use_sample_data = st.sidebar.checkbox("Use sample data: data_sektor_energi.xlsx", value=True)

try:
    if uploaded_file is not None:
        excel_source = BytesIO(uploaded_file.getvalue())
        source_name = uploaded_file.name
    elif use_sample_data:
        excel_source = SAMPLE_DATA_PATH
        source_name = SAMPLE_DATA_PATH.name
    else:
        st.info("Please upload an Excel file to start the analysis.")
        st.stop()

    excel_file = pd.ExcelFile(excel_source)
    sheet_name = st.sidebar.selectbox("Worksheet", excel_file.sheet_names, index=0)
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    df = clean_dataframe(df)

except Exception as exc:
    st.error("Failed to read the Excel file.")
    st.exception(exc)
    st.stop()

if df.empty:
    st.error("The selected worksheet is empty.")
    st.stop()

columns = df.columns.tolist()
numeric_candidates = detect_numeric_columns(df)

if not numeric_candidates:
    st.error("No numeric variables were detected in the selected worksheet.")
    st.stop()


# =====================================================
# SIDEBAR: FILTERS
# =====================================================

st.sidebar.header("2. Flexible Data Filters")
filter_cols = st.sidebar.multiselect(
    "Select category variables for filtering",
    options=columns,
    default=default_filter_columns(columns),
    help="Examples: Year, Company, Source Code, Sector, or other categorical variables.",
)

filtered_df = apply_category_filters(df, filter_cols)
if filtered_df.empty:
    st.error("No rows remain after filtering. Please adjust the filter settings.")
    st.stop()


# =====================================================
# SIDEBAR: VARIABLES AND STATISTICS
# =====================================================

st.sidebar.header("3. Variables and Correlation")

default_dep_index = preferred_option(numeric_candidates, ["Total Assets", "Assets"], fallback_index=0)
dependent_var = st.sidebar.selectbox(
    "Dependent variable (Y-axis)",
    options=numeric_candidates,
    index=default_dep_index,
)

independent_options = [col for col in numeric_candidates if col != dependent_var]
default_independent = [
    col for col in independent_options
    if col in [
        "Total Liabilities Net Minority Interest",
        "Total Equity Gross Minority Interest",
        "Total Capitalization",
    ]
]
if not default_independent:
    default_independent = independent_options[: min(3, len(independent_options))]

independent_vars = st.sidebar.multiselect(
    "Independent variables (X-axis panels)",
    options=independent_options,
    default=default_independent,
)

if not independent_vars:
    st.warning("Please select at least one independent variable.")
    st.stop()

decimal_digits = st.sidebar.slider("Decimal digits", min_value=0, max_value=8, value=3, step=1)
correlation_method = st.sidebar.radio("Correlation method", ["Pearson", "Spearman"], index=0, horizontal=True)
alpha_level = st.sidebar.selectbox("Significance level (alpha)", [0.01, 0.05, 0.10], index=1)

all_analysis_numeric = [dependent_var] + independent_vars
descriptive_stats = compute_descriptive_statistics(
    df=filtered_df,
    numeric_cols=all_analysis_numeric,
    decimal_digits=decimal_digits,
)

correlation_table = compute_correlation_table(
    df=filtered_df,
    dependent_var=dependent_var,
    independent_vars=independent_vars,
    method=correlation_method,
    alpha=alpha_level,
    decimal_digits=decimal_digits,
)


# =====================================================
# SIDEBAR: SCATTERPLOT SETTINGS
# =====================================================

st.sidebar.header("4. Scatterplot Panel Settings")

color_options = ["None"] + columns
preferred_color_index = preferred_option(color_options, ["Year", "Company", "Source Code", "Sector"], fallback_index=0)
color_by = st.sidebar.selectbox(
    "Color points by category",
    options=color_options,
    index=preferred_color_index,
)

label_options = ["None"] + columns
preferred_label_index = preferred_option(label_options, ["Company", "Source Code", "Ticker", "Code"], fallback_index=0)
label_col = st.sidebar.selectbox(
    "Point label variable",
    options=label_options,
    index=preferred_label_index,
    help="Examples: Company or Source Code.",
)

max_panels = st.sidebar.slider("Maximum independent-variable panels", 1, 20, min(6, len(independent_vars)))
panel_variables = independent_vars[:max_panels]
panel_columns = st.sidebar.slider("Number of panel columns", 1, 4, min(2, max_panels))
share_y_axis = st.sidebar.checkbox("Share Y-axis across panels", value=False)

scatter_long_data = build_scatter_long_data(
    df=filtered_df,
    dependent_var=dependent_var,
    independent_vars=panel_variables,
    label_col=label_col,
    color_by=color_by,
)

if scatter_long_data.empty:
    st.error("The scatterplot data is empty. Please adjust the variables or filters.")
    st.stop()


# =====================================================
# SIDEBAR: PUBLICATION STYLE SETTINGS
# =====================================================

st.sidebar.header("5. Publication Style Settings")

font_family = st.sidebar.selectbox("Font family", ["Arial", "Times New Roman", "DejaVu Sans", "DejaVu Serif"], index=2)
theme_name = st.sidebar.selectbox("Chart background theme", list(THEMES.keys()), index=0)
palette_name = st.sidebar.selectbox("Category color palette", list(COLOR_PALETTES.keys()), index=0)

chart_title = st.sidebar.text_area("Chart title", value=f"Scatterplot Panels for {dependent_var}", height=68)
chart_subtitle = st.sidebar.text_input("Chart subtitle", value="Panel scatterplots based on filtered panel data")
x_axis_label_prefix = st.sidebar.text_input("X-axis label override", value="")
y_axis_label = st.sidebar.text_input("Y-axis label", value=dependent_var)

figure_width = st.sidebar.slider("Figure width", 6.0, 32.0, 14.0, 0.5)
figure_height = st.sidebar.slider("Figure height", 4.0, 32.0, 10.0, 0.5)

marker_name = st.sidebar.selectbox("Point marker style", list(MARKERS.keys()), index=0)
marker_style = MARKERS[marker_name]
point_size = st.sidebar.slider("Point size", 10, 500, 80, 5)
point_alpha = st.sidebar.slider("Point transparency", 0.10, 1.00, 0.82, 0.01)
edge_color = st.sidebar.color_picker("Point edge color", "#FFFFFF")
edge_width = st.sidebar.slider("Point edge width", 0.0, 3.0, 0.6, 0.1)
single_point_color = st.sidebar.color_picker("Single point color", "#1F4E79")

add_trendline = st.sidebar.checkbox("Add linear trendline", value=True)
trendline_color = st.sidebar.color_picker("Trendline color", "#C55A11")
trendline_width = st.sidebar.slider("Trendline width", 0.5, 6.0, 2.0, 0.1)

show_point_labels = st.sidebar.checkbox("Show point labels", value=False)
max_point_labels = st.sidebar.slider("Maximum point labels per panel", 5, 300, 40, 5, disabled=not show_point_labels)
show_correlation_in_panel = st.sidebar.checkbox("Show correlation and p-value in panel titles", value=True)

show_grid = st.sidebar.checkbox("Show grid", value=True)
legend_position = st.sidebar.selectbox("Legend position", ["Outside right", "Bottom", "Best"], index=0)

common_title_font_size = st.sidebar.slider("Main title font size", 10, 44, 18)
common_subtitle_font_size = st.sidebar.slider("Subtitle font size", 8, 30, 11)
panel_title_font_size = st.sidebar.slider("Panel title font size", 8, 30, 13)
common_axis_font_size = st.sidebar.slider("Axis label font size", 8, 30, 12)
common_tick_font_size = st.sidebar.slider("Tick label font size", 6, 26, 10)
common_legend_font_size = st.sidebar.slider("Legend font size", 6, 24, 9)
point_label_font_size = st.sidebar.slider("Point label font size", 5, 22, 8)

# Category color customization
palette = get_palette_color_list(palette_name)
categories = sorted(scatter_long_data["Category"].dropna().astype(str).unique().tolist(), key=lambda x: str(x).lower())
point_colors: Dict[str, str] = {}
if not (len(categories) == 1 and categories[0] == "All data"):
    st.sidebar.markdown("**Point colors by category**")
    for idx, category in enumerate(categories[:30]):
        point_colors[str(category)] = st.sidebar.color_picker(
            f"Point color: {category}",
            palette[idx % len(palette)],
        )
    if len(categories) > 30:
        st.sidebar.warning("Only the first 30 category colors are shown for customization.")


# =====================================================
# SIDEBAR: EXPORT SETTINGS
# =====================================================

st.sidebar.header("6. Export Settings")
dpi = st.sidebar.selectbox("PNG resolution / DPI", [300, 600, 900, 1200, 1500], index=1)
transparent_background = st.sidebar.checkbox("Transparent PNG background", value=False)


# =====================================================
# MAIN DISPLAY: DATA SUMMARY
# =====================================================

st.subheader("Dataset Preview")
st.write(f"**Source:** {source_name} | **Worksheet:** {sheet_name}")
st.dataframe(make_arrow_safe_dataframe(df.head(50)))

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
with metric_1:
    st.metric("Rows after filtering", f"{len(filtered_df):,}")
with metric_2:
    st.metric("Dependent variable", dependent_var)
with metric_3:
    st.metric("Independent variables", f"{len(independent_vars):,}")
with metric_4:
    st.metric("Correlation method", correlation_method)

with st.expander("Filtered data preview", expanded=False):
    st.dataframe(make_arrow_safe_dataframe(filtered_df.head(100)))

with st.expander("Detected numeric variables", expanded=False):
    st.write(numeric_candidates)


# =====================================================
# MAIN DISPLAY: STATISTICS AND CORRELATION
# =====================================================

st.subheader("Descriptive Statistics")
st.write("The table below displays minimum, maximum, mean, and standard deviation for the selected variables.")
st.dataframe(make_arrow_safe_dataframe(descriptive_stats))

st.subheader("Correlation Table with P-values")
st.write(
    "The table below reports the correlation between each independent variable and the selected dependent variable. "
    "Significance is evaluated using the selected alpha level."
)
st.dataframe(make_arrow_safe_dataframe(correlation_table))
st.caption("Significance stars: *** p < 0.001, ** p < 0.01, * p < 0.05, † p < 0.10.")


# =====================================================
# MAIN DISPLAY: PANEL SCATTERPLOT
# =====================================================

st.subheader("Publication-Ready Multi-Panel Scatterplot")

if len(panel_variables) < len(independent_vars):
    st.info(f"Showing the first {len(panel_variables)} independent-variable panels. Increase 'Maximum independent-variable panels' in the sidebar to show more.")

with st.expander("Scatterplot data preview", expanded=False):
    st.dataframe(make_arrow_safe_dataframe(scatter_long_data.head(300)))

scatter_fig = create_panel_scatterplot(
    scatter_df=scatter_long_data,
    correlation_table=correlation_table,
    dependent_var=dependent_var,
    independent_vars=panel_variables,
    title=chart_title,
    subtitle=chart_subtitle,
    x_label_prefix=x_axis_label_prefix,
    y_label=y_axis_label,
    figure_width=figure_width,
    figure_height=figure_height,
    panel_columns=panel_columns,
    share_y_axis=share_y_axis,
    theme_name=theme_name,
    font_family=font_family,
    point_colors=point_colors,
    single_point_color=single_point_color,
    trendline_color=trendline_color,
    add_trendline=add_trendline,
    trendline_width=trendline_width,
    marker_style=marker_style,
    point_size=point_size,
    point_alpha=point_alpha,
    edge_color=edge_color,
    edge_width=edge_width,
    show_point_labels=show_point_labels,
    max_point_labels=max_point_labels,
    show_correlation_in_panel=show_correlation_in_panel,
    title_font_size=common_title_font_size,
    subtitle_font_size=common_subtitle_font_size,
    panel_title_font_size=panel_title_font_size,
    axis_font_size=common_axis_font_size,
    tick_font_size=common_tick_font_size,
    legend_font_size=common_legend_font_size,
    point_label_font_size=point_label_font_size,
    show_grid=show_grid,
    legend_position=legend_position,
    decimal_digits=decimal_digits,
)

st.pyplot(scatter_fig)

scatter_png = fig_to_png_bytes(scatter_fig, dpi=dpi, transparent_background=transparent_background)
st.download_button(
    label=f"⬇️ Download Multi-Panel Scatterplot PNG ({dpi} DPI)",
    data=scatter_png,
    file_name="statcal_online_panel_scatterplot.png",
    mime="image/png",
)
plt.close(scatter_fig)


# =====================================================
# MAIN DISPLAY: EXPORT TABLES
# =====================================================

st.subheader("Export Tables")
metadata = {
    "Application": f"{APP_NAME} - {APP_TITLE}",
    "Website": WEBSITE_URL,
    "Training Data URL": TRAINING_DATA_URL,
    "Source File": source_name,
    "Worksheet": sheet_name,
    "Rows in Original Data": len(df),
    "Rows after Filtering": len(filtered_df),
    "Dependent Variable": dependent_var,
    "Independent Variables": ", ".join(independent_vars),
    "Panel Variables Shown": ", ".join(panel_variables),
    "Color By": color_by,
    "Point Label Variable": label_col,
    "Correlation Method": correlation_method,
    "Alpha Level": alpha_level,
    "Decimal Digits": decimal_digits,
    "Updated": APP_UPDATED,
}

excel_bytes = dataframe_to_excel_bytes(
    descriptive_stats=descriptive_stats,
    correlation_table=correlation_table,
    scatter_long_data=scatter_long_data,
    filtered_df=filtered_df,
    metadata=metadata,
)

st.download_button(
    label="⬇️ Download Correlation, Descriptive Statistics, and Scatterplot Data to Excel",
    data=excel_bytes,
    file_name="statcal_online_panel_scatterplot_correlation_tables.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

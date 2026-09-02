"""
Scraper data normalization and reporting.

Sits between scraper output and MongoDB insert. Normalizes formats and reports
scraper health, but does NOT reject records — preprocessing handles imputation.
"""

import pandas as pd
import numpy as np
from datetime import datetime


# ---------------------------------------------------------------------------
# Warning thresholds (NaN rate above which a warning is emitted)
# ---------------------------------------------------------------------------
# Only rider-level fields block insertion. Race-level metadata (distance,
# profile_score, parcours_type) can be NaN for entire races and gets
# imputed by preprocessing (DecisionTree/KNN). Don't block on those.
WARNING_THRESHOLDS = {
    "weight": (0.30, "scraper rider profile selector may be broken"),
    "height": (0.30, "scraper rider profile selector may be broken"),
}

# Reported but never block — preprocessing handles imputation.
INFO_THRESHOLDS = {
    "distance": (0.05, "some races missing distance — preprocessing will impute"),
    "profile_score": (0.15, "some races missing profile_score — preprocessing will impute"),
    "parcours_type": (0.20, "some races missing parcours type — preprocessing KNN will impute"),
}

DEFAULT_THRESHOLDS = WARNING_THRESHOLDS


# ---------------------------------------------------------------------------
# Normalize functions
# ---------------------------------------------------------------------------

def normalize_birth_year(series: pd.Series) -> pd.Series:
    """Normalize birth year values from mixed formats.

    Handles three cases:
      - Already a birth year (>= 1900): keep as int.
      - An age (small number or 1-2 digit string): convert via current_year - age.
      - NaN / non-parseable: returned as pd.NA (IntegerArray compatible).

    Returns
    -------
    pd.Series
        Series of nullable integer birth years (Int64 dtype).
    """
    current_year = datetime.now().year

    def _convert(val):
        if pd.isna(val):
            return pd.NA
        try:
            num = float(val)
        except (ValueError, TypeError):
            return pd.NA
        if num >= 1900:
            return int(num)
        if 0 < num < 150:
            return current_year - int(num)
        return pd.NA

    return series.map(_convert).astype("Int64")


def normalize_parcours_type(series: pd.Series) -> pd.Series:
    """Normalize parcours type values.

    Keeps p1-p5 as-is. Maps p0, mg_rp4, and any other unrecognised values
    to NaN so preprocessing KNN can impute them.

    Returns
    -------
    pd.Series
        Cleaned parcours type series.
    """
    valid = {"p1", "p2", "p3", "p4", "p5"}

    def _clean(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip().lower()
        if val_str in valid:
            return val_str
        return np.nan

    return series.map(_clean)


def normalize_won_how(series: pd.Series) -> pd.Series:
    """Normalize won_how values.

    Maps the PCS placeholder "? - let us know!" to NaN.  All other non-null
    values are kept as-is (preprocessing maps them to categories later).

    Returns
    -------
    pd.Series
        Cleaned won_how series.
    """
    def _clean(val):
        if pd.isna(val):
            return np.nan
        if str(val).strip() == "? - let us know!":
            return np.nan
        return val

    return series.map(_clean)


def normalize_profile_score(series: pd.Series) -> pd.Series:
    """Normalize profile score values.

    Converts zeros to NaN so the preprocessing DecisionTree can impute them.
    Positive values are kept unchanged.

    Returns
    -------
    pd.Series
        Cleaned profile_score series (float64).
    """
    result = pd.to_numeric(series, errors="coerce")
    result = result.where(result > 0, other=np.nan)
    return result


def normalize_scraped_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all normalization steps to a scraped DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame coming out of the scraper (23 columns expected).

    Returns
    -------
    pd.DataFrame
        DataFrame with normalized columns.
    """
    df = df.copy()

    if "birth_year" in df.columns:
        df["birth_year"] = normalize_birth_year(df["birth_year"])
    if "parcours_type" in df.columns:
        df["parcours_type"] = normalize_parcours_type(df["parcours_type"])
    if "won_how" in df.columns:
        df["won_how"] = normalize_won_how(df["won_how"])
    if "profile_score" in df.columns:
        df["profile_score"] = normalize_profile_score(df["profile_score"])

    return df


# ---------------------------------------------------------------------------
# Validate and report
# ---------------------------------------------------------------------------

def validate_and_report(
    df: pd.DataFrame,
    verbose: bool = True,
    thresholds: dict | None = None,
) -> dict:
    """Calculate per-field stats and emit scraper-health warnings.

    This function does NOT reject records — it only reports.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after normalization.
    verbose : bool
        If True, print a formatted summary report.
    thresholds : dict or None
        Override default warning thresholds. Keys are column names, values are
        tuples of (max_nan_rate, warning_message).

    Returns
    -------
    dict
        Report dictionary with keys: ``total_records``, ``field_stats``,
        ``warnings``.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    total = len(df)
    field_stats = {}

    for col in df.columns:
        stats: dict = {}
        nan_count = int(df[col].isna().sum())
        nan_rate = nan_count / total if total > 0 else 0.0
        stats["nan_count"] = nan_count
        stats["nan_rate"] = round(nan_rate, 4)

        # Numeric column stats
        if pd.api.types.is_numeric_dtype(df[col]):
            non_null = df[col].dropna()
            if len(non_null) > 0:
                stats["min"] = float(non_null.min())
                stats["max"] = float(non_null.max())
                stats["mean"] = round(float(non_null.mean()), 2)

        # Categorical breakdowns
        if col == "parcours_type":
            stats["value_counts"] = df[col].value_counts(dropna=False).to_dict()
        if col == "won_how":
            stats["value_counts_top5"] = (
                df[col].value_counts(dropna=True).head(5).to_dict()
            )

        field_stats[col] = stats

    # Warnings (block insertion) — only rider-level fields
    warnings: list[dict] = []
    for col, (max_rate, message) in thresholds.items():
        if col not in field_stats:
            continue
        if field_stats[col]["nan_rate"] > max_rate:
            warnings.append({
                "column": col,
                "nan_rate": field_stats[col]["nan_rate"],
                "threshold": max_rate,
                "message": message,
            })

    # Info notices (logged but don't block) — race-level metadata
    info: list[dict] = []
    for col, (max_rate, message) in INFO_THRESHOLDS.items():
        if col not in field_stats:
            continue
        if field_stats[col]["nan_rate"] > max_rate:
            info.append({
                "column": col,
                "nan_rate": field_stats[col]["nan_rate"],
                "threshold": max_rate,
                "message": message,
            })

    report = {
        "total_records": total,
        "field_stats": field_stats,
        "warnings": warnings,
        "info": info,
    }

    if verbose:
        _print_report(report)

    return report


def _print_report(report: dict) -> None:
    """Print a human-readable summary of the validation report."""
    total = report["total_records"]
    print(f"\n{'=' * 60}")
    print(f"  Scraper Validation Report  ({total} records)")
    print(f"{'=' * 60}")

    # Per-field summary
    print(f"\n{'Column':<20} {'NaN count':>10} {'NaN %':>8}  Extra")
    print("-" * 60)
    for col, stats in report["field_stats"].items():
        extra_parts = []
        if "min" in stats:
            extra_parts.append(
                f"min={stats['min']:.1f} max={stats['max']:.1f} mean={stats['mean']:.1f}"
            )
        if "value_counts" in stats:
            counts = {
                k: v for k, v in stats["value_counts"].items() if pd.notna(k)
            }
            extra_parts.append(str(counts))
        if "value_counts_top5" in stats:
            extra_parts.append(f"top5={stats['value_counts_top5']}")

        extra = "  ".join(extra_parts)
        nan_pct = stats["nan_rate"] * 100
        print(f"{col:<20} {stats['nan_count']:>10} {nan_pct:>7.1f}%  {extra}")

    # Warnings (block insertion)
    if report["warnings"]:
        print(f"\n{'!' * 60}")
        print("  WARNINGS (will block insertion)")
        print(f"{'!' * 60}")
        for w in report["warnings"]:
            pct = w["nan_rate"] * 100
            thr = w["threshold"] * 100
            print(f"  [{w['column']}] NaN rate {pct:.1f}% exceeds {thr:.0f}% -- {w['message']}")
    else:
        print("\n  No warnings. Scraper health looks good.")

    # Info notices (don't block — preprocessing handles these)
    if report.get("info"):
        print(f"\n  Info (preprocessing will impute):")
        for i in report["info"]:
            pct = i["nan_rate"] * 100
            print(f"    [{i['column']}] NaN rate {pct:.1f}% -- {i['message']}")

    print(f"\n{'=' * 60}\n")

"""
Tests for scraper validation and normalization (S13-6).
Run: pytest tests/test_validation.py -v
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime

from cycling_manager.scraper.validation import (
    normalize_birth_year,
    normalize_parcours_type,
    normalize_won_how,
    normalize_profile_score,
    normalize_scraped_data,
    validate_and_report,
)


# ============================================================
# normalize_birth_year
# ============================================================

class TestNormalizeBirthYear:

    def test_age_string_converted(self):
        """Age strings like '24' should become birth year."""
        s = pd.Series(["24", "30", "21"])
        result = normalize_birth_year(s)
        current_year = datetime.now().year
        assert result.iloc[0] == current_year - 24
        assert result.iloc[1] == current_year - 30

    def test_birth_year_float_kept(self):
        """Birth years like 1993.0 should stay as-is."""
        s = pd.Series([1993.0, 1998.0, 2001.0])
        result = normalize_birth_year(s)
        assert result.iloc[0] == 1993
        assert result.iloc[1] == 1998

    def test_mixed_formats(self):
        """Mix of age strings and birth year floats."""
        current_year = datetime.now().year
        s = pd.Series(["24", 1993.0, "30", 1998.0, None])
        result = normalize_birth_year(s)
        assert result.iloc[0] == current_year - 24
        assert result.iloc[1] == 1993
        assert result.iloc[2] == current_year - 30
        assert result.iloc[3] == 1998
        assert pd.isna(result.iloc[4])

    def test_nan_handled(self):
        s = pd.Series([np.nan, None, ""])
        result = normalize_birth_year(s)
        assert result.isna().all()

    def test_output_is_int64(self):
        s = pd.Series(["24", 1993.0])
        result = normalize_birth_year(s)
        assert result.dtype == "Int64"


# ============================================================
# normalize_parcours_type
# ============================================================

class TestNormalizeParcours:

    def test_valid_types_kept(self):
        s = pd.Series(["p1", "p2", "p3", "p4", "p5"])
        result = normalize_parcours_type(s)
        assert list(result) == ["p1", "p2", "p3", "p4", "p5"]

    def test_p0_becomes_nan(self):
        s = pd.Series(["p0", "p1"])
        result = normalize_parcours_type(s)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == "p1"

    def test_mg_rp4_becomes_nan(self):
        s = pd.Series(["mg_rp4", "p2"])
        result = normalize_parcours_type(s)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == "p2"

    def test_unknown_values_become_nan(self):
        s = pd.Series(["unknown", "flat", "p99", ""])
        result = normalize_parcours_type(s)
        assert result.isna().all()

    def test_nan_stays_nan(self):
        s = pd.Series([np.nan, None])
        result = normalize_parcours_type(s)
        assert result.isna().all()


# ============================================================
# normalize_won_how
# ============================================================

class TestNormalizeWonHow:

    def test_placeholder_becomes_nan(self):
        s = pd.Series(["? - let us know!", "Sprint of large group"])
        result = normalize_won_how(s)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == "Sprint of large group"

    def test_normal_values_kept(self):
        s = pd.Series(["Sprint of large group", "0.5 km solo", "Time Trial"])
        result = normalize_won_how(s)
        assert list(result) == ["Sprint of large group", "0.5 km solo", "Time Trial"]

    def test_nan_stays_nan(self):
        s = pd.Series([np.nan, None])
        result = normalize_won_how(s)
        assert result.isna().all()


# ============================================================
# normalize_profile_score
# ============================================================

class TestNormalizeProfileScore:

    def test_zero_becomes_nan(self):
        s = pd.Series([0, 72, 0.0, 150])
        result = normalize_profile_score(s)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == 72.0
        assert pd.isna(result.iloc[2])
        assert result.iloc[3] == 150.0

    def test_positive_values_kept(self):
        s = pd.Series([48, 72, 150, 8])
        result = normalize_profile_score(s)
        assert result.notna().all()

    def test_nan_stays_nan(self):
        s = pd.Series([np.nan, 72.0])
        result = normalize_profile_score(s)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == 72.0


# ============================================================
# normalize_scraped_data (integration)
# ============================================================

class TestNormalizeScrapedData:

    def _make_sample_df(self):
        return pd.DataFrame({
            "name": ["rider-a", "rider-b", "rider-c"],
            "year": [2024, 2024, 2025],
            "birth_year": ["24", 1993.0, "30"],
            "parcours_type": ["p1", "mg_rp4", "p0"],
            "won_how": ["Sprint of large group", "? - let us know!", "Time Trial"],
            "profile_score": [72.0, 0.0, 150.0],
            "distance": [206.4, 180.0, 13.4],
        })

    def test_all_normalizations_applied(self):
        df = self._make_sample_df()
        result = normalize_scraped_data(df)

        # birth_year normalized
        assert result["birth_year"].dtype == "Int64"
        assert result["birth_year"].iloc[1] == 1993

        # parcours_type normalized
        assert result["parcours_type"].iloc[0] == "p1"
        assert pd.isna(result["parcours_type"].iloc[1])  # mg_rp4 → NaN
        assert pd.isna(result["parcours_type"].iloc[2])  # p0 → NaN

        # won_how normalized
        assert pd.isna(result["won_how"].iloc[1])  # placeholder → NaN

        # profile_score normalized
        assert pd.isna(result["profile_score"].iloc[1])  # 0 → NaN

    def test_original_not_modified(self):
        df = self._make_sample_df()
        original_parcours = df["parcours_type"].tolist()
        normalize_scraped_data(df)
        assert df["parcours_type"].tolist() == original_parcours


# ============================================================
# validate_and_report
# ============================================================

class TestValidateAndReport:

    def _make_sample_df(self):
        return pd.DataFrame({
            "name": ["a", "b", "c", "d", "e"],
            "weight": [66.0, np.nan, 73.0, np.nan, 58.0],
            "height": [1.76, np.nan, 1.84, 1.90, np.nan],
            "distance": [206.4, 180.0, np.nan, 13.4, 170.0],
            "profile_score": [72.0, np.nan, 150.0, 48.0, np.nan],
            "parcours_type": ["p1", np.nan, "p2", "p3", np.nan],
        })

    def test_returns_report_dict(self):
        df = self._make_sample_df()
        report = validate_and_report(df, verbose=False)

        assert "total_records" in report
        assert "field_stats" in report
        assert "warnings" in report
        assert report["total_records"] == 5

    def test_nan_rates_calculated(self):
        df = self._make_sample_df()
        report = validate_and_report(df, verbose=False)

        assert report["field_stats"]["weight"]["nan_count"] == 2
        assert report["field_stats"]["weight"]["nan_rate"] == 0.4

    def test_warning_emitted_when_threshold_exceeded(self):
        df = self._make_sample_df()
        # weight has 40% NaN, threshold is 30%
        report = validate_and_report(df, verbose=False)

        warning_cols = [w["column"] for w in report["warnings"]]
        assert "weight" in warning_cols

    def test_race_metadata_in_info_not_warnings(self):
        df = self._make_sample_df()
        # distance has 20% NaN — race-level metadata goes to info, not warnings
        report = validate_and_report(df, verbose=False)

        warning_cols = [w["column"] for w in report["warnings"]]
        info_cols = [i["column"] for i in report.get("info", [])]
        assert "distance" not in warning_cols  # race metadata doesn't block
        assert "distance" in info_cols  # but it IS reported as info

    def test_custom_thresholds(self):
        df = self._make_sample_df()
        report = validate_and_report(
            df, verbose=False,
            thresholds={"weight": (0.50, "custom warning")}
        )
        # weight is 40% NaN, threshold now 50% → no warning
        warning_cols = [w["column"] for w in report["warnings"]]
        assert "weight" not in warning_cols

    def test_parcours_value_counts(self):
        df = self._make_sample_df()
        report = validate_and_report(df, verbose=False)

        assert "value_counts" in report["field_stats"]["parcours_type"]

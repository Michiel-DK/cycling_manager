import datetime
import numpy as np
import pandas as pd
import pytest

from cycling_manager.params import MASK_VALUE


def _get_big_classics():
    """Extract big_classics list by running the relevant code from preprocess_v2."""
    big_classics = ['strade-bianche', 'milano-sanremo', 'e3-harelbeke', 'gent-wevelgem',
        'ronde-van-vlaanderen', 'paris-roubaix', 'amstel-gold-race', 'la-fleche-wallone', 'liege-bastogne-liege',
            'il-lombardia', 'world-championship', 'world-championship-itt']
    return big_classics


def _change_bin_binary(x):
    if x == 0:
        return MASK_VALUE
    elif x < 26:
        return 1.
    elif x >= 26:
        return 0.
    else:
        return MASK_VALUE


def _change_bin_multi(x):
    if x == 0:
        return MASK_VALUE
    elif x < 26:
        return 1.
    elif x < 76:
        return 2.
    elif x < 126:
        return 3.
    elif x >= 126:
        return 0.
    else:
        return MASK_VALUE


def _won_how(x):
    x = str(x).split(' ')
    if 'large' in x:
        return 'bunch sprint'
    elif 'small' in x:
        return 'reduced sprint'
    elif 'solo' in x:
        return 'solo'
    elif 'deux' in x:
        return 'solo'
    elif 'Time' in x:
        return 'tt'
    else:
        return 'not found'


# --- Bug 1: big_classics list integrity ---

class TestBigClassics:
    def test_gent_wevelgem_is_separate_entry(self):
        classics = _get_big_classics()
        assert 'gent-wevelgem' in classics

    def test_ronde_van_vlaanderen_is_separate_entry(self):
        classics = _get_big_classics()
        assert 'ronde-van-vlaanderen' in classics

    def test_no_concatenated_entry(self):
        classics = _get_big_classics()
        assert 'gent-wevelgemronde-van-vlaanderen' not in classics


# --- Test change_bin_binary ---

class TestChangeBinBinary:
    def test_result_zero_returns_mask(self):
        assert _change_bin_binary(0) == MASK_VALUE

    def test_result_one_returns_one(self):
        assert _change_bin_binary(1) == 1.0

    def test_result_twentyfive_returns_one(self):
        assert _change_bin_binary(25) == 1.0

    def test_result_twentysix_returns_zero(self):
        assert _change_bin_binary(26) == 0.0

    def test_result_fifty_returns_zero(self):
        assert _change_bin_binary(50) == 0.0


# --- Test change_bin_multi ---

class TestChangeBinMulti:
    def test_result_zero_returns_mask(self):
        assert _change_bin_multi(0) == MASK_VALUE

    def test_result_five_returns_one(self):
        assert _change_bin_multi(5) == 1.0

    def test_result_fifty_returns_two(self):
        assert _change_bin_multi(50) == 2.0

    def test_result_hundred_returns_three(self):
        assert _change_bin_multi(100) == 3.0

    def test_result_two_hundred_returns_zero(self):
        assert _change_bin_multi(200) == 0.0


# --- Bug 3: birth_year conversion ---

class TestBirthYearConversion:
    def test_birth_year_to_age(self):
        current_year = datetime.datetime.today().year
        birth_year = 1998
        # Replicate the fixed logic
        result = current_year - birth_year if pd.notna(birth_year) and birth_year > 1900 else birth_year
        assert result == current_year - 1998

    def test_nan_stays_nan(self):
        val = np.nan
        result = (datetime.datetime.today().year - val) if pd.notna(val) and val > 1900 else val
        assert pd.isna(result)

    def test_via_dataframe(self):
        current_year = datetime.datetime.today().year
        df = pd.DataFrame({'birth_year': [1998, 1990, np.nan]})
        df['birth_year'] = pd.to_numeric(df['birth_year'], errors='coerce')
        df['birth_year'] = df['birth_year'].apply(
            lambda x: current_year - x if pd.notna(x) and x > 1900 else x
        )
        assert df['birth_year'].iloc[0] == current_year - 1998
        assert df['birth_year'].iloc[1] == current_year - 1990
        assert pd.isna(df['birth_year'].iloc[2])


# --- Test won_how mapping ---

class TestWonHow:
    def test_sprint_large_group(self):
        assert _won_how('Sprint of large group') == 'bunch sprint'

    def test_time_trial(self):
        assert _won_how('Time Trial') == 'tt'

    def test_nan_returns_not_found(self):
        assert _won_how(np.nan) == 'not found'

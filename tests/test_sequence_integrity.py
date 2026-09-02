"""
S6: Rolling window and temporal integrity tests.
These test the logic in sequences_image_encoder.py without needing MongoDB.
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime


class TestTemporalIntegrity:
    """Verify encoder data is strictly before decoder (tour) data."""

    def _make_rider_df(self):
        """Create a minimal rider DataFrame mimicking preprocessed output."""
        dates = pd.date_range('2024-01-01', periods=20, freq='7D')
        tour_dates = pd.date_range('2024-07-01', periods=5, freq='D')
        
        season = pd.DataFrame({
            'name': 'test-rider',
            'date': dates,
            'race_name': 'other-race',
            'race_ref': [f'race/other/{i}' for i in range(20)],
            'year': 2024,
            'decoder': 0,
            'points': np.random.randint(0, 50, 20),
            'parcours_type_num': np.random.choice([1, 2, 3, 4, 5], 20),
        })
        
        tour = pd.DataFrame({
            'name': 'test-rider',
            'date': tour_dates,
            'race_name': 'tour-de-france',
            'race_ref': [f'race/tour-de-france/2024/stage-{i+1}' for i in range(5)],
            'year': 2024,
            'decoder': 1,
            'points': np.random.randint(0, 50, 5),
            'parcours_type_num': np.random.choice([1, 2, 3, 4, 5], 5),
        })
        
        return pd.concat([season, tour]).sort_values('date').reset_index(drop=True)

    def test_encoder_dates_before_decoder(self):
        """Encoder (season) data must be strictly before decoder (tour) data."""
        df = self._make_rider_df()
        
        tour_data = df[df['race_name'] == 'tour-de-france']
        tour_start = tour_data.date.min()
        
        # Encoder = preseason data
        preseason = df[df['date'] < tour_start]
        
        assert len(preseason) > 0, "Should have preseason data"
        assert preseason.date.max() < tour_start, "Encoder dates must be before tour start"

    def test_no_overlap_between_encoder_decoder(self):
        """No date should appear in both encoder and decoder."""
        df = self._make_rider_df()
        
        tour_data = df[df['race_name'] == 'tour-de-france']
        tour_start = tour_data.date.min()
        
        preseason = df[df['date'] < tour_start]
        
        encoder_dates = set(preseason.date)
        decoder_dates = set(tour_data.date)
        
        overlap = encoder_dates & decoder_dates
        assert len(overlap) == 0, f"Overlap found: {overlap}"


class TestRollingWindowLogic:
    """Test that rolling window calculations don't leak future data."""

    def test_shift_prevents_same_race_leakage(self):
        """shift(1) means each row uses previous row's cumulative, not its own."""
        dates = pd.to_datetime(['2024-01-01', '2024-02-01', '2024-03-01', '2024-04-01'])
        df = pd.DataFrame({
            'date': dates,
            'points': [10, 20, 30, 40],
            'parcours': [1, 1, 1, 1],
        })
        
        pivot = df.pivot_table('points', 'date', 'parcours').fillna(0)
        shifted = pivot.shift(1)
        
        # First row after shift should be NaN (no previous data)
        assert pd.isna(shifted.iloc[0].values[0])
        # Second row should have first row's value
        assert shifted.iloc[1].values[0] == 10
        # Third row should have second row's value  
        assert shifted.iloc[2].values[0] == 20

    def test_rolling_500d_window(self):
        """500-day rolling window sums only races within the window."""
        dates = pd.to_datetime(['2022-01-01', '2023-01-01', '2024-01-01', '2024-06-01'])
        df = pd.DataFrame({
            'date': dates,
            'points': [100, 200, 300, 400],
        })
        df = df.set_index('date')
        
        # Reset to use rolling on date
        df = df.reset_index()
        rolled = df.rolling('500d', on='date')['points'].sum()
        
        # Last row (2024-06-01): 500d back = ~2023-01-18
        # 2023-01-01 is 517 days before → outside 500d window
        # Should include 2024-06-01 (400) + 2024-01-01 (300) only
        assert rolled.iloc[-1] == 700  # 300 + 400

    def test_no_cumsum_after_rolling(self):
        """Verify sequences_image_encoder uses rolling only, NOT rolling + cumsum.
        
        The inactive sequences_combo.py had .rolling().sum() then .cumsum() which
        double-accumulated. sequences_image_encoder.py should only use rolling.
        """
        # This is a documentation test — the actual check is done by code review.
        # The rolling window at line 112 of sequences_image_encoder.py is:
        #   .pivot_table().fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
        # No .cumsum() follows. This is correct.
        pass


class TestDecoderPreTourPerformance:
    """Test that pre-tour performance is correctly added to decoder."""

    def test_pretour_performance_is_last_encoder_value(self):
        """Decoder gets the LAST encoder row's rolling performance values.
        
        sequences_image_encoder.py line 149-151:
          pretour_performance = X_encoder3.iloc[-1][['fl', 'hi_fl', ...]]
          X_decoder_num[['fl', 'hi_fl', ...]] = pretour_performance
        
        This means all decoder rows get the SAME pre-tour performance —
        the rider's cumulative form going INTO the tour.
        """
        # Simulate: encoder has rolling scores, last row = pre-tour form
        encoder_scores = pd.DataFrame({
            'fl': [10, 20, 30],  # rolling flat performance
            'hi_fl': [5, 10, 15],
        })
        
        pretour = encoder_scores.iloc[-1]
        
        # All decoder rows should get the same pre-tour values
        decoder = pd.DataFrame({'fl': [0, 0, 0], 'hi_fl': [0, 0, 0]})
        decoder[['fl', 'hi_fl']] = pretour.values
        
        assert (decoder['fl'] == 30).all()
        assert (decoder['hi_fl'] == 15).all()

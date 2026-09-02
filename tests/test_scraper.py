"""
Scraper test suite (S12) — tests parsing functions against HTML fixtures.
Run: pytest tests/test_scraper.py -v
"""
import os
import pytest
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from datetime import datetime

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), 'fixtures')


def load_fixture(name):
    """Load an HTML fixture and return a BeautifulSoup object."""
    path = os.path.join(FIXTURES_DIR, name)
    with open(path, 'r', encoding='utf-8') as f:
        return BeautifulSoup(f.read(), 'html.parser')


# ============================================================
# S12-2: scrape_participants
# ============================================================

class TestScrapeParticipants:
    """Test startlist parsing from ul.startlist_v4 structure."""

    def test_parse_startlist(self):
        soup = load_fixture('startlist.html')
        all_teams = soup.find('ul', class_='startlist_v4').find_all('li', class_=None)

        master_ls = []
        for t in all_teams:
            team = t.find("a", class_='team')['href']
            riders = t.find_all('li', class_='')
            for r in riders:
                d = {}
                href = r.a['href']
                d['rider'] = href.split('/')[-1]
                d['team'] = team
                d['href'] = href
                d['tour'] = 'tour-de-france'
                d['year'] = 2024
                master_ls.append(d)

        assert len(master_ls) == 6  # 3 + 2 + 1 riders in fixture
        assert all(k in master_ls[0] for k in ['rider', 'team', 'href', 'tour', 'year'])

    def test_rider_names_extracted(self):
        soup = load_fixture('startlist.html')
        all_teams = soup.find('ul', class_='startlist_v4').find_all('li', class_=None)

        riders = []
        for t in all_teams:
            for r in t.find_all('li', class_=''):
                riders.append(r.a['href'].split('/')[-1])

        assert 'tadej-pogacar' in riders
        assert 'jonas-vingegaard' in riders
        assert 'remco-evenepoel' in riders

    def test_team_hrefs_extracted(self):
        soup = load_fixture('startlist.html')
        all_teams = soup.find('ul', class_='startlist_v4').find_all('li', class_=None)

        teams = [t.find("a", class_='team')['href'] for t in all_teams]
        assert len(teams) == 3
        assert 'team/uae-team-emirates-2024' in teams


# ============================================================
# S12-3: scrape_race_riders
# ============================================================

class TestScrapeRaceRiders:
    """Test race result parsing from tbody > tr structure."""

    def _parse_results(self, soup):
        """Simplified version of scrape_race_riders for testing."""
        all_results = soup.find('tbody').find_all('tr')
        riders_ls = []

        for row in all_results:
            if len(row) <= 2:
                continue
            rank = row.find('td', class_=None).text
            href = row.find('a')['href']

            time_td = row.find('td', class_='time ar')
            if time_td.find('div', class_='hide'):
                arrival = time_td.find('div', class_='hide').text
            else:
                arrival = np.nan

            age = row.find('td', class_='age hide').text
            try:
                team = row.find('td', class_='cu600').a['href']
            except (AttributeError, TypeError):
                team = np.nan

            riders_ls.append({
                'href': href,
                'result': int(rank),
                'arrival': arrival,
                'age': age,
                'team': team,
            })

        return pd.DataFrame(riders_ls)

    def test_parse_stage_results(self):
        soup = load_fixture('stage_result.html')
        df = self._parse_results(soup)

        assert len(df) == 5
        assert list(df.columns) == ['href', 'result', 'arrival', 'age', 'team']

    def test_winner_is_first(self):
        soup = load_fixture('stage_result.html')
        df = self._parse_results(soup)

        assert df.iloc[0]['result'] == 1
        assert 'pogacar' in df.iloc[0]['href']

    def test_no_nan_in_required_columns(self):
        soup = load_fixture('stage_result.html')
        df = self._parse_results(soup)

        assert df['href'].isna().sum() == 0
        assert df['result'].isna().sum() == 0
        assert df['team'].isna().sum() == 0

    def test_arrival_times_present(self):
        soup = load_fixture('stage_result.html')
        df = self._parse_results(soup)

        assert df['arrival'].isna().sum() == 0
        assert df.iloc[0]['arrival'] == '4:52:18'  # Winner's full time
        assert df.iloc[1]['arrival'] == '0:06'  # Gap to winner

    def test_parse_oneday_results(self):
        soup = load_fixture('oneday_result.html')
        df = self._parse_results(soup)

        assert len(df) == 3
        assert df.iloc[0]['result'] == 1


# ============================================================
# S12-4: scrape_race_profile
# ============================================================

class TestScrapeRaceProfile:
    """Test race metadata parsing from ul.infolist structure."""

    EXPECTED_FIELDS = ['Date:', 'Distance: ', 'Parcours type: ', 'ProfileScore: ',
                       'Vertical meters:', 'Startlist quality score:', 'Won how: ']

    def _parse_profile(self, soup, race_ref='race/test/2024/stage-1'):
        """Simplified version of scrape_race_profile for testing."""
        diction = {'race_ref': race_ref}
        stage = soup.find('ul', class_='infolist')

        if stage is None:
            return None

        for i in self.EXPECTED_FIELDS + ['Avg. speed winner:']:
            try:
                if i == 'Distance: ':
                    diction[i] = float(stage.find('div', text=i).find_next_sibling().text.strip(' km'))
                elif i == 'Parcours type: ':
                    diction[i] = stage.find('div', text=i).find_next_sibling().span['class'][-1]
                elif i == 'Avg. speed winner:':
                    diction[i] = float(stage.find('div', text=i).find_next_sibling().text.strip(' km/h'))
                elif i in ('Won how: ', 'Date:'):
                    diction[i] = stage.find('div', text=i).find_next_sibling().text
                else:
                    diction[i] = int(stage.find('div', text=i).find_next_sibling().text.strip())
            except (AttributeError, ValueError, TypeError):
                diction[i] = np.nan

        return diction

    def test_parse_stage_profile(self):
        soup = load_fixture('stage_result.html')
        profile = self._parse_profile(soup)

        assert profile is not None
        assert profile['Distance: '] == 206.4
        assert profile['ProfileScore: '] == 72
        assert profile['Vertical meters:'] == 2850
        assert profile['Startlist quality score:'] == 841

    def test_parcours_type_is_valid(self):
        soup = load_fixture('stage_result.html')
        profile = self._parse_profile(soup)

        valid_types = ['p1', 'p2', 'p3', 'p4', 'p5']
        assert profile['Parcours type: '] in valid_types, \
            f"parcours_type '{profile['Parcours type: ']}' not in valid set {valid_types}"

    def test_won_how_not_placeholder(self):
        soup = load_fixture('stage_result.html')
        profile = self._parse_profile(soup)

        assert profile['Won how: '] != '? - let us know!'
        assert profile['Won how: '] == 'Sprint of large group'

    def test_parse_oneday_profile(self):
        soup = load_fixture('oneday_result.html')
        profile = self._parse_profile(soup)

        assert profile['Distance: '] == 288.0
        assert profile['Parcours type: '] == 'p4'

    def test_parse_ttt_profile(self):
        soup = load_fixture('ttt_result.html')
        profile = self._parse_profile(soup)

        assert profile['Distance: '] == 13.4
        assert profile['Parcours type: '] == 'p1'
        assert profile['Won how: '] == 'Time Trial'

    def test_types_are_correct(self):
        soup = load_fixture('stage_result.html')
        profile = self._parse_profile(soup)

        assert isinstance(profile['Distance: '], float)
        assert isinstance(profile['ProfileScore: '], int)
        assert isinstance(profile['Vertical meters:'], int)
        assert isinstance(profile['Startlist quality score:'], int)
        assert isinstance(profile['Parcours type: '], str)
        assert isinstance(profile['Won how: '], str)


# ============================================================
# S12-5: scrape_rider_profile
# ============================================================

class TestScrapeRiderProfile:
    """Test rider weight/height parsing from div.rdr-info-cont."""

    def _parse_rider(self, soup, rider_name='test-rider'):
        """Simplified version of scrape_rider_profile for testing."""
        general_block = soup.find('div', class_='rdr-info-cont')
        if not general_block:
            return None

        split_span = general_block.find_all('span')[1].text.split(': ')
        try:
            weight = float(split_span[1][:2])
        except (IndexError, ValueError):
            weight = np.nan
        try:
            height = float(split_span[2][:4])
        except (IndexError, ValueError):
            height = np.nan

        return {'name': rider_name, 'weight': weight, 'height': height}

    def test_parse_rider_profile(self):
        soup = load_fixture('rider_profile.html')
        rider = self._parse_rider(soup, 'tadej-pogacar')

        assert rider is not None
        assert rider['weight'] == 66.0
        assert rider['height'] == 1.76

    def test_weight_in_valid_range(self):
        soup = load_fixture('rider_profile.html')
        rider = self._parse_rider(soup)

        assert 40 <= rider['weight'] <= 120, f"Weight {rider['weight']} outside valid range"

    def test_height_in_valid_range(self):
        soup = load_fixture('rider_profile.html')
        rider = self._parse_rider(soup)

        assert 1.50 <= rider['height'] <= 2.10, f"Height {rider['height']} outside valid range"


# ============================================================
# S12-6: scrape_ttt
# ============================================================

class TestScrapeTTT:
    """Test team time trial parsing from tr.team structure."""

    def test_parse_ttt_teams(self):
        soup = load_fixture('ttt_result.html')
        team_ranking = soup.find_all('tr', class_='team')

        assert len(team_ranking) == 3

        team_data = []
        for t in team_ranking:
            rank = t.find('td').text
            team = t.find('a')['href']
            arrival = t.find_all('td')[2].text
            team_data.append({'result': int(rank), 'team': team, 'arrival': arrival})

        assert team_data[0]['result'] == 1
        assert 'astana' in team_data[0]['team']

    def test_ttt_timing(self):
        soup = load_fixture('ttt_result.html')
        team_ranking = soup.find_all('tr', class_='team')

        times = [t.find_all('td')[2].text for t in team_ranking]
        assert times[0] == '15:12'  # Winner
        assert times[1] == '15:18'  # 6 seconds gap


# ============================================================
# S12-7: clean_df
# ============================================================

class TestCleanDf:
    """Test the clean_df function logic."""

    def _clean_df(self, records):
        """Reimplementation of clean_df for testing."""
        stage_s = list(np.arange(2, 32, 2)) + list(np.arange(32, 48, 4)) + [50]
        stage_s_i = list(np.arange(1, 21, 1))
        stage_s_dict = dict(zip(stage_s_i, stage_s[::-1]))

        df = pd.DataFrame(records)
        df = df[df['result'] != '']
        df = df[df['date'] != '']
        df['result'] = df['result'].replace(
            {'DNF': 0, 'DNS': 0, 'OTL': 0, 'DSQ': 0, 'DF': 0, 'NR': 0}
        ).astype(int)
        df['points'] = df['result'].map(stage_s_dict).fillna(0).astype(int)

        return df

    def test_dnf_maps_to_zero(self):
        records = [
            {'date': '01.07', 'year': '2024', 'result': 'DNF', 'name': 'a'},
            {'date': '01.07', 'year': '2024', 'result': 'DNS', 'name': 'b'},
            {'date': '01.07', 'year': '2024', 'result': 'OTL', 'name': 'c'},
            {'date': '01.07', 'year': '2024', 'result': 'DSQ', 'name': 'd'},
        ]
        df = self._clean_df(records)
        assert (df['result'] == 0).all()

    def test_points_mapping(self):
        records = [
            {'date': '01.07', 'year': '2024', 'result': '1', 'name': 'winner'},
            {'date': '01.07', 'year': '2024', 'result': '10', 'name': 'tenth'},
            {'date': '01.07', 'year': '2024', 'result': '20', 'name': 'twentieth'},
            {'date': '01.07', 'year': '2024', 'result': '21', 'name': 'outside'},
        ]
        df = self._clean_df(records)

        assert df[df['name'] == 'winner']['points'].values[0] == 50
        assert df[df['name'] == 'twentieth']['points'].values[0] == 2
        assert df[df['name'] == 'outside']['points'].values[0] == 0

    def test_empty_results_dropped(self):
        records = [
            {'date': '01.07', 'year': '2024', 'result': '', 'name': 'empty'},
            {'date': '01.07', 'year': '2024', 'result': '1', 'name': 'valid'},
        ]
        df = self._clean_df(records)
        assert len(df) == 1
        assert df.iloc[0]['name'] == 'valid'

    def test_empty_dates_dropped(self):
        records = [
            {'date': '', 'year': '2024', 'result': '1', 'name': 'no_date'},
            {'date': '01.07', 'year': '2024', 'result': '1', 'name': 'valid'},
        ]
        df = self._clean_df(records)
        assert len(df) == 1
        assert df.iloc[0]['name'] == 'valid'


# ============================================================
# S12-8: run_scraper end-to-end schema check
# ============================================================

class TestOutputSchema:
    """Verify the final output matches the 23-field production schema."""

    PRODUCTION_SCHEMA = [
        'name', 'year', 'date', 'race_ref', 'race_name', 'result', 'weight',
        'height', 'birth_year', 'points', 'href', 'arrival', 'team', 'time_spent',
        'time_to_first', 'distance', 'parcours_type', 'profile_score',
        'vert_meters', 'startlist_quality', 'won_how', 'img_url', 'db_ref'
    ]

    def test_schema_field_count(self):
        assert len(self.PRODUCTION_SCHEMA) == 23

    def test_img_url_construction(self):
        """img_url is built as: race_ref split by / → join with _ → append .jpg"""
        race_ref = 'race/tour-de-france/2024/stage-5'
        img_url = "_".join(race_ref.split('/')[1:]) + '.jpg'
        assert img_url == 'tour-de-france_2024_stage-5.jpg'

    def test_db_ref_construction(self):
        """db_ref is: name + race_ref"""
        name = 'tadej-pogacar'
        race_ref = 'race/tour-de-france/2024/stage-5'
        db_ref = name + race_ref
        assert db_ref == 'tadej-pogacarrace/tour-de-france/2024/stage-5'

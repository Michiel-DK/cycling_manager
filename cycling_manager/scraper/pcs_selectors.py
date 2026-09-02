"""
Pure HTML parsing functions for ProcyclingStats (PCS) pages.

This module isolates ALL HTML/CSS selector logic so that when PCS changes
their layout, only this file needs updating. No HTTP calls, no DB access,
no validation -- just BeautifulSoup in, structured data out.

Handles both the pre-2025 ("old") and post-2025 ("new") PCS layouts.
"""

from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import re


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_time_to_seconds(t):
    """Parse a time string like '2:59:24' or '0:29' to total seconds.

    Returns None on failure.
    """
    t = str(t).strip()
    parts = t.split(':')
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        elif len(parts) == 1:
            return int(parts[0])
    except ValueError:
        return None
    return None


def _normalize_time_string(raw):
    """Pad a short time string to H:MM:SS format.

    '1:23'   -> '0:01:23'
    '12:34'  -> '0:12:34'
    Already H:MM:SS -> unchanged
    """
    if raw is None or not isinstance(raw, str):
        return raw
    raw = raw.strip()
    if len(raw) == 4:          # e.g. '1:23'
        return '0:0' + raw
    elif len(raw) == 5:        # e.g. '12:34'
        return '0:' + raw
    return raw


def _clean_race_ref(race_ref):
    """Strip full PCS URL prefix if present, returning a relative path."""
    if 'https://www.procyclingstats.com/' in race_ref:
        return '/'.join(race_ref.split('/')[3:])
    return race_ref


def _is_classification(race_ref):
    """Return True if the race_ref is a GC/KOM/points/youth classification."""
    tail = race_ref.rstrip('/').split('/')[-1]
    return tail in ('gc', 'kom', 'points', 'youth')


# ---------------------------------------------------------------------------
# parse_startlist
# ---------------------------------------------------------------------------

def parse_startlist(soup):
    """Parse a tour startlist page.

    Selector path: ul.startlist_v4 > li (teams) -> a.team + li (riders)

    Parameters
    ----------
    soup : BeautifulSoup
        Parsed HTML of a PCS startlist page.

    Returns
    -------
    list[dict]
        Each dict has keys: 'rider', 'team', 'href'.
        Returns empty list on parse failure.
    """
    try:
        startlist_ul = soup.find('ul', class_='startlist_v4')
        if startlist_ul is None:
            print("WARNING parse_startlist: ul.startlist_v4 not found")
            return []

        all_teams = startlist_ul.find_all('li', class_=None)
        master_ls = []

        for t in all_teams:
            team_a = t.find('a', class_='team')
            if team_a is None:
                continue
            team = team_a['href']

            riders = t.find_all('li', class_='')
            for r in riders:
                a_tag = r.find('a')
                if a_tag is None:
                    continue
                href = a_tag['href']
                master_ls.append({
                    'rider': href.split('/')[-1],
                    'team': team,
                    'href': href,
                })

        return master_ls

    except Exception as e:
        print(f"WARNING parse_startlist: {e}")
        return []


# ---------------------------------------------------------------------------
# parse_rider_info
# ---------------------------------------------------------------------------

def parse_rider_info(soup):
    """Parse a rider's profile page for physical attributes.

    NEW PCS (2025+): div.bold.mr5 with text 'Weight:' -> next sibling div has value + ' kg'.
                     div.bold.mr5 with text 'Height:' -> next sibling div has value + ' m'.
    OLD PCS fallback: div.rdr-info-cont -> span split.

    Parameters
    ----------
    soup : BeautifulSoup
        Parsed HTML of a PCS rider profile page.

    Returns
    -------
    dict
        {'weight': float or NaN, 'height': float or NaN}
    """
    weight = np.nan
    height = np.nan

    try:
        # --- NEW PCS layout (2025+) ---
        # Try multiple class patterns — PCS uses 'bold mr5' or just 'bold'
        bold_divs = soup.find_all('div', class_='bold mr5')
        if not bold_divs:
            bold_divs = soup.find_all('div', class_='bold')
        if not bold_divs:
            bold_divs = soup.find_all('div', class_=re.compile(r'\bbold\b'))

        for div in bold_divs:
            text = div.get_text(strip=True)
            sibling = div.find_next_sibling('div')
            if sibling is None:
                continue
            val_text = sibling.get_text(strip=True)

            if text == 'Weight:':
                try:
                    weight = float(val_text.replace('kg', '').strip())
                except (ValueError, TypeError):
                    pass
            elif text == 'Height:':
                try:
                    height = float(val_text.replace('m', '').strip())
                except (ValueError, TypeError):
                    pass

        # --- OLD PCS fallback ---
        if np.isnan(weight) and np.isnan(height):
            general_block = soup.find('div', class_='rdr-info-cont')
            if general_block:
                spans = general_block.find_all('span')
                if len(spans) >= 2:
                    split_span = spans[1].text.split(': ')
                    try:
                        weight = float(split_span[1][:2])
                    except (ValueError, IndexError):
                        pass
                    try:
                        height = float(split_span[2][:4])
                    except (ValueError, IndexError):
                        pass

    except Exception as e:
        print(f"WARNING parse_rider_info: {e}")

    return {'weight': weight, 'height': height}


# ---------------------------------------------------------------------------
# parse_rider_season
# ---------------------------------------------------------------------------

def parse_rider_season(soup, rider_name, year):
    """Parse a rider's season results page (e.g. /rider/jonas-vingegaard/2025).

    Selector path: tr[data-main='0'] for stage races, tr[data-main='1'] for one-day.
    Skips GC/KOM/points/youth classifications.

    Parameters
    ----------
    soup : BeautifulSoup
    rider_name : str
    year : int

    Returns
    -------
    list[dict]
        Each dict has keys: 'name', 'year', 'date', 'race_ref', 'race_name',
        'result', 'weight', 'height'.
        Returns empty list on parse failure.
    """
    try:
        info = parse_rider_info(soup)
        weight = info['weight']
        height = info['height']
    except Exception:
        weight = np.nan
        height = np.nan

    result_ls = []

    def _process_rows(rows):
        for row in rows:
            try:
                tds = row.find_all('td')
                if len(tds) < 5:
                    continue

                # Find race_ref -- look for first <a> in tds[4] or similar
                race_a = None
                for td in tds[2:]:
                    a = td.find('a')
                    if a and a.get('href', '').startswith('race/'):
                        race_a = a
                        break
                if race_a is None:
                    # Fallback: try td index 4 directly (old layout)
                    try:
                        race_a = tds[4].find('a')
                    except IndexError:
                        continue
                if race_a is None:
                    continue

                race_ref = _clean_race_ref(race_a['href'])

                if _is_classification(race_ref):
                    continue

                date_text = tds[0].get_text(strip=True)
                result_text = tds[1].get_text(strip=True).replace('*', '')

                result_ls.append({
                    'name': rider_name,
                    'year': str(year),
                    'date': date_text,
                    'race_ref': race_ref,
                    'race_name': race_ref.split('/')[1] if '/' in race_ref else race_ref,
                    'result': result_text,
                    'weight': weight,
                    'height': height,
                })
            except (AttributeError, IndexError, TypeError) as e:
                print(f"WARNING parse_rider_season row: {e}")
                continue

    # --- NEW PCS layout (2025+): table.rdrResults with class='main'/'stage' rows ---
    results_table = soup.find('table', class_='rdrResults')
    if results_table:
        # 'main' rows = one-day race results or multi-stage headers
        # 'stage' rows = individual stages within a multi-stage race
        # Both contain actual race results we want
        all_rows = results_table.find_all('tr', class_=['main', 'stage'])
        _process_rows(all_rows)
    else:
        # --- OLD PCS fallback: data-main attributes ---
        try:
            stage_races = soup.find_all('tr', {'data-main': '0'})
            _process_rows(stage_races)
        except Exception as e:
            print(f"WARNING parse_rider_season stage_races: {e}")

        try:
            one_day_races = soup.find_all('tr', {'data-main': '1'})
            _process_rows(one_day_races)
        except Exception as e:
            print(f"WARNING parse_rider_season one_day_races: {e}")

    return result_ls


# ---------------------------------------------------------------------------
# parse_race_results
# ---------------------------------------------------------------------------

def parse_race_results(soup, race_ref):
    """Parse a race result page into a DataFrame.

    Handles both old PCS (pre-2025) and new PCS (2025+) layouts.

    OLD PCS: td.age.hide, td.time.ar > div.hide for time
    NEW PCS: td.age (no 'hide'), td.time.ar with doubled text for time,
             td.ridername for rider href, 13 columns per row.

    Timing logic (new PCS):
    - Winner (rank 1): absolute time doubled e.g. '2:59:242:59:24'
    - Same time:       ',,0:00'
    - Gap:             '0:290:29' (doubled)

    Selector path: tbody > tr -> td (various classes)

    Parameters
    ----------
    soup : BeautifulSoup
    race_ref : str

    Returns
    -------
    pd.DataFrame or None
        Columns: ['href', 'result', 'arrival', 'age', 'team',
                  'time_spent', 'time_to_first', 'race_ref', 'race_name']
    """
    try:
        tbody = soup.find('tbody')
        if tbody is None:
            print(f"WARNING parse_race_results: no tbody for {race_ref}")
            return None

        all_results = tbody.find_all('tr')
        if not all_results:
            return None

        riders_ls = []

        for row in all_results:
            tds = row.find_all('td')
            if len(tds) < 5:
                continue

            # Rank -- first td without a class
            rank_td = row.find('td', class_=None)
            if rank_td is None:
                continue
            try:
                rank = int(rank_td.text.strip())
            except ValueError:
                rank = 300

            # Rider href -- try td.ridername first (new), fall back to first <a> (old)
            ridername_td = row.find('td', class_='ridername')
            if ridername_td and ridername_td.find('a'):
                href = ridername_td.find('a')['href']
            elif row.find('a'):
                href = row.find('a')['href']
            else:
                continue

            # Age -- try 'age' (new), fall back to 'age hide' (old)
            age_td = row.find('td', class_='age')
            if age_td is None:
                age_td = row.find('td', class_='age hide')
            age = age_td.text.strip() if age_td else np.nan

            # Team
            try:
                team = row.find('td', class_='cu600').a['href']
            except (AttributeError, TypeError):
                team = np.nan

            # Arrival time
            time_td = row.find('td', class_='time')
            if time_td is None:
                time_td = row.find('td', class_='time ar')

            arrival = np.nan
            if time_td:
                # Old PCS: time in div.hide
                hide_div = time_td.find('div', class_='hide')
                if hide_div:
                    arrival = hide_div.text.strip()
                else:
                    # New PCS: doubled text, clean before de-doubling
                    raw = time_td.text.strip()
                    raw = raw.lstrip('*')  # bonus time marker (before de-doubling)
                    raw = raw.replace('-', '')
                    if raw and raw not in ('..', ''):
                        if raw.startswith(',,'):
                            # Same time as leader: ',,0:00'
                            arrival = raw.replace(',', '').strip() or '0:00'
                        elif len(raw) > 3 and ':' in raw:
                            # Try space-separated double first: "4:02:13 4:02:13"
                            if ' ' in raw:
                                parts = raw.split()
                                if len(parts) == 2 and parts[0] == parts[1]:
                                    arrival = parts[0]
                                else:
                                    arrival = parts[0]  # take first part
                            else:
                                # Concatenated double: "4:02:134:02:13"
                                half = len(raw) // 2
                                if raw[:half] == raw[half:]:
                                    arrival = raw[:half]
                                else:
                                    arrival = raw
                        # ITT format: "13.00,89" (min.sec,centisec)
                        elif ',' in raw and '.' in raw:
                            try:
                                parts = raw.split(',')[0]  # drop centiseconds
                                mins, secs = parts.split('.')
                                arrival = f'0:{int(mins):02d}:{int(secs):02d}'
                            except (ValueError, IndexError):
                                arrival = raw
                        else:
                            arrival = raw

            if isinstance(arrival, str):
                arrival = _normalize_time_string(arrival)

            riders_ls.append({
                'href': href,
                'result': rank,
                'arrival': arrival,
                'age': age,
                'team': team,
            })

        if not riders_ls:
            return None

        df = pd.DataFrame(riders_ls)
        df.dropna(subset=['arrival'], how='any', inplace=True)

        if len(df) == 0:
            return None

        # --- Compute time_spent and time_to_first ---
        try:
            # Winner (rank 1) should have the absolute time
            winner_row = df[df['result'] == 1]
            if len(winner_row) == 0:
                winner_row = df.iloc[:1]

            winner_time_str = str(winner_row.iloc[0]['arrival'])
            winner_seconds = _parse_time_to_seconds(winner_time_str)

            if winner_seconds is not None and winner_seconds > 0:
                # New format: winner has absolute time, rest have gaps
                df['time_to_first'] = df['arrival'].apply(
                    lambda x: _parse_time_to_seconds(x) or 0
                )
                # Winner's value is the absolute time, not a gap
                df.loc[winner_row.index, 'time_to_first'] = 0
                df['time_spent'] = winner_seconds + df['time_to_first']
            else:
                # Old format: all rows have gap times; row index 1 has the
                # winner's absolute time (row 0 had no time or was different)
                df['arrival'] = df['arrival'].apply(
                    lambda x: datetime.strptime(str(x), '%H:%M:%S')
                )
                df['arrival'] = pd.to_datetime(df['arrival'])
                second = df.iloc[1]
                winner_seconds = int(timedelta(
                    hours=second.arrival.hour,
                    minutes=second.arrival.minute,
                    seconds=second.arrival.second,
                ).total_seconds())

                df['time_spent'] = df['arrival'].apply(
                    lambda x: int(timedelta(
                        hours=x.hour, minutes=x.minute, seconds=x.second,
                    ).total_seconds())
                )
                df.loc[df.index[0], 'time_spent'] = winner_seconds
                df['time_spent'].iloc[1:] = df['time_spent'].iloc[1:] + winner_seconds
                df.loc[df.index[0], 'time_spent'] = winner_seconds
                df['time_to_first'] = df['time_spent'] - winner_seconds

            # Convert arrival to datetime for downstream compatibility
            df['arrival'] = df['arrival'].apply(
                lambda x: (
                    datetime.strptime(str(x), '%H:%M:%S')
                    if isinstance(x, str) and ':' in x and len(str(x).split(':')) == 3
                    else x
                )
            )

        except Exception as e:
            print(f"WARNING parse_race_results timing: {race_ref}: {e}")
            return None

        df['race_ref'] = race_ref
        df['race_name'] = race_ref.split('/')[1] if '/' in race_ref else race_ref
        df.sort_values(by='result', inplace=True)

        return df

    except Exception as e:
        print(f"WARNING parse_race_results: {race_ref}: {e}")
        return None


# ---------------------------------------------------------------------------
# parse_race_metadata
# ---------------------------------------------------------------------------

def parse_race_metadata(soup, race_ref):
    """Parse race metadata (distance, parcours, etc.) from a race page.

    NEW PCS: ul.keyvalueList > li > div pairs.
    OLD PCS fallback: ul.infolist > li > div pairs.

    Output key names include trailing spaces/colons to match downstream
    column-rename logic in run_scraper().

    Parcours: extract p1-p5 from span class list like ['icon', 'profile', 'p3', 'mg_rp4'].
    Startlist quality: take first number from '872 (856)'.

    Parameters
    ----------
    soup : BeautifulSoup
    race_ref : str

    Returns
    -------
    dict or None
        Keys: 'race_ref', 'Date:', 'Avg. speed winner:', 'Distance: ',
              'Parcours type: ', 'ProfileScore: ', 'Vertical meters:',
              'Startlist quality score:', 'Won how: '.
    """
    try:
        diction = {'race_ref': race_ref}

        # Try new PCS layout first, fall back to old
        stage = soup.find('ul', class_='keyvalueList')
        if stage is None:
            stage = soup.find('ul', class_='infolist')
        if stage is None:
            print(f"WARNING parse_race_metadata: no infolist/keyvalueList for {race_ref}")
            return None

        # Build key -> value-div lookup from all li > div pairs
        kv = {}
        for li in stage.find_all('li'):
            divs = li.find_all('div')
            if len(divs) >= 2:
                key = divs[0].text.strip()
                kv[key] = divs[1]

        # Field definitions: PCS_key -> (parse_type, output_key)
        FIELDS = {
            'Date:':                     ('text',      'Date:'),
            'Avg. speed winner:':        ('float_kmh', 'Avg. speed winner:'),
            'Distance:':                 ('float_km',  'Distance: '),
            'Parcours type:':            ('parcours',  'Parcours type: '),
            'ProfileScore:':             ('int',       'ProfileScore: '),
            'Vertical meters:':          ('int',       'Vertical meters:'),
            'Startlist quality score:':  ('int_first', 'Startlist quality score:'),
            'Won how:':                  ('text',      'Won how: '),
        }

        for field_key, (parse_type, output_key) in FIELDS.items():
            val_div = kv.get(field_key)
            if val_div is None:
                diction[output_key] = np.nan
                continue
            try:
                raw = val_div.text.strip()
                if parse_type == 'text':
                    diction[output_key] = raw
                elif parse_type == 'float_km':
                    diction[output_key] = float(raw.replace('km', '').strip())
                elif parse_type == 'float_kmh':
                    diction[output_key] = float(raw.replace('km/h', '').strip())
                elif parse_type == 'int':
                    diction[output_key] = int(raw)
                elif parse_type == 'int_first':
                    # '872 (856)' -> 872
                    diction[output_key] = int(raw.split('(')[0].strip())
                elif parse_type == 'parcours':
                    span = val_div.find('span')
                    if span:
                        classes = span.get('class', [])
                        p_types = [c for c in classes if c in ('p1', 'p2', 'p3', 'p4', 'p5')]
                        if p_types:
                            diction[output_key] = p_types[0]
                        else:
                            # Fallback to last class (old format)
                            diction[output_key] = classes[-1] if classes else np.nan
                    else:
                        diction[output_key] = np.nan
            except (ValueError, IndexError, AttributeError) as e:
                print(f"WARNING parse_race_metadata field '{field_key}' for {race_ref}: {e}")
                diction[output_key] = np.nan

        return diction

    except Exception as e:
        print(f"WARNING parse_race_metadata: {race_ref}: {e}")
        return None


# ---------------------------------------------------------------------------
# parse_ttt_results
# ---------------------------------------------------------------------------

def parse_ttt_results(soup, race_ref):
    """Parse team time trial results from a race page.

    Selector path: tr.team for team ranking rows.

    Parameters
    ----------
    soup : BeautifulSoup
    race_ref : str

    Returns
    -------
    pd.DataFrame or None
        Columns: ['href', 'result', 'arrival', 'team',
                  'time_spent', 'time_to_first', 'race_ref']
    """
    try:
        team_ranking = soup.find_all('tr', class_='team')
        if not team_ranking:
            print(f"WARNING parse_ttt_results: no tr.team rows for {race_ref}")
            return None

        team_ranking_ls = []
        for row in team_ranking:
            tds = row.find_all('td')
            if len(tds) < 3:
                continue
            rank = tds[0].text.strip()
            a_tag = row.find('a')
            if a_tag is None:
                continue
            team = a_tag['href']
            arrival = tds[2].text.strip()

            # Handle doubled text (new PCS)
            if arrival and ':' in arrival:
                half = len(arrival) // 2
                if half > 0 and arrival[:half] == arrival[half:]:
                    arrival = arrival[:half]

            arrival = _normalize_time_string(arrival)

            team_ranking_ls.append({
                'result': rank,
                'team': team,
                'arrival': arrival,
            })

        if not team_ranking_ls:
            return None

        team_df = pd.DataFrame(team_ranking_ls)

        # Parse arrival to datetime for timing calculations
        try:
            team_df['arrival'] = team_df['arrival'].apply(
                lambda x: datetime.strptime(x, '%H:%M:%S')
            )
        except ValueError:
            try:
                team_df['arrival'] = team_df['arrival'].apply(
                    lambda x: datetime.strptime(x, '%M:%S')
                )
            except ValueError:
                print(f"WARNING parse_ttt_results: cannot parse arrival times for {race_ref}")
                return None

        team_df['time_spent'] = team_df['arrival'].apply(
            lambda x: int(timedelta(
                hours=x.hour, minutes=x.minute, seconds=x.second,
            ).total_seconds())
        )
        first_seconds = team_df.iloc[0]['time_spent']
        team_df['time_to_first'] = team_df['time_spent'] - first_seconds

        # Get riders from the page itself -- each team row may have rider
        # sub-rows, or there may be a startlist embedded.  We look for rider
        # <a> tags inside the same tbody, grouped by preceding team row.
        # If that fails the caller will need to fetch the startlist separately.
        rider_rows = []
        current_team = None
        tbody = soup.find('tbody')
        if tbody:
            for tr in tbody.find_all('tr'):
                if 'team' in (tr.get('class') or []):
                    a_tag = tr.find('a')
                    current_team = a_tag['href'] if a_tag else None
                elif current_team is not None:
                    a_tag = tr.find('a')
                    if a_tag:
                        rider_rows.append({
                            'team': current_team,
                            'href': a_tag['href'],
                        })

        if rider_rows:
            rider_df = pd.DataFrame(rider_rows)
            merged_df = team_df.merge(rider_df, on='team', how='left')
        else:
            # No inline riders found -- return team-level data with href=NaN
            merged_df = team_df.copy()
            merged_df['href'] = np.nan

        merged_df['race_ref'] = race_ref

        return merged_df[['href', 'result', 'arrival', 'team',
                          'time_spent', 'time_to_first', 'race_ref']]

    except Exception as e:
        print(f"WARNING parse_ttt_results: {race_ref}: {e}")
        return None

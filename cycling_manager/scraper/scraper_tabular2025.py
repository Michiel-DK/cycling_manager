from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import requests
import pandas as pd
import numpy as np
from cycling_manager.mongodb import check_birthyear_mongo_db, check_races_mongo_db
from cycling_manager.utils import convert_time
from cycling_manager.params import *
from cycling_manager.scraper.utils import *
import itertools
import os
import colored
from colored import stylize
from tqdm import tqdm
import pymongo


def scrape_participants(tour:str, year:int) -> list:
    
    ''' Function to scrape all participants of tour in a given year'''
    
    # define url for startlist
    url = f'https://www.procyclingstats.com/race/{tour}/{year}/startlist/startlist'
    print(stylize(f"scrape participants for {tour} - {year}", colored.fg("blue")))
    
    #scrape page
    response = make_request(url)
    if response is None:
        print(f"Failed to get data for {tour} - {year}")
        return []
    
    soup = BeautifulSoup(response, "html.parser")
    
    #get all_teams
    all_teams = soup.find('ul', class_='startlist_v4').find_all('li', class_=None)
    
    #loop over teams
    master_ls = []
    for t in all_teams:
        team = t.find("a", class_='team')['href']
        riders = t.find_all('li', class_='')
        for r in riders:
            dict = {}
            href = r.a['href']
            dict['rider'] = href.split('/')[-1]
            dict['team'] = team
            dict['href'] = href
            dict['tour'] = tour
            dict['year'] = int(year)
            master_ls.append(dict)
    
    return master_ls

def scrape_performance(rider:str, endpoint:str, year:int) -> list:
    
    """Function to scrape performance of participant in tour"""
    
    #set up
    print(stylize(f"scrape performance for {rider}", colored.fg("red")))
    
    base_url = 'https://www.procyclingstats.com/'
    url = base_url+endpoint+'/'+str(year)
    
    response = make_request(url)
    if response is None:
        print(f"Failed to get performance data for {rider}")
        return []
    
    soup = BeautifulSoup(response, "html.parser")
    
    result_ls = []
    
    #get general block for age and weight
    general_block = soup.find('div', class_='rdr-info-cont')
    split_span = general_block.find_all('span')[1].text.split(': ')
    
    try:
        height = float(split_span[2][:4])
    except:
        height = np.nan
    try:
        weight = float(split_span[1][:2])
    except:
        weight = np.nan
        
    stage_races = soup.find_all('tr', {'data-main': '0'})
    
    for o in stage_races:
        dict = {}
        o = o.find_all('td')
        
        race_ref = o[4].a['href']
        
        if 'https://www.procyclingstats.com/' in race_ref:
            race_ref = '/'.join(o[4].a['href'].split('/')[3:])
        
        if race_ref.split('/')[-1] == 'gc':
            pass
        elif race_ref.split('/')[-1] == 'kom':
            pass
        elif race_ref.split('/')[-1] == 'points':
            pass
        elif race_ref.split('/')[-1] == 'youth':
            pass
        
        else:
            dict['name'] = rider
            dict['year'] = str(year)
            dict['date'] = o[0].text
            dict['race_ref'] = race_ref
            dict['race_name'] = dict['race_ref'].split('/')[1]
            dict['result'] = o[1].text.replace('*', '')
            dict['weight'] = weight
            dict['height'] = height
            result_ls.append(dict)

    one_day_races = soup.find_all('tr', {'data-main': '1'})
        
    for o in one_day_races:
        dict = {}
        o = o.find_all('td')
        
        race_ref = o[4].a['href']
        if 'https://www.procyclingstats.com/' in race_ref:
            race_ref = '/'.join(o[4].a['href'].split('/')[3:]) 
                   
        if race_ref.split('/')[-1] == 'gc':
            pass
        elif race_ref.split('/')[-1] == 'kom':
            pass
        elif race_ref.split('/')[-1] == 'points':
            pass
        elif race_ref.split('/')[-1] == 'youth':
            pass
        
        else:
            dict['name'] = rider
            dict['year'] = str(year)
            dict['date'] = o[0].text
            dict['race_ref'] = race_ref
            dict['result'] = o[1].text.replace('*', '')
            dict['race_name'] = dict['race_ref'].split('/')[1]
            dict['weight'] = weight
            dict['height'] = height
            result_ls.append(dict)
            
    return result_ls


def clean_df(ls:list) -> pd.DataFrame:
    
    """Function to clean performance DF"""
    
    stage_s = list(np.arange(2,32,2))+list(np.arange(32,48,4))+[50]
    stage_s_i = list(np.arange(1,21,1))
    stage_s_dict = dict(zip(stage_s_i, stage_s[::-1]))
    
    df = pd.DataFrame(ls)
    
    #drop no results
    index_drop = df[df['result']==''].index
    dropped_df = df.drop(index_drop)
    
    #drop no dates -> no stages
    index_drop = dropped_df[dropped_df['date']==''].index
    dropped_df = dropped_df.drop(index_drop)
    
    try:
        dropped_df['date'] = pd.to_datetime(dropped_df['date'] + '.' + dropped_df['year'],dayfirst=True)
    except TypeError:
        pass
    
         
    dropped_df['result'] =  dropped_df['result'].replace('DNF', 0).replace('DNS', 0).replace('OTL', 0).replace('DSQ', 0).replace('DF', 0).replace('NR', 0).astype('int')
    
    dropped_df['points'] = dropped_df['result'].map(stage_s_dict).fillna('0').astype('int')
        
    print(stylize(f"clean df shape {dropped_df.shape}", colored.fg("yellow")))
    
    return dropped_df


def scrape_races(race_ls, general=False):
    
    """
    Scrapes riders per race and rider profile based on list of races:
    races_ls = list of races to scrape
    general = True to scrape rider meta-data
    """
    
    pd.options.mode.chained_assignment = None
    
    base_url = 'https://www.procyclingstats.com/'
    
    def scrape_race_riders(soup):
        """Parse race results from PCS HTML.

        Handles both old PCS layout (pre-2025) and new layout (2025+).
        Old: td.age.hide, td.time.ar > div.hide
        New: td.age, td.time.ar (plain text, doubled), td.ridername > a
        """
        all_results = soup.find('tbody').find_all('tr')
        riders_ls = []

        for row in all_results:
            tds = row.find_all('td')
            if len(tds) < 5:
                continue

            # Rank — always first td without a class
            rank_td = row.find('td', class_=None)
            if rank_td is None:
                continue
            try:
                rank = int(rank_td.text.strip())
            except ValueError:
                rank = 300

            # Rider href — try td.ridername first (new), fall back to first <a> (old)
            ridername_td = row.find('td', class_='ridername')
            if ridername_td and ridername_td.find('a'):
                href = ridername_td.find('a')['href']
            elif row.find('a'):
                href = row.find('a')['href']
            else:
                continue

            # Age — try 'age' class (new), fall back to 'age hide' (old)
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
                # New PCS (2025+): time text is doubled, e.g.:
                #   Winner:   "2:59:242:59:24"  → absolute time
                #   Same time:",,0:00"          → gap of 0
                #   Gap:      "0:290:29"        → gap
                # Old PCS: time is in div.hide
                hide_div = time_td.find('div', class_='hide')
                if hide_div:
                    arrival = hide_div.text.strip()
                else:
                    raw = time_td.text.strip()
                    if raw and raw not in ('..', ''):
                        if raw.startswith(',,'):
                            arrival = raw.replace(',', '').strip() or '0:00'
                        elif len(raw) > 3 and ':' in raw:
                            half = len(raw) // 2
                            if raw[:half] == raw[half:]:
                                arrival = raw[:half]
                            else:
                                arrival = raw
                        else:
                            arrival = raw

            if isinstance(arrival, str):
                arrival = arrival.replace('-', '')
                if len(arrival) == 4:
                    arrival = '0:0' + arrival
                elif len(arrival) == 5:
                    arrival = '0:' + arrival

            riders_ls.append({
                'href': href,
                'result': rank,
                'arrival': arrival,
                'age': age,
                'team': team,
            })

        df = pd.DataFrame(riders_ls)

        if len(df) == 0:
            return None

        df.dropna(subset=['arrival'], how='any', inplace=True)
        if len(df) == 0:
            return None

        # Parse arrival times to seconds
        def _parse_time_to_seconds(t):
            """Parse a time string like '2:59:24' or '0:29' to total seconds."""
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

        try:
            # Winner (rank 1) should have the absolute time
            winner_row = df[df['result'] == 1]
            if len(winner_row) == 0:
                winner_row = df.iloc[:1]

            winner_time_str = str(winner_row.iloc[0]['arrival'])
            winner_seconds = _parse_time_to_seconds(winner_time_str)

            if winner_seconds is None or winner_seconds == 0:
                # Old format: 2nd row has absolute time, winner had no time
                # Try the old approach
                df['arrival'] = df.arrival.apply(lambda x: datetime.strptime(str(x), '%H:%M:%S'))
                df['arrival'] = pd.to_datetime(df['arrival'])
                second = df.iloc[1]
                winner_seconds = int(timedelta(hours=second.arrival.hour, minutes=second.arrival.minute, seconds=second.arrival.second).total_seconds())

                df['time_spent'] = df.arrival.apply(lambda x: int(timedelta(hours=x.hour, minutes=x.minute, seconds=x.second).total_seconds()))
                df.loc[df.index[0], 'time_spent'] = winner_seconds
                df['time_spent'] = df['time_spent'].iloc[1:] + winner_seconds
                df.loc[df.index[0], 'time_spent'] = winner_seconds
                df['time_to_first'] = df['time_spent'] - winner_seconds
            else:
                # New format: winner has absolute time, rest have gaps
                df['time_to_first'] = df['arrival'].apply(lambda x: _parse_time_to_seconds(x) or 0)
                # Winner's time_to_first should be 0 (it's the absolute time, not a gap)
                df.loc[winner_row.index, 'time_to_first'] = 0
                df['time_spent'] = winner_seconds + df['time_to_first']

            # Convert arrival to datetime for compatibility with downstream code
            df['arrival'] = df['arrival'].apply(lambda x: datetime.strptime(str(x), '%H:%M:%S') if ':' in str(x) and len(str(x).split(':')) == 3 else np.nan)

        except Exception as e:
            print(f"Timing parse error for {race_ref}: {e}")
            return []

        df['race_ref'] = race_ref
        df['race_name'] = df['race_ref'].apply(lambda x: x.split('/')[1])
        df.sort_values(by='result', inplace=True)

        return df
    
    def scrape_race_profile(soup, race_ref):
        """Parse race metadata from PCS HTML.

        Handles both old layout (ul.infolist) and new layout (ul.keyvalueList).
        """
        diction = {'race_ref': race_ref}

        # Try new PCS layout first (ul.keyvalueList), fall back to old (ul.infolist)
        stage = soup.find('ul', class_='keyvalueList')
        if stage is None:
            stage = soup.find('ul', class_='infolist')
        if stage is None:
            return None

        # Build a key→value lookup from all li > div pairs
        kv = {}
        for li in stage.find_all('li'):
            divs = li.find_all('div')
            if len(divs) >= 2:
                key = divs[0].text.strip()
                kv[key] = divs[1]

        # Extract fields using the lookup
        # Output keys must match what scrape_races() and run_scraper() expect
        # (with trailing spaces/colons matching the old PCS column names)
        FIELDS = {
            'Date:': ('text', 'Date:'),
            'Avg. speed winner:': ('float_km_h', 'Avg. speed winner:'),
            'Distance:': ('float_km', 'Distance: '),
            'Parcours type:': ('parcours', 'Parcours type: '),
            'ProfileScore:': ('int', 'ProfileScore: '),
            'Vertical meters:': ('int', 'Vertical meters:'),
            'Startlist quality score:': ('int_first', 'Startlist quality score:'),
            'Won how:': ('text', 'Won how: '),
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
                elif parse_type == 'float_km_h':
                    diction[output_key] = float(raw.replace('km/h', '').strip())
                elif parse_type == 'int':
                    diction[output_key] = int(raw)
                elif parse_type == 'int_first':
                    # Handle "872 (856)" format — take first number
                    diction[output_key] = int(raw.split('(')[0].strip())
                elif parse_type == 'parcours':
                    # Extract p1-p5 from span class list like ['icon', 'profile', 'p3', 'mg_rp4']
                    span = val_div.find('span')
                    if span:
                        classes = span.get('class', [])
                        p_types = [c for c in classes if c in ('p1', 'p2', 'p3', 'p4', 'p5')]
                        if p_types:
                            diction[output_key] = p_types[0]
                        else:
                            # Fall back to last class (old format)
                            diction[output_key] = classes[-1] if classes else np.nan
                    else:
                        diction[output_key] = np.nan
            except (ValueError, IndexError, AttributeError):
                print(f"issue for {race_ref} in {field_key} scrape profile")
                diction[output_key] = np.nan

        return [diction]
        
    def scrape_rider_profile(rider_ls):
        
        """
        Scrapes rider metadata
        rider_ls = list of riders to scrape
        """
    
        general_ls = []
        
        for rider in tqdm(rider_ls):
            
            dict = {}
            
            url = base_url + 'rider/' + rider
            
            response = make_request(url)
            if response is None:
                print(f"Failed to get performance data for {rider}")
                return []
            
            soup = BeautifulSoup(response, 'html.parser')
            
            general_block = soup.find('div', class_='rdr-info-cont')
            if general_block:
                try:
                    split_span = general_block.find_all('span')[1].text.split(': ')
                    try:
                        weight = float(split_span[1][:2])
                    except:
                        weight = np.nan
                    try:
                        height = float(split_span[2][:4])
                    except:
                        height = np.nan
                    
                    dict['name'] = rider
                    dict['weight'] = weight
                    dict['height'] = height
                    
                    general_ls.append(dict)
                except:
                    print(f'general block issue for {rider}')
                    pass
            else:
                    print(f"no general for {rider}")
                    pass

        general_df = pd.DataFrame(general_ls)
        
        return general_df
    
    all_races_ls = []
    
    for race_ref in tqdm(race_ls):
    
        url = base_url + race_ref
        
        response = make_request(url)
        if response is None:
            return []
        
        soup = BeautifulSoup(response, 'html.parser')
    
        try:
            subset_df = scrape_race_riders(soup)

            extra_info_ls = scrape_race_profile(soup, race_ref)

            new_df = subset_df.merge(pd.DataFrame(extra_info_ls), on='race_ref').sort_values(by='result')
                
            new_df['name'] = new_df.href.apply(lambda x: x.split('/')[-1])
            
            try:
                new_df['Date:'] = pd.to_datetime(new_df['Date:'], infer_datetime_format=True)
            except:
                print(f"Date parsing failed for {race_ref}")

            new_df['year'] = new_df['Date:'].apply(lambda x: x.year)
                    
            all_races_ls.append(new_df)
            print(stylize(f"scraped all for {race_ref}", colored.fg("green")))
            
        except Exception as e:
            print(e)
            try:
                print(f'ttt issue for {race_ref}')
                subset_df = scrape_ttt(soup, base_url, race_ref)
                
                extra_info_ls = scrape_race_profile(soup)
                
                new_df = subset_df.merge(pd.DataFrame(extra_info_ls), on='race_ref').sort_values(by='result')
                
                new_df.dropna(subset='href', inplace=True)
                
                new_df['name'] = new_df.href.apply(lambda x: x.split('/')[-1])
                
                new_df['Date:'] = pd.to_datetime(new_df['Date:'], infer_datetime_format=True)
                
                new_df['year'] = new_df['Date:'].apply(lambda x: x.year)
            
                all_races_ls.append(new_df)
                
                print(stylize(f"scrape ttt {race_ref}", colored.fg("yellow")))
            except:
                print(stylize(f"issue for {race_ref}", colored.fg("red")))
    if len(all_races_ls) == 0:
        return []
        
    else:
            try:
                all_races_df = pd.concat(all_races_ls)[['href', 'result', 'arrival', 'age', 'team', 'time_spent',
                'time_to_first', 'race_ref', 'race_name', 'Date:', 'Distance: ',
                'Parcours type: ', 'ProfileScore: ', 'Vertical meters:',
                'Startlist quality score:', 'Won how: ', 'name', 'year']].rename(columns={'age':'birth_year'})
                
                all_races_df.columns = [x.strip() for x in all_races_df.columns]
                
                # merge age here !!
                
                all_races_df = all_races_df.reset_index(drop=True)
                
                if general == True:
                
                    riders_ls = all_races_df.name.unique()
                    
                    riders_df = pd.DataFrame(riders_ls, columns=['name'])
                    
                    mongo_df = check_birthyear_mongo_db(PRODUCTION_MONGO)
                    
                    mongo_df = mongo_df.groupby('name').min().reset_index()
                    
                    mongo_df.drop(columns='year', inplace=True)
                    
                    merged = riders_df.merge(mongo_df, how='left', on='name')
                    
                    to_scrape = merged[merged.height.isna()]
                    
                    to_scrape_ls = to_scrape.name.unique()
                            
                    general_df = scrape_rider_profile(to_scrape_ls)
                    
                    if len(general_df) == 0:
                        all_races_df = all_races_df.merge(merged, on='name', how='left')
                    
                    else:
                        merged_df = pd.concat([merged, general_df]).drop_duplicates()
                                
                        all_races_df = all_races_df.merge(merged_df, on='name', how='left')
                
                return all_races_df
            except:
                return []

def scrape_ttt(soup, base_url, race_ref):
    
    """
    Seperate function to scrape when race is TTT:
    soup = bs4 object
    base_url = procycling base_url
    race_ref = race reference
    """
    
    #get team rankings and append to dictionary
    team_ranking = soup.find_all('tr', class_='team')
    
    
    team_ranking_ls = []

    for i in team_ranking:
        rank = i.find('td').text
        team = i.find('a')['href']
        arrival = i.find_all('td')[2].text
        if len(arrival) == 4:
            arrival = '0:0'+arrival
        elif len(arrival) == 5:
            arrival = '0:'+arrival
        else:
            arrival
        dict = {}
        dict = {
            'result':rank,
            'team':team,
            'arrival':arrival
        }
        team_ranking_ls.append(dict)
        
        #set to dataframe and add columns for timing
    if len (team_ranking_ls)==0:
        print(stylize(f"empty df for {race_ref}", colored.fg("blue")))
        pass
    else:
        team_df = pd.DataFrame(team_ranking_ls)
        try:
            team_df['arrival'] = team_df.arrival.apply(lambda x: datetime.strptime(x, '%M:%S'))
        except ValueError as v:
            team_df['arrival'] = team_df.arrival.apply(lambda x: datetime.strptime(x, '%H:%M:%S'))
        team_df['time_spent'] = team_df.arrival.apply(lambda x: int(timedelta(minutes=x.minute, seconds=x.second).total_seconds()))
        first_seconds = team_df.iloc[0]['time_spent']
        team_df['time_to_first'] = team_df.time_spent.apply(lambda x: x-first_seconds)
            
            #get startlist to link riders to team
        startlist_url = base_url + race_ref + '/startlist'
        
        response = make_request(startlist_url)
        if response is None:
            print(f"Failed to get startlist for {race_ref}")
            return pd.DataFrame()  # Return empty DataFrame to handle error case
        
        #response = requests.get(startlist_url).content
        soup = BeautifulSoup(response, 'html.parser')
            
        start_list = soup.find_all('li', class_='team')

        team_dict = {}

        for i in start_list:
                team = i.find('a')['href']
                riders = i.find_all('a', class_='blue')
                riders = [x['href'] for x in riders]
                team_dict[team] = riders
            
            #set to df and change columns
        rider_df = pd.DataFrame(pd.DataFrame.from_dict(team_dict, orient='index').T.unstack()).reset_index().rename(columns={'level_0':'team', 0:'href'}).drop(columns='level_1')
        merged_df = team_df.merge(rider_df, on='team')
        merged_df['race_ref'] = race_ref
            
        return merged_df[['href', 'result', 'arrival', 'team', 'time_spent', 'time_to_first', 'race_ref']]


def run_scraper(race) -> pd.DataFrame:
    """Scrape a single race and return a 23-column DataFrame ready for DB insert."""

    all_races_df = scrape_races([race], general=True)

    if len(all_races_df) != 0:

        all_races_df['img_url'] = all_races_df['race_ref'].apply(lambda x: "_".join(x.split('/')[1:])+'.jpg')
        all_races_df['db_ref'] = all_races_df.name + all_races_df.race_ref

        all_races_df.rename(columns={'Distance:':'distance', 'Parcours type:':'parcours_type', 'ProfileScore:':"profile_score",
        'Vertical meters:':'vert_meters', 'Startlist quality score:':'startlist_quality', 'Won how:':'won_how', 'Date:':'date'}, inplace=True)

        all_races_df = clean_df(all_races_df)

        all_races_df['points'] = all_races_df['points'].astype('float')
        all_races_df['profile_score'] = all_races_df['profile_score'].astype('float')
        all_races_df['startlist_quality'] = all_races_df['startlist_quality'].astype('float')

        all_races_df = all_races_df[['name', 'year', 'date', 'race_ref', 'race_name', 'result', 'weight',
        'height', 'birth_year','points', 'href', 'arrival', 'team', 'time_spent',
        'time_to_first', 'distance', 'parcours_type', 'profile_score',
        'vert_meters', 'startlist_quality', 'won_how', 'img_url','db_ref']]

        return all_races_df
    else:
        return []


def get_races(tours: list, years: list, collection_name=None) -> list:
    """Full scrape pipeline: startlist → rider seasons → unique race refs not yet in DB.

    1. scrape_participants(tour, year) for each tour/year combo
    2. scrape_performance(rider, href, year) for each rider → all their races that year
    3. clean_df() → deduplicate
    4. check_races_mongo_db() → filter out races already in DB

    Returns list of race_ref strings to scrape with run_scraper().
    """
    if collection_name is None:
        collection_name = os.getenv('MONGO_TABULAR_PRODUCTION', 'tabular_production_fixed')

    # Step 1: Get participants for each tour/year
    participants_ls = []
    for y, t in list(itertools.product(years, tours)):
        participants_ls.append(scrape_participants(t, y))

    participants_df = pd.DataFrame(list(itertools.chain(*participants_ls)))

    if len(participants_df) == 0:
        print(f"No participants found for {tours} {years}")
        return []

    print(stylize(f"Found {len(participants_df)} riders across {len(tours)} tours", colored.fg("blue")))

    # Step 2: Get full season performance for each rider
    performance_ls = []
    for index, row in tqdm(participants_df.iterrows(), total=len(participants_df), desc="Scraping rider seasons"):
        performance = scrape_performance(row['rider'], row['href'], row['year'])
        performance_ls.append(performance)

    performance_clean = clean_df(list(itertools.chain(*performance_ls)))

    if len(performance_clean) == 0:
        print("No performance data found")
        return []

    performance_clean.drop_duplicates(inplace=True)
    performance_clean['img_url'] = performance_clean['race_ref'].apply(lambda x: "_".join(x.split('/')[1:])+'.jpg')
    performance_clean['db_ref'] = performance_clean.name + performance_clean.race_ref

    # Step 3: Filter out races already in DB
    races_to_scrape = check_races_mongo_db(performance_clean, 'race_ref', collection_name)

    print(stylize(f"Unique races to scrape: {len(set(races_to_scrape))} (already in DB filtered out)", colored.fg("yellow")))

    return races_to_scrape


def scrape_and_insert(races_to_scrape: list, collection_name: str, dry_run: bool = False):
    """Scrape a list of race_refs, normalize, validate, dedup, and insert only if clean.

    Flow per race:
      scrape → normalize → validate → if warnings: hold for review, else: dedup → insert

    Records that fail validation are saved to 'scrape_review.csv' for manual inspection.
    """
    from cycling_manager.scraper.validation import normalize_scraped_data, validate_and_report
    from cycling_manager.scraper.db_checks import dedup_against_db, check_image_sync

    if dry_run:
        print(stylize("DRY RUN MODE — will NOT insert into MongoDB", colored.fg("yellow")))

    all_scraped = []
    all_inserted = []
    held_for_review = []
    import time

    for r in tqdm(races_to_scrape, desc="Scraping races"):

        merged = run_scraper(r)

        if len(merged) != 0:
            merged = normalize_scraped_data(merged)
            all_scraped.append(merged)

            # Validate this race's data
            report = validate_and_report(merged, verbose=False)

            if dry_run:
                status = "WARN" if report['warnings'] else "OK"
                print(stylize(f"[dry-run] {status} {r} — {merged.shape[0]} records", colored.fg("yellow" if report['warnings'] else "green")))
                continue

            if report['warnings']:
                # Don't insert — hold for review
                warning_cols = [w['column'] for w in report['warnings']]
                print(stylize(f"HELD {r} — warnings on {warning_cols}. Not inserted.", colored.fg("red")))
                merged['_held_reason'] = str(warning_cols)
                held_for_review.append(merged)
            else:
                # Passed validation — dedup and insert
                merged, dedup_report = dedup_against_db(merged, collection_name=collection_name)

                if len(merged) > 0:
                    client = pymongo.MongoClient("mongodb://mongo_admin:mongo_admin@localhost:27017")
                    db = client.cycling_db
                    collection = db[collection_name]
                    collection.insert_many(merged.to_dict('records'))
                    all_inserted.append(merged)
                    print(stylize(f"inserted {merged.shape[0]} records for {r}", colored.fg("green")))
                    time.sleep(3)
        else:
            print(f'no data for {r}')

    # Session summary
    print(f"\n{'='*60}")
    print(f"SCRAPE SESSION SUMMARY")
    print(f"{'='*60}")
    print(f"  Races scraped:  {len(all_scraped)}")
    print(f"  Races inserted: {len(all_inserted)}")
    print(f"  Races held:     {len(held_for_review)}")

    if all_scraped:
        all_df = pd.concat(all_scraped, ignore_index=True)
        print(f"  Total records:  {len(all_df)}")
        validate_and_report(all_df, verbose=True)
        sync_report = check_image_sync(all_df)

        if sync_report['missing_both']:
            print(f"\nTo scrape missing images, run:")
            print(f"  python -m cycling_manager.scraper.scraper_img")

    if held_for_review:
        review_df = pd.concat(held_for_review, ignore_index=True)
        review_path = 'scrape_review.csv'
        review_df.to_csv(review_path, index=False)
        print(stylize(f"\n{len(review_df)} records held for review → {review_path}", colored.fg("red")))
        print(f"Inspect the file, fix issues, then re-run with:")
        print(f"  python -m cycling_manager.scraper.scraper_tabular2025 --from-csv {review_path}")
    else:
        print("\n  All races passed validation.")

    return all_scraped


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Scrape race data from ProcyclingStats',
        epilog="""
Examples:
  # Scrape full tour (startlist → rider seasons → all new race data)
  python -m cycling_manager.scraper.scraper_tabular2025 --tour vuelta-a-espana --year 2025

  # Dry run (don't insert into MongoDB)
  python -m cycling_manager.scraper.scraper_tabular2025 --tour tour-de-france --year 2025 --dry-run

  # Single race
  python -m cycling_manager.scraper.scraper_tabular2025 --race race/paris-roubaix/2026/result

  # Batch from CSV
  python -m cycling_manager.scraper.scraper_tabular2025 --from-csv races_to_check.csv
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Modes (mutually exclusive)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tour', type=str, help='Tour name (e.g. vuelta-a-espana, tour-de-france, giro-d-italia)')
    mode.add_argument('--race', type=str, help='Single race ref (e.g. race/tour-de-france/2025/stage-1)')
    mode.add_argument('--from-csv', type=str, help='CSV file with race_ref column')

    parser.add_argument('--year', type=int, default=2025, help='Year to scrape (used with --tour)')
    parser.add_argument('--dry-run', action='store_true', help='Scrape and validate but do NOT insert into MongoDB')
    parser.add_argument('--collection', type=str, default=None,
                        help=f'MongoDB collection (default: env MONGO_TABULAR_PRODUCTION or tabular_production_fixed)')

    args = parser.parse_args()

    collection_name = args.collection or os.getenv('MONGO_TABULAR_PRODUCTION', 'tabular_production_fixed')

    try:
        # Mode 1: Full tour scrape
        if args.tour:
            print(f"\n{'='*60}")
            print(f"SCRAPING TOUR: {args.tour} {args.year}")
            print(f"Collection: {collection_name}")
            print(f"{'='*60}\n")

            races_to_scrape = get_races([args.tour], [args.year], collection_name=collection_name)

            if races_to_scrape:
                scrape_and_insert(races_to_scrape, collection_name, dry_run=args.dry_run)
            else:
                print("No new races to scrape.")

        # Mode 2: Single race
        elif args.race:
            print(f"\nScraping single race: {args.race}")
            scrape_and_insert([args.race], collection_name, dry_run=args.dry_run)

        # Mode 3: Batch from CSV
        elif args.from_csv:
            print(f"\nLoading races from: {args.from_csv}")
            csv_df = pd.read_csv(args.from_csv)

            if 'race_ref' in csv_df.columns:
                race_list = csv_df['race_ref'].unique().tolist()
            else:
                # Try to clean and extract race_refs
                performance_clean = clean_df(csv_df)
                race_list = check_races_mongo_db(performance_clean, 'race_ref', collection_name)

            print(f"Races to scrape: {len(race_list)}")
            scrape_and_insert(race_list, collection_name, dry_run=args.dry_run)

    except Exception as e:
        import traceback, sys
        traceback.print_exc()
    finally:
        if 'SESSION' in globals():
            SESSION.close()
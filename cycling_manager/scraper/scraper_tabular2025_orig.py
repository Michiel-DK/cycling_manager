from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import requests
import pandas as pd
import numpy as np
from cycling_manager.scraper.scraper import scrape_participants
from cycling_manager.preprocessing.preprocess import get_data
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

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}



def scrape_participants(tour:str, year:int) -> list:
    
    ''' Function to scrape all participants of tour in a given year'''
    
    # define url for startlist
    url = f'https://www.procyclingstats.com/race/{tour}/{year}/startlist/startlist'
    print(stylize(f"scrape participants for {tour} - {year}", colored.fg("blue")))
    
    #scrape page
    response = requests.get(url, headers=HEADERS, timeout=30).content
    if response is None:
        print(f"Failed to get data for {tour} - {year}")
        return []
    
    soup = BeautifulSoup(response, "html.parser")
    
    #get all_teams
    all_teams = soup.find('ul', class_='startlist_v4').find_all('li', class_=None)
    
    #import ipdb;ipdb.set_trace()
    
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
    
    response = requests.get(url, headers=HEADERS, timeout=30).content
    if response is None:
        print(f"Failed to get performance data for {rider}")
        return []
    
    soup = BeautifulSoup(response, "html.parser")
    
    result_ls = []
    
    #get general block for age and weight
    
    general_block = soup.find('div', class_='page-content')
    split_span = general_block.find_all('ul', class_='list')[2].find_all('div')
    
    # general_block = soup.find('div', class_='rdr-info-cont')
    # split_span = general_block.find_all('span')[1].text.split(': ')
    
    try:
        #height = float(split_span[2][:4])
        height = float(split_span[-2].text)
    except:
        height = np.nan
    try:
        #weight = float(split_span[1][:2])
        weight = float(split_span[1].text)
    except:
        weight = np.nan
        
    #stage_races = soup.find_all('tr', {'data-main': '0'})
    stage_races = soup.find_all('tr', class_='stage')
    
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

    #one_day_races = soup.find_all('tr', {'data-main': '1'})
    one_day_races = soup.find_all('tr', class_='main')

        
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
        
        """
        scrapes riders per race
        soup = bs4 object
        """
        
        #scrape individual performances
                        
        all_results = soup.find('tbody').find_all('tr')
        
        riders_ls = []

        for row in all_results:
            if len(row) <= 2:
                ## CORRECTION FOR DISQUALIFIED
                pass
            else:
                #row = rider.find_all('td')
                #print(row)
                rank = row.find('td', class_=None).text

                href = row.find('a')['href']
                if row.find('td', class_='time ar').find('span', class_="hide") and len(row.find('td', class_='time ar').find('span', class_="hide"))!=0:
                    arrival = row.find('td', class_='time ar').find('span', class_="hide").text
                    
                    ##correction for -
                    if '-' in arrival:
                        print(f'removed - in {href}')
                        arrival = arrival.replace('-', '')
                    
                    if len(arrival) == 4:
                        arrival = '0:0'+arrival
                    elif len(arrival) == 5:
                        arrival = '0:'+arrival
                else:
                    arrival = row.find('td', class_='time ar').contents
                    if len(arrival) == 0:
                            arrival = np.nan
                    elif len(arrival) == 1:
                                arrival = np.nan
                    else:
                        arrival = arrival[0].text
    
                # uci = row.find_all('td', class_=None)[-2].text
                # if len(uci) == 0:
                #     uci = 0
                age = row.find('td', class_='age').text
                try:
                    team = row.find('td', class_='cu600').a['href']
                except:
                    team = np.nan
                
                try:
                    rank = int(rank)
                except:
                    rank = 300
                
                rider_dict = {}
                rider_dict['href'] = href
                rider_dict['result'] = rank
                rider_dict['arrival'] = arrival
                #rider_dict['uci'] = uci
                rider_dict['age'] = age
                rider_dict['team'] = team
                                                
                riders_ls.append(rider_dict)
        
        #put in df
        df = pd.DataFrame(riders_ls)
        
        if len(df) != 0:
            df.dropna(subset=['arrival'], how='any', inplace=True)
            
            #check if datatime
            if pd.api.types.is_datetime64_ns_dtype(df.arrival):
                pass
            
            else:
                try:
                    df['arrival'] = df.arrival.apply(lambda x: datetime.strptime(x, '%H:%M:%S'))
                except:
                    
                    if ',' in df.arrival.iloc[0]:
                        df['arrival'] = df.arrival.apply(lambda x: x.split(',')[0])
                    
                    if '.' in df.arrival.iloc[0]:
                        df['arrival'] = df.arrival.apply(lambda x: x.replace('.', ':'))
                        #df['arrival'] = df.arrival.apply(lambda x: datetime.strptime(x, '%M:%S'))
                        df['arrival'] = df.arrival.apply(convert_time)
                        
                    
                else:
                    import ipdb, traceback, sys
                    extype, value, tb = sys.exc_info()
                    traceback.print_exc()
                    ipdb.post_mortem(tb)  
                
                #fix timings
            try:
                df['arrival'] = pd.to_datetime(df['arrival'])
                subset_df = df.iloc[1:]
                arrival_first = subset_df.arrival.iloc[0]
                arrival_first_seconds = int(timedelta(hours=arrival_first.hour, minutes=arrival_first.minute, seconds=arrival_first.second).total_seconds())
                first_df = df.iloc[0]
                first_df['time_spent'] = arrival_first_seconds
                first_df['time_to_first'] = 0
                subset_df['time_spent'] = subset_df.arrival.apply(lambda x: int(timedelta(hours=x.hour, minutes=x.minute, seconds=x.second).total_seconds()))
                subset_df['time_spent'] = subset_df['time_spent'] + arrival_first_seconds
                #subset_df['time_to_first'] = subset_df.time_spent.apply(lambda x: x - arrival_first_seconds)
                subset_df['time_to_first'] = subset_df.time_spent - arrival_first_seconds
                subset_df['race_ref']= race_ref
            except:
                print(f"Subset error for {race_ref}")
                
            # combine dfs
            subset_df = pd.concat([subset_df, pd.DataFrame(first_df).T])
            subset_df['race_ref'] = race_ref
            subset_df['race_name'] = subset_df['race_ref'].apply(lambda x: x.split('/')[1])
            subset_df.sort_values(by='result')

            return subset_df
        
        else:
            pass
    
    def scrape_race_profile(soup):
        
        """
        Scrapes metadate per race
        soup = bs4 object
        """
        
        diction = {}
        extra_info_ls = []
        stage = soup.find('ul', class_='list')
        if stage == None:
            pass
        
        else:
            #stage = stage.find_all('li')

            diction['race_ref'] = race_ref
            
            # try:
            #     dict[stage[0].find_all('div')[0].text] = stage[0].find_all('div')[1].text
            # except:
            #     print(f'date issue for {race_ref}')
            # #get speed
            # # try:
            # #     dict[stage[2].find_all('div')[0].text] = float(stage[2].find_all('div')[1].text.strip(' km/h'))
            # # except ValueError:
            # #     dict[stage[2].find_all('div')[0].text] = np.nan
            
            # #get distance
            # try:
            #     dict[stage[5].find_all('div')[0].text.strip()] = float(stage[4].find_all('div')[1].text.strip(' km'))
            # except ValueError:
            #     dict[stage[5].find_all('div')[0].text.strip()] = np.nan
            # #get parcours type
            # try:
            #     dict[stage[8].find_all('div')[0].text.strip()] = stage[7].find_all('div')[1].span['class'][-1]
            # except (ValueError, TypeError):
            #     dict[stage[8].find_all('div')[0].text.strip()] = np.nan
            # #get profile score
            # try:
            #     dict[stage[9].find_all('div')[0].text.strip()] = int(stage[8].find_all('div')[1].text)
            # except (ValueError, IndexError):
            #     dict['ProfileScore:'] = np.nan
            # #get vert meters
            # try:
            #     dict[stage[10].find_all('div')[0].text.strip()] = int(stage[9].find_all('div')[1].text)
            # except (ValueError, IndexError):
            #     dict['Vert. meters:'] = np.nan
            # #get startlist
            # try:
            #     dict[stage[14].find_all('div')[0].text.strip()] = int(stage[13].find_all('div')[1].text)
            # except (ValueError, IndexError):
            #     dict['Startlist quality score:'] = np.nan
            # #get won how
            # try:
            #     dict[stage[15].find_all('div')[0].text]= stage[14].find_all('div')[1].text
            # except (ValueError, IndexError):
            #     dict['Won how:'] = np.nan
            
            #date
            for i in ['Date:  ','Avg. speed winner: ', 'Distance: ', 'Parcours type: ', 'ProfileScore: ','Vertical meters: ', 'Startlist quality score: ', 'Won how: ']:
                try:
                    if i == 'Distance: ':
                        diction[i] = float(stage.find('div', text=i).find_next_sibling().text.strip(' km'))
                    
                    elif i == 'Parcours type: ':
                        diction[i] = stage.find('div', text=i).find_next_sibling().span['class'][-1]
                    
                    elif i == 'Avg. speed winner: ':
                        diction[i] = float(stage.find('div', text=i).find_next_sibling().text.strip(' km/h'))
                    
                    elif i == 'Won how: ' or i =='Date:  ':
                        diction[i] = stage.find('div', text=i).find_next_sibling().text
                        
                    elif i =='ProfileScore: ' or i=='Vertical meters: ' :
                        diction[i] = int(stage.find('div', text=i).find_next_sibling().text.strip())
                    elif i == 'Startlist quality score: ':
                        diction[i] = int(stage.find('div', text=i).find_next_sibling().text.split()[0])
                except:
                    diction[i] = np.nan
            extra_info_ls.append(diction)
                        
            return extra_info_ls
        
    def scrape_rider_profile(rider_ls):
        
        """
        Scrapes rider metadata
        rider_ls = list of riders to scrape
        """
    
        general_ls = []
        
        for rider in tqdm(rider_ls):
            
            dict = {}
            
            url = base_url + 'rider/' + rider
            
            response = requests.get(url, headers=HEADERS, timeout=30).content
            if response is None:
                print(f"Failed to get performance data for {rider}")
                return []
            
            soup = BeautifulSoup(response, 'html.parser')
            
               #get general block for age and weight
    
            general_block = soup.find('div', class_='page-content')
            
            if general_block:
                try:
            
                    split_span = general_block.find_all('ul', class_='list')[2].find_all('div')
                    
                    # general_block = soup.find('div', class_='rdr-info-cont')
                    # split_span = general_block.find_all('span')[1].text.split(': ')
                    
                    try:
                        #height = float(split_span[2][:4])
                        height = float(split_span[-2].text)
                    except:
                        height = np.nan
                    try:
                        #weight = float(split_span[1][:2])
                        weight = float(split_span[1].text)
                    except:
                        weight = np.nan
                    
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

            
            # general_block = soup.find('div', class_='rdr-info-cont')
            # if general_block:
            #     try:
            #         split_span = general_block.find_all('span')[1].text.split(': ')
            #         try:
            #             weight = float(split_span[1][:2])
            #         except:
            #             weight = np.nan
            #         try:
            #             height = float(split_span[2][:4])
            #         except:
            #             height = np.nan
                    
            #         dict['name'] = rider
            #         dict['weight'] = weight
            #         dict['height'] = height
                    
            #         general_ls.append(dict)
            #     except:
            #         print(f'general block issue for {rider}')
            #         pass
            # else:
            #         print(f"no general for {rider}")
            #         pass

        general_df = pd.DataFrame(general_ls)
        
        return general_df
    
    all_races_ls = []
    
    for race_ref in tqdm(race_ls):
    
        url = base_url + race_ref
        
        response = requests.get(url, headers=HEADERS, timeout=30).content
        if response is None:
            return []
        
        soup = BeautifulSoup(response, 'html.parser')
    
        try:
            subset_df = scrape_race_riders(soup)
            
            extra_info_ls = scrape_race_profile(soup)
            
            new_df = subset_df.merge(pd.DataFrame(extra_info_ls), on='race_ref').sort_values(by='result')

            new_df.columns = new_df.columns.str.replace(r'\s+', ' ', regex=True).str.strip()

            new_df['name'] = new_df.href.apply(lambda x: x.split('/')[-1])
            
            try:
                new_df['Date:'] = pd.to_datetime(new_df['Date:'], infer_datetime_format=True)
            except:
                import ipdb;ipdb.set_trace()
            
            new_df['year'] = new_df['Date:'].apply(lambda x: x.year)
            
            new_df['Won how:'] = new_df['Won how:'].replace('-', np.nan)
                    
            all_races_ls.append(new_df)
            print(stylize(f"scraped all for {race_ref}", colored.fg("green")))
            
        except Exception as e:
            print(e)
            import ipdb, traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            ipdb.post_mortem(tb)
                
            try:
                print('ttt')
                import ipdb;ipdb.set_trace()
                subset_df = scrape_ttt(soup, base_url, race_ref)
                
                extra_info_ls = scrape_race_profile(soup)
                
                new_df = subset_df.merge(pd.DataFrame(extra_info_ls), on='race_ref').sort_values(by='result')
                
                new_df.dropna(subset='href', inplace=True)
                
                new_df.columns = new_df.columns.str.replace(r'\s+', ' ', regex=True).str.strip()
                
                new_df['name'] = new_df.href.apply(lambda x: x.split('/')[-1])
                
                new_df['Date:'] = pd.to_datetime(new_df['Date:'], infer_datetime_format=True)
                
                new_df['year'] = new_df['Date:'].apply(lambda x: x.year)
                
                new_df['Won how:'] = new_df['Won how:'].replace('-', np.nan)
            
                all_races_ls.append(new_df)
                
                print(stylize(f"scrape ttt {race_ref}", colored.fg("yellow")))
            except:
                print(stylize(f"issue for {race_ref}", colored.fg("red")))
                # import ipdb, traceback, sys
                # extype, value, tb = sys.exc_info()
                # traceback.print_exc()
                # ipdb.post_mortem(tb)
                
    if len(all_races_ls) == 0:
        return []
    
    else:
        try:

            all_races_df = pd.concat(all_races_ls)[['href', 'result', 'arrival', 'age', 'team', 'time_spent',
            'time_to_first', 'race_ref', 'race_name', 'Date:', 'Distance:',
            'Parcours type:', 'ProfileScore:', 'Vertical meters:',
            'Startlist quality score:', 'Won how:', 'name', 'year']].rename(columns={'age':'birth_year'})
            
            all_races_df.columns = [x.strip() for x in all_races_df.columns]
            
            # merge age here !!
            
            all_races_df = all_races_df.reset_index(drop=True)
            
            #import ipdb;ipdb.set_trace()
            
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
                
                merged_df = pd.concat([merged, general_df]).drop_duplicates()
                        
                all_races_df = all_races_df.merge(merged_df, on='name', how='left')
                
                #import ipdb;ipdb.set_trace()
            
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
    
   # import ipdb;ipdb.set_trace()
    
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
        
        response = requests.get(startlist_url, headers=HEADERS, timeout=30).content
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


def get_races(tours:list, years:list)-> pd.DataFrame:
    
    """Function to run whole scraper"""
    
    #get list of participants for every year/tour
    participants_ls = []
    for y, t in list(itertools.product(years, tours)):

        participants_ls.append(scrape_participants(t, y))
    
    participants_df = pd.DataFrame(list(itertools.chain(*participants_ls)))
            
    # get performance every participant
    performance_ls = []
    for index, row in participants_df.iterrows():
        performance = scrape_performance(row['rider'], row['href'], row['year'])
        performance_ls.append(performance)
    
    performance_clean = clean_df(list(itertools.chain(*performance_ls)))
        
    performance_clean.drop_duplicates(inplace=True)
    
    performance_clean['img_url'] = performance_clean['race_ref'].apply(lambda x: "_".join(x.split('/')[1:])+'.jpg')
    performance_clean['db_ref'] = performance_clean.name + performance_clean.race_ref
    
    races_to_scrape = check_races_mongo_db(performance_clean, 'race_ref', PRODUCTION_MONGO)    
    
    print(stylize(f"json to scrape {len(set(races_to_scrape))}", colored.fg("yellow")))
    
    return races_to_scrape

def run_scraper(race)-> pd.DataFrame:
        
    all_races_df = scrape_races([race], general=True)
    if len(all_races_df) != 0:
        
        all_races_df['img_url'] = all_races_df['race_ref'].apply(lambda x: "_".join(x.split('/')[1:])+'.jpg')
        all_races_df['db_ref'] = all_races_df.name + all_races_df.race_ref
        
        all_races_df.rename(columns={'Distance:':'distance', 'Parcours type:':'parcours_type', 'ProfileScore:':"profile_score",\
        'Vertical meters:':'vert_meters', 'Startlist quality score:':'startlist_quality', 'Won how:':'won_how', 'Date:':'date'}, inplace=True)
        
        all_races_df = clean_df(all_races_df)
        
        all_races_df['points'] = all_races_df['points'].astype('float')
        all_races_df['profile_score'] = all_races_df['profile_score'].astype('float')
        all_races_df['startlist_quality'] = all_races_df['startlist_quality'].astype('float')
        
        #import ipdb;ipdb.set_trace()
        
        all_races_df = all_races_df[['name', 'year', 'date', 'race_ref', 'race_name', 'result', 'weight',
        'height', 'birth_year','points', 'href', 'arrival', 'team', 'time_spent',
        'time_to_first', 'distance', 'parcours_type', 'profile_score',
        'vert_meters', 'startlist_quality', 'won_how', 'img_url','db_ref']]

        return all_races_df
    else:
        return []
    
if __name__ == '__main__':
    try:
        races_to_scrape = get_races(['vuelta-a-espana'], [2025])
        #race_ls = ['vuelta-a-espana']
        #merged = run_scraper(race_ls, [2024])
        #import ipdb;ipdb.set_trace()
        
        
        #df_races = pd.DataFrame(races_to_scrape, columns=['race_ref'])
        
        #from cycling_manager.mongodb import check_races_mongo_db
        
        #races_to_scrape = check_races_mongo_db(df_races, 'race_ref', 'tabular_production_fixed')
        
        #races_to_scrape = ['race/tour-de-france/2025/stage-5', 'race/tour-de-france/2025/stage-13', 'race/tour-of-denmark/2025/stage-3', 'race/tour-de-pologne/2025/stage-7']

        #races_to_scrape=['race/tour-de-pologne/2025/stage-7','race/tour-de-pologne/2025/stage-6']
        for r in races_to_scrape[::-1]:
            merged = run_scraper(r)

            if len(merged) != 0:
                try:
                        client = pymongo.MongoClient("mongodb://mongo_admin:mongo_admin@localhost:27017")
                        db = client.cycling_db
                        collection = db[f"{PRODUCTION_MONGO}"]
                        #collection = db.scraper_test
                        collection.insert_many(merged.to_dict('records'))
                        print(stylize(f"updated mongo_db {merged.shape}", colored.fg("green")))
                        import time;time.sleep(5)
                except:
                    print(stylize(f"Insert error", colored.fg("cyan")))
            else:
                    print(f'passed for {r}')
                    pass
                
            
    except Exception as e:
        import ipdb, traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()
        ipdb.post_mortem(tb)
    finally:
        # Close the session and client connections
        if 'SESSION' in globals():
            SESSION.close()
        if 'client' in locals():
            client.close()
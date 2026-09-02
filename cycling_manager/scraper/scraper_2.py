from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import requests
import pandas as pd
import numpy as np
from cycling_manager.scraper import scrape_participants
from cycling_manager.preprocess import get_data
import itertools
import os
import colored
from colored import stylize
from tqdm import tqdm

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
            #row = rider.find_all('td')
            #print(row)
            rank = row.find('td', class_=None).text

            href = row.find('a')['href']
            
            if row.find('td', class_='time ar').find('div', class_="hide"):
                arrival = row.find('td', class_='time ar').find('div', class_="hide").text
                if len(arrival) == 4:
                    arrival = '0:0'+arrival
                elif len(arrival) == 5:
                    arrival = '0:'+arrival
            else:
                arrival = row.find('td', class_='time ar').contents[0].text
                if len(arrival) == 1:
                    arrival = np.nan
            uci = row.find_all('td', class_=None)[-2].text
            if len(uci) == 0:
                uci = 0
            age = row.find('td', class_='age hide').text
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
            df['arrival'] = df.arrival.apply(lambda x: datetime.strptime(x, '%H:%M:%S'))
            
            #fix timings
            
            subset_df = df.iloc[1:]
            arrival_first = df.arrival.iloc[0]
            arrival_first_seconds = int(timedelta(hours=arrival_first.hour, minutes=arrival_first.minute, seconds=arrival_first.second).total_seconds())
            first_df = df.iloc[0]
            first_df['time_spent'] = arrival_first_seconds
            first_df['time_to_first'] = 0
            subset_df['time_spent'] = subset_df.arrival.apply(lambda x: int(timedelta(hours=x.hour, minutes=x.minute, seconds=x.second).total_seconds())+arrival_first_seconds)
            subset_df['time_to_first'] = subset_df.time_spent.apply(lambda x: x - arrival_first_seconds)
            
            
            # combine dfs
            subset_df = pd.concat([subset_df, pd.DataFrame(first_df).T])
            subset_df['race_ref'] = race_ref
            subset_df.sort_values(by='result')
            
            return subset_df
        
        else:
            pass
    
    def scrape_race_profile(soup):
        
        """
        Scrapes metadate per race
        soup = bs4 object
        """
        
        dict = {}
        extra_info_ls = []
        stage = soup.find('ul', class_='infolist')
        
        if stage == None:
            pass
        
        else:
            stage = stage.find_all('li')
            
            
            
            dict['race_ref'] = race_ref
            
            try:
                dict[stage[0].find_all('div')[0].text] = stage[0].find_all('div')[1].text
            except:
                print(f'date issue for {race_ref}')
            #get speed
            # try:
            #     dict[stage[2].find_all('div')[0].text] = float(stage[2].find_all('div')[1].text.strip(' km/h'))
            # except ValueError:
            #     dict[stage[2].find_all('div')[0].text] = np.nan
            #get distance
            try:
                dict[stage[4].find_all('div')[0].text.strip()] = float(stage[4].find_all('div')[1].text.strip(' km'))
            except ValueError:
                dict[stage[4].find_all('div')[0].text.strip()] = np.nan
            #get parcours type
            try:
                dict[stage[7].find_all('div')[0].text.strip()] = stage[7].find_all('div')[1].span['class'][-1]
            except (ValueError, TypeError):
                dict[stage[7].find_all('div')[0].text.strip()] = np.nan
            #get profile score
            try:
                dict[stage[8].find_all('div')[0].text.strip()] = int(stage[8].find_all('div')[1].text)
            except (ValueError, IndexError):
                dict['ProfileScore:'] = np.nan
            #get vert meters
            try:
                dict[stage[9].find_all('div')[0].text.strip()] = int(stage[9].find_all('div')[1].text)
            except (ValueError, IndexError):
                dict['Vert. meters:'] = np.nan
            #get startlist
            try:
                dict[stage[13].find_all('div')[0].text.strip()] = int(stage[13].find_all('div')[1].text)
            except (ValueError, IndexError):
                dict['Startlist quality score:'] = np.nan
            #get won how
            try:
                dict[stage[14].find_all('div')[0].text]= stage[14].find_all('div')[1].text
            except (ValueError, IndexError):
                dict['Won how:'] = np.nan

            extra_info_ls.append(dict)
            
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
            
            response = requests.get(url).content
            soup = BeautifulSoup(response, 'html.parser')
            
            general_block = soup.find('div', class_='rdr-info-cont')
            if general_block:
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
            else:
                print(f"no general for {rider}")
                pass
            


        
        general_df = pd.DataFrame(general_ls)
        
        return general_df
    
    all_races_ls = []
    
    for race_ref in tqdm(race_ls):
    
        url = base_url + race_ref
        
        response = requests.get(url).content
        soup = BeautifulSoup(response, 'html.parser')
    
        try:
            subset_df = scrape_race_riders(soup)
            
            extra_info_ls = scrape_race_profile(soup)
        
            new_df = subset_df.merge(pd.DataFrame(extra_info_ls), on='race_ref').sort_values(by='result')
                
            new_df['name'] = new_df.href.apply(lambda x: x.split('/')[-1])
            
            new_df['Date:'] = pd.to_datetime(new_df['Date:'], infer_datetime_format=True)
            
            new_df['year'] = new_df['Date:'].apply(lambda x: x.year)
        
            all_races_ls.append(new_df)
            #print(stylize(f"scraped all for {race_ref}", colored.fg("green")))
        except:
            try:
                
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
                import ipdb, traceback, sys
                extype, value, tb = sys.exc_info()
                traceback.print_exc()
                ipdb.post_mortem(tb)
            
    all_races_df = pd.concat(all_races_ls)
    
    # merge age here !!
    
    all_races_df = all_races_df.reset_index(drop=True)
    
    if general == True:
    
        riders_ls = all_races_df.name.unique()
        
        general_df = scrape_rider_profile(riders_ls)
                
        all_races_df = all_races_df.merge(general_df, on='name')
    
    return all_races_df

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
        response = requests.get(startlist_url).content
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
        

def run_scraper(tours:list, years:list)-> pd.DataFrame:
    
    """Function to run whole scraper"""
    
    #get list of participants for every year/tour
    participants_ls = []
    for y, t in list(itertools.product(years, tours)):
        participants_ls.append(scrape_participants(t, y))
    
    participants_df = pd.DataFrame(list(itertools.chain(*participants_ls)))
    
    return participants_df
        
if __name__ == '__main__':
    #data = get_data()
    #data = data[data['year']>=2017].sort_values(by=['year', 'race_ref'])
    #scraped = pd.read_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/new_dataset3.csv')
    #mis = set(data.race_ref.unique())-set(scraped.race_ref.unique())
    #races = [i for i in mis]
    scraped = pd.read_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/merged_clean_giro2023_last.csv')
    races = scraped.race_ref.unique()
    try:
        races_df = scrape_races(races, general=True)
        races_df.to_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/new_dataset_giro_last2.csv')
    except Exception as e:
        import ipdb, traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()
        ipdb.post_mortem(tb)
        pass
        
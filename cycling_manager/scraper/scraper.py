from bs4 import BeautifulSoup
import requests
import pandas as pd
import itertools
import numpy as np
import colored
from colored import stylize
import os

def scrape_participants(tour:str, year:int) -> list:
    
    ''' Function to scrape all participants of tour in a given year'''
    
    # define url for startlist
    url = f'https://www.procyclingstats.com/race/{tour}/{year}/gc/startlist'
    print(stylize(f"scrape participants for {tour} - {year}", colored.fg("blue")))
    
    #scrape page
    response = requests.get(url).content
    soup = BeautifulSoup(response, "html.parser")
    
    #get all_teams
    all_teams = soup.find_all('li', class_='team')
            
    #loop over teams
    master_ls = []
    for t in all_teams:
        team = t.a.text
        riders = t.find_all('a', class_='blue')
        for r in riders:
            dict = {}
            href = r['href']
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
    
    response = requests.get(url).content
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
    
    #get stage_race results
    stage_races = soup.find_all('tr', {'data-main': '0'})
    
    for o in stage_races:
        dict = {}
        o = o.find_all('td')
        dict['name'] = rider
        dict['year'] = str(year)
        dict['type'] = 'etappe'
        dict['date'] = o[0].text
        if len(dict['date']) == 0:
            dict['type'] = 'gc'
        dict['result'] = o[1].text.replace('*', '')
        dict['gc'] = o[2].text
        try:
            dict['icon'] = o[3].find('span', class_='icon')['class'][-1]
        except TypeError:
            dict['icon'] = 'stage'
        dict['race_ref'] = o[4].a['href']
        dict['race_name'] = dict['race_ref'].split('/')[1]
        dict['race_detail'] = o[4].a.text
        try:
            dict['race_rank'] = o[4].a.span.text
        except AttributeError:
            dict['race_rank'] = o[4].a.span
        dict['distance'] = o[5].text
        dict['weight'] = weight
        dict['height'] = height
        result_ls.append(dict)
    
    #get one day race results
    one_day_races = soup.find_all('tr', {'data-main': '1'})
    
    for o in one_day_races:
        dict = {}
        o = o.find_all('td')
        dict['name'] = rider
        dict['year'] = str(year)
        dict['type'] = 'one_day'
        dict['date'] = o[0].text
        dict['result'] = o[1].text.replace('*', '')
        dict['gc'] = o[2].text
        try:
            dict['icon'] = o[3].find('span', class_='icon')['class'][-1]
        except TypeError:
            dict['icon'] = 'stage'
        dict['race_ref'] = o[4].a['href']
        dict['race_name'] = dict['race_ref'].split('/')[1]
        dict['race_detail'] = o[4].a.text
        try:
            dict['race_rank'] = o[4].a.span.text
        except AttributeError:
            dict['race_rank'] = o[4].a.span
        dict['distance'] = o[5].text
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
    
    index_drop = df[df['result']==''].index

    dropped_df = df.drop(index_drop)

    index_drop = dropped_df[dropped_df['type']=='gc'].index

    dropped_df = dropped_df.drop(index_drop)
            
    dropped_df['date'] = pd.to_datetime(dropped_df['date'] + '.' + dropped_df['year'],dayfirst=True)
        
    dropped_df['result'] =  dropped_df['result'].replace('DNF', 0).replace('DNS', 0).replace('OTL', 0).replace('DSQ', 0).replace('DF', 0).replace('NR', 0).astype('int')
    
    dropped_df['points'] = dropped_df['result'].map(stage_s_dict).fillna('0').astype('int')
        
    print(stylize(f"clean df shape {dropped_df.shape}", colored.fg("yellow")))
    
    return dropped_df

def get_profile(ls:list, clean_df:pd.DataFrame) -> list:
    extra_info_ls = []
    i=0
    
    for ref in ls:
        print(stylize(f"get profile for {ref} - {100*round(i/len(clean_df.race_ref.unique()),3)}% done", colored.fg("green")))
        #create url
        base_url = 'https://www.procyclingstats.com/'
        url = base_url + ref
        response = requests.get(url).content
        soup = BeautifulSoup(response, "html.parser")

        
        #get al info
        dict = {}
        try:
            stage = soup.find('ul', class_='infolist').find_all('li')
                
            dict['href'] = ref
            #get speed
            try:
                dict[stage[2].find_all('div')[0].text] = float(stage[2].find_all('div')[1].text.strip(' km/h'))
            except ValueError:
                dict[stage[2].find_all('div')[0].text] = np.nan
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
            
            i += 1
        
        except AttributeError:
            print(ref)
            
    return extra_info_ls

def get_tour_stages(tour :str) -> list:
    new_ls = []

    for i in range(1,22):
        new_ls.append(f'race/{tour}/2022/stage-{i}')
        
    return new_ls


def run_scraper(tours:list, years:list)-> pd.DataFrame:
    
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
    
    #performance_df = pd.DataFrame(list(itertools.chain(*performance_ls)))
    
    #clean performance df
    performance_clean = clean_df(list(itertools.chain(*performance_ls)))
        
    performance_clean.drop_duplicates(inplace=True)
    
    #tour_profile_df = pd.DataFrame(get_profile(get_tour_stages(tours)))
    
    past_profile_df = pd.DataFrame(get_profile(performance_clean.race_ref.unique(), performance_clean)).rename(columns={'href':'race_ref'})
    
    merged = performance_clean.merge(past_profile_df, on='race_ref')
    merged['points'] = merged['points'].astype('float')
    merged['ProfileScore:'] = merged['ProfileScore:'].astype('float')
    merged['Startlist quality score:'] = merged['Startlist quality score:'].astype('float')
    merged['adjusted_points'] = merged['points'] * merged['ProfileScore:']  * merged['Startlist quality score:']    
    
    return merged
    

if __name__ == '__main__':
    try:
        merged = run_scraper(['giro-d-italia'], [2023])
        merged.to_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/merged_clean_giro2023_last.csv')
    except Exception as e:
        import traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()

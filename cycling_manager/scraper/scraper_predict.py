from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess
from cycling_manager.mongodb import check_birthyear_mongo_db, check_races_mongo_db
from cycling_manager.utils import convert_time
from cycling_manager.params import *
from cycling_manager.scraper.utils import make_request, SESSION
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

def get_profile(ls:list) -> list:
    extra_info_ls = []
    i=0
    
    for ref in ls:
        #create url
        base_url = 'https://www.procyclingstats.com/'
        print(ref)
        url = base_url + ref
        response = make_request(url)
        if response is None:
            continue
        soup = BeautifulSoup(response, "html.parser")


        #get al info
        diction = {}
        
        if ref == 'race/vuelta-a-espana/2025/stage-5':
            stage = soup.find_all('ul', class_='list')[1]
        else:
            stage = soup.find('ul', class_='list')
        
        if stage == None:
            print(f"Warning: no stage info found for {ref}")
        
        else:
            diction['race_ref'] = ref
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

def get_tour_stages(tour :str) -> list:
    new_ls = []

    for i in range(1,22):
        new_ls.append(f'race/{tour}/2025/stage-{i}')
        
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
        tour = 'vuelta-a-espana'
        participants = scrape_participants(tour, 2025)
        participants_df = pd.DataFrame(participants)
        participants_df.rename(columns={'tour':'race_name', 'rider':'name'}, inplace=True)
        
        #scrape meta data
        dictionary = {}
        race_ls = []
        data_ls = []
        for i in range(1,22):
            race_ls.append(f"race/{tour}/2025/stage-{i}")
        dictionary['race_ref'] = race_ls
        tour_df = pd.DataFrame(dictionary)
        
        profiles = get_profile(tour_df.race_ref.unique())
        
        profiles_df = pd.DataFrame(profiles).drop_duplicates()
        profiles_df['date'] = pd.to_datetime(profiles_df['Date:  '] )
        profiles_df.drop(columns=['Date:  '], inplace=True)

        profiles_df['race_name'] = tour
        profiles_df.rename(columns={'href':'race_ref'}, inplace=True)
        profiles_df['img_url'] = profiles_df.race_ref.apply(lambda x: "race/"+"/".join(x.replace('.jpg','').split('_')) )
        
        #merge two tables
        merged = participants_df.merge(profiles_df, how='left', on='race_name')
        
        merged = merged.drop_duplicates()
        
        merged.drop(columns='Avg. speed winner: ', inplace=True)

        merged.rename(columns={'Distance: ':'distance', 'Parcours type: ':'parcours_type', 'ProfileScore: ':"profile_score",\
    'Vertical meters: ':'vert_meters', 'Startlist quality score: ':'startlist_quality', 'Won how: ':'won_how'}, inplace=True)
            
        df = preprocess(get_data(local=False))
        
        ##
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        knn = KNeighborsClassifier(n_neighbors=5)
        
        df_c = df.dropna(subset = ['profile_score', 'vert_meters'], how='any')
        
        X = df_c[['profile_score', 'vert_meters']]

        y = df_c['parcours_type']

        scaler = StandardScaler()
        scaler.fit(X)
        X_scaled = scaler.transform(X)
        knn.fit(X_scaled, y)

        X_pred = merged[['profile_score', 'vert_meters']]

        X_pred_scaled = scaler.transform(X_pred)

        labels = knn.predict(X_pred_scaled)
        
        merged['parcours_type'] = labels
        
        #change to numerical
        parcours_num = {
        'fl':1,
        'hi_fl':2,
        'hi_hi':3,
        'mo_fl':4,
        'mo_mo':5
        }

        merged['parcours_type_num'] = merged['parcours_type'].map(parcours_num)

        df_filter = df[df['year']==2025]
        df_filter['weight'] = df_filter['weight'].astype(float)
        df_filter['height'] = df_filter['height'].astype(float)
        df_filter = df_filter.groupby(['name', 'year'])['birth_year', 'weight', 'height'].first().reset_index()
        
        full_pred_merged = merged.merge(df_filter, how='left', on=['name', 'year']).sort_values(by='weight')

        full_pred_merged['img_url'] = full_pred_merged['race_ref'].apply(lambda x: "_".join(x.split('/')[1:])+'.jpg')
        full_pred_merged['db_ref'] = full_pred_merged.name + full_pred_merged.race_ref
        
        full_pred_merged.loc[full_pred_merged['weight'] == 1.0, 'weight'] = np.nan
        
        full_pred_merged.rename(columns={'Vertical meters:':'vert_meters'}, inplace=True)
        
        # Add the new columns with 0 values
        columns_to_add = ['result', 'points', 'arrival', 'team', 'time_spent', 'time_to_first']

        for column in columns_to_add:
            df[column] = 0.0
        
        print(full_pred_merged[(full_pred_merged['race_name']==tour) & (full_pred_merged['year'] == 2025)].isna().sum())
        print(full_pred_merged[(full_pred_merged['race_name']==tour) & (full_pred_merged['year'] == 2025)]['race_ref'].value_counts())
        
        full_pred_merged.to_csv('vuelta_2025_pred.csv', index=False)
        
        
        
    except Exception as e:
        import traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()

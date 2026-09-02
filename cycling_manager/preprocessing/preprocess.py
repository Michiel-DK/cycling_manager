from importlib import import_module
import pandas as pd
import numpy as np
import datetime
import colored
from colored import stylize
import os
from typing import Tuple

from cycling_manager.mongodb import check_races_mongo_db
from cycling_manager.params import *

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, make_column_transformer
import pymongo
import os


import json

#comment to disable warnings
pd.options.mode.chained_assignment = None


to_check_ls = ['tour-of-utah_2018_stage-5.jpg',
 'dauphine_2018_stage-1.jpg',
 'tour-of-rwanda_2019_stage-3.jpg',
 'tour-of-qinghai-lake_2019_stage-4.jpg',
 'la-route-d-occitanie_2019_stage-3.jpg',
 'tour-of-qinghai-lake_2019_stage-5.jpg',
 'tour-of-qinghai-lake_2019_stage-7.jpg',
 'vuelta-a-castilla-y-leon_2019_stage-2.jpg',
 'tour-of-qinghai-lake_2019_stage-6.jpg',
 'tour-of-qinghai-lake_2019_stage-3.jpg',
 'tour-of-qinghai-lake_2019_stage-1.jpg',
 'colombia-21_2019_stage-5.jpg',
 'tour-of-utah_2019_stage-6.jpg',
 'tour-of-qinghai-lake_2019_stage-8.jpg',
 'tour-of-qinghai-lake_2019_stage-9.jpg',
 'tour-of-the-alps_2019_stage-3.jpg',
 'colombia-21_2020_stage-3.jpg',
 'colombia-21_2020_stage-1.jpg',
 'colombia-21_2020_stage-5.jpg',
 'colombia-21_2020_stage-4.jpg',
 'colombia-21_2020_stage-6.jpg',
 'paris-nice_2020_stage-7.jpg',
 'world-championship_2020_result.jpg',
 'nc-colombia_2020_result.jpg',
 'tour-of-rwanda_2020_stage-4.jpg']

def get_data(local=False) -> pd.DataFrame:
    
    """
    Function to return fully merged df
    """
    
    if local == True:
        original = pd.read_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/new_dataset4.csv', index_col=0)
        giro = pd.read_csv(f'{os.getenv("LOCAL_DATA_PATH")}/raw_data/updated_giro_last2.csv', index_col=0)\
            .rename(columns={'Date:':'date'})
                    
        merged = pd.concat([original, giro], ignore_index=True)

        merged.dropna(subset=['ProfileScore:', 'Vert. meters:', 'Distance:'], how='all', inplace=True)
        merged.reset_index(inplace=True, drop=True)
        
        merged['date'] = pd.to_datetime(merged['date'])
        
    else:
        
        client = pymongo.MongoClient("mongodb://mongo_admin:mongo_admin@localhost:27017")
        db = client.cycling_db
        #collection = db.tabular_classics24
        merged = pd.DataFrame(list(db[PRODUCTION_MONGO].find()))
        # new_df = pd.DataFrame(list(db['tabular_test'].find()))

        
        # merged = pd.concat([original, new_df], ignore_index=True)
       # merged = merged[merged['year']!=2024]
                
        merged.drop_duplicates(inplace=True)
        merged.dropna(subset=['profile_score', 'vert_meters', 'distance'], how='all', inplace=True)
        #merged.dropna(subset=['weight', 'height'], how='all', inplace=True)
        merged.reset_index(inplace=True, drop=True)
        merged['date'] = pd.to_datetime(merged['date'])
        
        print(merged.year.value_counts())
        
    return merged
    

def preprocess(df:pd.DataFrame, filter=False, sequences=True, local=False, flow='only_tours') -> pd.DataFrame:
    
    """
    Preprocess entire df
    """
    def impute_age_height(df:pd.DataFrame) -> pd.DataFrame:
        
        #correction no idea why ??
        
        
        df[['weight','birth_year','height']] = df[['weight','birth_year','height']].replace('', np.nan)
        preprocessor = make_column_transformer(
            (SimpleImputer(), ['weight', 'height', 'birth_year']),remainder='passthrough')
        
        transformed = preprocessor.fit_transform(df)
        
        
        column_names =  [x.replace('simpleimputer__','').replace('remainder__', '') for x in preprocessor.get_feature_names_out()]

        transformed =  pd.DataFrame(
            transformed, 
            columns=column_names
        )
                
        return transformed
        
    
    
    def vert_meters(df:pd.DataFrame) -> pd.DataFrame:
    #get data
    
        """
        Standard scale + Decistion tree to impute vertical meters
        """
        merged = df.copy()
                
        #preprocess vertical meters
        no_na = merged.dropna(subset=['profile_score', 'vert_meters', 'distance'], how='any')
        
        X  = no_na[['distance', 'profile_score']]
        y = no_na['vert_meters']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        scaler = StandardScaler()

        scaler.fit(X_train)

        X_train_scaled = scaler.transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        tree = DecisionTreeRegressor()

        tree.fit(X_train_scaled, y_train)

        print(stylize(f"Score vertical meters - model: {tree} score: {tree.score(X_test_scaled, y_test)}", colored.fg("yellow")))
        
        # add to df
        vert_na = merged[merged['vert_meters'].isna()]
        vert_na.dropna(subset=['distance', 'profile_score'], how='any', inplace=True)

        X_pred = vert_na[['distance', 'profile_score']]

        X_pred_scaled = scaler.transform(X_pred)

        vert_na['predicted_vert'] = tree.predict(X_pred_scaled)
        
        return vert_na
    
    def profile_score(df:pd.DataFrame) -> pd.DataFrame:
        
        """
        Standard scale + Decistion tree to impute profile score
        """
        
        merged = df.copy()
        
        #drop where either profile score or vert meters are missing
        no_na = merged.dropna(subset=['profile_score', 'vert_meters'], how='any')

        #drop where score below 10 -> arbitrary point
        no_na = no_na[no_na['profile_score'] > 10]
        
        # profile score via vert and distance
        X  = no_na[['distance', 'vert_meters']]
        y = no_na['profile_score']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        scaler = StandardScaler()

        scaler.fit(X_train)

        X_train_scaled = scaler.transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        tree = DecisionTreeRegressor()

        tree.fit(X_train_scaled, y_train)
        
        print(stylize(f"Score profile - model: {tree} score: {tree.score(X_test_scaled, y_test)}", colored.fg("yellow")))
        
        profile_na = merged[merged['profile_score'].isna()]
        smaller_ten = merged[merged['profile_score'] <= 10]
        impute_profile = pd.concat([profile_na, smaller_ten])
        impute_profile.dropna(subset=['distance', 'vert_meters'], how='any', inplace=True)

        X_pred = impute_profile[['distance', 'vert_meters']]

        X_pred_scaled = scaler.transform(X_pred)

        impute_profile['predicted_score'] = tree.predict(X_pred_scaled)
        
        return impute_profile
    
    def parcours_type(df:pd.DataFrame) -> pd.DataFrame:
        
        """
        Standard scale + Decistion tree to impute parcours type
        """
        
        merged = df.copy()
        
        knn = KNeighborsClassifier(n_neighbors=5)
        
        merged['parcours_type'] = merged['parcours_type'].fillna('p0')

        px0 = merged[merged['parcours_type']!='p0']

        px0.dropna(subset = ['profile_score', 'vert_meters'], how='any', inplace=True)

        X = px0[['profile_score', 'vert_meters']]

        y = px0['parcours_type']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        scaler = StandardScaler()

        scaler.fit(X_train)

        X_train_scaled = scaler.transform(X_train)

        X_test_scaled = scaler.transform(X_test)
        

        knn.fit(X_train_scaled, y_train)
        
        print(stylize(f"Score type - model: {knn} score: {knn.score(X_test_scaled, y_test)}", colored.fg("yellow")))
        
        p0 = merged[merged['parcours_type']=='p0']

        p0.dropna(subset = ['profile_score', 'vert_meters'], how='any', inplace=True)

        X_pred = p0[['profile_score', 'vert_meters']]

        X_pred_scaled = scaler.transform(X_pred)

        labels = knn.predict(X_pred_scaled)
        
        p0['adjusted parcours type'] = labels
                
        return p0
    
    def general_preprocess(df:pd.DataFrame) -> pd.DataFrame:
        
            """
            preprocess categorical + y_variable
            """
        
            merged = df.copy()
            
            #change parcours names
            parcours = {
            'p1' : 'fl',
            'p2' : 'hi_fl',
            'p3' : 'hi_hi',
            'p4' : 'mo_fl',
            'p5' : 'mo_mo'
            }

            merged['parcours_type'] = merged['parcours_type'].map(parcours)
            
            #change to numerical
            parcours_num = {
            'fl':1,
            'hi_fl':2,
            'hi_hi':3,
            'mo_fl':4,
            'mo_mo':5
            }

            merged['parcours_type_num'] = merged['parcours_type'].map(parcours_num)
            
            #binary for grand tour
            
            
            grand_tours = ['tour-de-france', 'vuelta-a-espana', 'giro-d-italia']
            
            big_classics = ['omloop-het-nieuwsblad','strade-bianche', 'milano-sanremo',  'e3-harelbeke', 'gent-wevelgem'\
                'ronde-van-vlaanderen', 'paris-roubaix', 'amstel-gold-race', 'la-fleche-wallone', 'liege-bastogne-liege',\
                    'san-sebastian', 'gp-quebec', 'gp-montreal', 'il-lombardia',\
                        'world-championship', 'world-championship-itt', 'uec-road-european-championships', 'uec-road-european-championships-itt']
                        
            merged['gt_binary'] = merged['race_name'].map(lambda x: 1 if x in grand_tours else 0)
            
            merged['cl_binary'] = merged['race_name'].map(lambda x: 1 if x in big_classics else 0)
            
            #add key for DB later
            merged['key'] = merged['name'] + '-' + merged['year'].astype('str') + '-' + merged['race_name']

            def change_bin_binary(x):
                if x == 0:
                    return -1000.
                elif x < 21:
                    return 1.
                elif x >= 21:
                    return 0.
                else:
                    return -1000.
                
            def change_bin_multi(x):
                if x == 0:
                    return -1000.
                elif x < 26:
                    return 1.
                elif x < 76:
                    return 2.
                elif x < 126:
                    return 3.
                elif x >= 126:
                    return 0.
                else:
                    return -1000.
                
            def change_points():
                return {
                   1: 100,
                    2:80,
                    3: 65,
                    4:55,
                    5:45,
                    6:35,
                    7:30,
                    8:25,
                    9:20,
                    10:17,
                    11:14,
                    12:12,
                    13:10,
                    14:6,
                    15:7,
                    16:6,
                    17:6,
                    19:6,
                    20:6
                }
            
            merged['result_bin'] = merged['result'].apply(change_bin_binary)
            merged['result_multi'] = merged['result'].apply(change_bin_multi)
            merged['points'] = merged['result'].map(change_points()).fillna(2.0)
            merged = merged[merged['result_bin'] != -1000.]

            def get_types_bin(x):
                if x == 'etappe':
                    return 0
                else:
                    return 1
                
            def icon_bin(x):
                if x == 'stage':
                    return 0
                else:
                    return 1
            
            try:
                merged['types_bin'] = merged['type'].apply(get_types_bin)
            except:
                pass
            try:
                merged['icon_bin'] = merged['icon'].apply(icon_bin)
            except:
                pass
            
            
                
            def won_how(x):
                    
                x = str(x).split(' ')
                
                if 'large' in x:
                    return 'sprint'
                
                elif 'small' in x:
                    return 'sprint'
                
                elif 'solo' in x:
                    return 'solo'
                
                elif 'deux' in x:
                    return 'solo'
                
                elif '3' in x:
                    return 'solo'
                
                elif 'Time' in x:
                    return 'tt'
                
                else:
                    return 'not_found'
            #import ipdb;ipdb.set_trace()
            merged['Won how:'] = merged['won_how'].apply(won_how)
            merged = merged.drop(columns=['won_how'])
            
            return merged
    
    #get data
    merged = df
        
    merged = impute_age_height(merged)
        
    #impute vert_meters + add to df
    vert_na = vert_meters(merged)
    merged.loc[vert_na.index, 'vert_meters'] = vert_na['predicted_vert']

    #impute profile + add to df
    impute_profile = profile_score(merged)
    merged.loc[impute_profile.index, 'profile_score'] = impute_profile['predicted_score']
     
    #impute parcours_type + add to df   
    p0 = parcours_type(merged)
    merged.loc[p0.index, 'parcours_type'] = p0['adjusted parcours type']
    
    merged = general_preprocess(merged)
    
    merged['adjusted_points'] = merged['points'] * merged['startlist_quality']
    
    merged['birth_year'] = merged['birth_year'].astype('int')
    
    try:
        merged.rename(columns={'distance': 'distance'}, inplace=True)
    except:
        pass
    
    
    merged = merged[merged['year']>=filter]
    
    merged = merged[~merged.race_ref.isin(to_check_ls)]
    
    if flow != 'only_tours':
        #adding tours + classics race_name
        merged['decoder'] = merged.race_name.apply(lambda x: 'classics' if x in CLASSICS_DEC else x if x in ['tour-de-france', 'vuelta-a-espana', 'giro-d-italia'] else 0)
        
        # remove covid classics from decoder column -> should only apply for full tour setup
        subset2020 = merged[(merged['decoder'] == 'classics') & (merged['year'] == 2020)]
        merged.loc[subset2020.index,'decoder'] = 0
    
    else:
        merged['decoder'] = merged.race_name.apply(lambda x: x if x in ['tour-de-france', 'vuelta-a-espana', 'giro-d-italia'] else 0)

            
    print(stylize(f"full df shape before json cut {merged.shape}", colored.fg("green")))    
    
    if sequences==False:
        return merged
    
    if local:
        json_full = get_all_json()
        
        merged['jpg'] = ["_".join(race.split('/')[1:])+'.jpg' for race in merged.race_ref]
                
        merged = merged[merged.jpg.isin(json_full.keys())]
        
        merged.drop(columns='jpg', inplace=True)
    
    else:
        missings = get_all_json(local = False)
        all_imgs = [x['img_url'] for x in missings]
        merged = merged[merged.img_url.isin(all_imgs)]
        
       # import ipdb;ipdb.set_trace()
        
        ##### SHITTY FINISH CHECK
        client = pymongo.MongoClient("mongodb://mongo_admin:mongo_admin@localhost:27017")
        db = client.cycling_db  
        coll = db.finish
        finish_urls = coll.distinct('img_url')
        
        merged = merged[merged.img_url.isin(finish_urls)]
        
        #merged = merged[~merged.img_url.isin(missings_finish)]
        print(merged.year.value_counts())

        print(f'Missing: {len(merged)}')
        #print(f'Missing profile for: {len(missings_profile)}')        
        
    print(stylize(f"full df shape after json cut {merged.shape}", colored.fg("red")))
    
    ### remove duplicates
    merged = merged.drop_duplicates(subset=['race_ref', 'name'])
    
    return merged

def split(df:pd.DataFrame,
          end: int = 2022,
          start: int = 2018,
          flow: bool = True,
          manual_val:bool = True
          ) -> Tuple:
    
    """
    split df into train and test
    start: start training set
    end: year of validation set
    end + 1: year of test set
    """
    
    df = df[df['year']>=start]
        
    if flow=='classics':
        df_classics = df[df['race_ref'].str.contains('|'.join(CLASSICS_TRUE))][['year', 'date', 'race_name']]
        df_classics['classics'] = 'classics'
        sorted_only_tours = df_classics[['year', 'classics', 'date']].groupby(['year','classics']).max().reset_index()
        
    elif flow=='only_tours':
        sorted_only_tours = df[(df['race_name']=='tour-de-france')| (df['race_name']=='vuelta-a-espana')\
            | (df['race_name']=='giro-d-italia')][['year', 'date', 'race_name']]
    elif flow == 'full_season':
        
        full_season = df[df['decoder']!=0]
        
        # full_season = df[(df['race_name']=='tour-de-france')| (df['race_name']=='vuelta-a-espana')\
        #     | (df['race_name']=='giro-d-italia') | df.race_name.str.contains('|'.join(CLASSICS_DEC))][['year', 'date', 'race_name']]
        
        # full_season['race_type'] = full_season.race_name.apply(lambda x: 'classics' if x in CLASSICS_DEC else x)
        
        # full_season.drop_duplicates(inplace=True)
        
        sorted_only_tours = full_season.groupby(['year','decoder'])[['date']].max().reset_index()
        
        #remove classics from 2020 covid season
        sorted_only_tours = sorted_only_tours[~((sorted_only_tours['year'] == 2020) & (sorted_only_tours['decoder'] == 'classics'))]
        

    sorted_only_tours =  sorted_only_tours[(sorted_only_tours['year']>=start) & (sorted_only_tours['year']<=end)]
    

    def map_classics_races(df:pd.DataFrame):
        
        md = {'race_name':[CLASSICS_DEC]}
        mdf = pd.DataFrame(md)
        mdf['classics'] = 'classics'
        
        df_sub = df.merge(mdf, how='left', on='classics')
        
        df_sub = df_sub.explode('race_name')
        df_sub.drop(columns='classics', inplace=True)
        return df_sub
    
    if manual_val:
        val_cutoff = 2
    else:
        val_cutoff = 1
        
    if flow=='classics':
        test = map_classics_races(sorted_only_tours.iloc[-1:].drop(columns='date'))
        val = map_classics_races(sorted_only_tours.iloc[-2:-1].drop(columns='date'))
        train = map_classics_races(sorted_only_tours.iloc[:-val_cutoff].drop(columns='date'))

        df_test = test.merge(df, how='left', on=['year', 'race_name'])[['name', 'year', 'date', 'race_name']]
        df_test = df_test.drop_duplicates().sort_values(by='date', ascending=True).drop(columns='date').reset_index(drop=True).drop_duplicates()
        
        
        df_val = val.merge(df, how='left', on=['year', 'race_name'])[['name', 'year', 'date', 'race_name']]
        df_val = df_val.drop_duplicates().drop(columns='date').reset_index(drop=True).drop_duplicates()
        
        train = train[train['year']>=start]
        df_train = train.merge(df, how='left', on=['year', 'race_name'])[['name', 'year', 'date', 'race_name']]
        df_train = df_train[df_train['year'] >= start].drop_duplicates().sort_values(by='date', ascending=True).drop(columns='date').reset_index(drop=True).drop_duplicates()
        
        def map_races_classics(df:pd.DataFrame):
            df['race_name'] = 'classics'
            df.dropna(inplace=True)
            df.drop_duplicates(inplace=True)
            return df
    
        df_train = map_races_classics(df_train)
        df_test = map_races_classics(df_test)
        df_val = map_races_classics(df_val)
    
    elif flow=='full_season': #split df
        test = sorted_only_tours.iloc[-1:].drop(columns='date')
        val = sorted_only_tours.iloc[-4:-1].drop(columns='date')
        train = sorted_only_tours.iloc[:-4].drop(columns='date')
        
        df_test = test.merge(df, how='left', on=['year', 'decoder'])[['name', 'year', 'date', 'race_name', 'decoder']]
        df_test = df_test.drop_duplicates().sort_values(by='date', ascending=True).drop(columns=['date', 'race_name']).reset_index(drop=True).drop_duplicates()
        
        
        df_val = val.merge(df, how='left', on=['year', 'decoder'])[['name', 'year', 'date', 'race_name', 'decoder']]
        df_val = df_val.drop_duplicates().drop(columns=['date', 'race_name']).reset_index(drop=True).drop_duplicates()
        
        train = train[train['year']>=start]
        df_train = train.merge(df, how='left', on=['year', 'decoder'])[['name', 'year', 'date', 'race_name', 'decoder']]
        df_train = df_train[df_train['year'] >= start].drop_duplicates().sort_values(by='date', ascending=True).drop(columns=['date', 'race_name']).reset_index(drop=True).drop_duplicates()
        
        df_test.rename(columns={'decoder':'race_name'}, inplace=True)
        df_val.rename(columns={'decoder':'race_name'}, inplace=True)
        df_train.rename(columns={'decoder':'race_name'}, inplace=True)
        
    elif flow == 'only_tours':
        sorted_only_tours_s = sorted_only_tours.sort_values(by='date', ascending=True).drop(columns='date').drop_duplicates()
        
        test = sorted_only_tours_s.iloc[-1:]
        val = sorted_only_tours_s.iloc[-3:-1]
        train = sorted_only_tours_s.iloc[:-3]
        
        df_test = test.merge(df, how='left', on=['year', 'race_name'])[['name', 'year', 'date', 'race_name']]
        df_test = df_test.drop_duplicates().sort_values(by='date', ascending=True).drop(columns=['date']).reset_index(drop=True).drop_duplicates()
        
        df_val = val.merge(df, how='left', on=['year', 'race_name'])[['name', 'year', 'date', 'race_name']]
        df_val = df_val.drop_duplicates().drop(columns=['date']).reset_index(drop=True).drop_duplicates()
        
        train = train[train['year']>=start]
        df_train = train.merge(df, how='left', on=['year', 'race_name'])[['name', 'year', 'date', 'race_name']]
        df_train = df_train[df_train['year'] >= start].drop_duplicates().sort_values(by='date', ascending=True).drop(columns=['date']).reset_index(drop=True).drop_duplicates()

    
    print(f"Unique years for train {df_train.year.unique()} - unique tours for train {df_train.race_name.unique()} - len df {len(df_train)}")
    print(f"Unique years for val {df_val.year.unique()} - unique tours for val {df_val.race_name.unique()}  - len df {len(df_val)}")
    print(f"Unique years for test {df_test.year.unique()} - unique tours for test {df_test.race_name.unique()}  - len df {len(df_test)}")
    

    return df_train, df_val, df_test


def get_all_json(local = False, scraping=False):
    
    if local == False:
        client = pymongo.MongoClient("mongodb://mongo_admin:mongo_admin@localhost:27017")
        db = client.cycling_db  
        collection = db['MONGO_PROFILES_PRODUCTION']
        profiles = list(collection.find())
        
        if scraping == True:
            collection2 = db['treated_good_json']
            profiles2 = list(collection2.find())
            
            collection3 = db['treated_to_check_json']
            profiles3 = list(collection3.find())
            
            profiles = profiles + profiles2 + profiles3
        
        return profiles
            
    eighteen = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/{2018}_good_profiles.json', 'r')][0])
    nineteen = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/{2019}_good_profiles.json', 'r')][0])
    twenty = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/{2020}_good_profiles.json', 'r')][0])
    twentyone = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/{2021}_good_profiles.json', 'r')][0])
    twentytwo = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/{2022}_good_profiles.json', 'r')][0])
    twentythree = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/giro_2023_good_profiles.json', 'r')][0])
    giro = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/giro_2023_good_profiles_tour.json', 'r')][0])
    giro2 = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/giro_2023_good_profiles_tour2.json', 'r')][0])
    giro3 = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/giro_2023_bad_profiles_tour2_last.json', 'r')][0])
    
    #update into one dictionary
    eighteen.update(nineteen)
    eighteen.update(twenty)
    eighteen.update(twentyone)
    eighteen.update(twentytwo)
    eighteen.update(twentythree)
    eighteen.update(giro)
    eighteen.update(giro2)
    eighteen.update(giro3)
    
    #get corrected images
    eighteen_c = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/ccc_{2018}_good_profiles.json', 'r')][0])
    nineteen_c = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/ccc_{2019}_good_profiles.json', 'r')][0])
    twenty_c = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/ccc_{2020}_good_profiles.json', 'r')][0])
    twentyone_c = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/ccc_{2021}_good_profiles.json', 'r')][0])
    twentytwo_c = json.loads([json.loads(line)for line in open(f'../raw_data/json_resized/ccc_{2022}_good_profiles.json', 'r')][0])
    
    #combine into one dict
    eighteen_c.update(nineteen_c)
    eighteen_c.update(twenty_c)
    eighteen_c.update(twentyone_c)
    eighteen_c.update(twentytwo_c)
    
    #update into final dict
    eighteen.update(eighteen_c)
    
    #can't fix this one
    del eighteen['tour-of-utah_2019_prologue.jpg']
    del eighteen['colombia-21_2020_stage-2.jpg'] 
    del eighteen['nc-colombia-itt_2020_result.jpg']
    
    #check for nan in json
    nan_ls = []
    for k, v in eighteen.items():
        if np.isnan(np.array(v)).sum() > 1:
            nan_ls.append(k)
            
    print(stylize(f"len nan json {len(nan_ls)}", colored.fg("blue")))
    
    print(stylize(f"len json before del {len(eighteen)}", colored.fg("red")))
    
    for k in to_check_ls:
        eighteen.pop(k, None)
    
    print(stylize(f"len json after del {len(eighteen)}", colored.fg("red")))
        
    
    return eighteen

if __name__ == '__main__':
    merged = get_data()
    
    preprocessed = preprocess(merged)
    
    end = 2023
    start = 2018
        
    df_train, df_val, df_test = split(preprocessed, end = end, start = start, flow='classics')
    
    import ipdb;ipdb.set_trace()
    
    #print(preprocessed.columns)
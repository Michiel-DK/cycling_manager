from cycling_manager.scraper.scraper_tabular import scrape_participants
from cycling_manager.scraper.scraper_img import scrape_imgs
import pandas as pd
import numpy as np
from cycling_manager.scraper.scraper import get_profile
from cycling_manager.main.main_combo_multi import preproc, get_seq, get_top_riders, get_bias
import tensorflow as tf
from cycling_manager.preprocessing.preprocess import get_data, preprocess
import datetime
import os


def scrape_participants(tour:str, year:int):
    
    #scrape participants
    participants = scrape_participants(tour, year)
    participants_df = pd.DataFrame(participants)
    participants_df.rename(columns={'tour':'race_name', 'rider':'name'}, inplace=True)
    
    #scrape meta data
    dictionary = {}
    race_ls = []
    for i in range(1,22):
        race_ls.append(f"race/{tour}/{year}/stage-{i}")
    dictionary['race_ref'] = race_ls
    tour_df = pd.DataFrame(dictionary)
    profiles = get_profile(tour_df.race_ref.unique(), tour_df)
    profiles_df = pd.DataFrame(profiles)
    profiles_df['date'] = pd.to_datetime('26-08-2023')
    profiles_df['race_name'] = tour
    profiles_df.rename(columns={'href':'race_ref'}, inplace=True)
    profiles_df['img_url'] = profiles_df.race_ref.apply(lambda x: "race/"+"/".join(x.replace('.jpg','').split('_')) )

    #merge two tables
    merged = participants_df.merge(profiles_df, how='left', on='race_name')
    
    merged.drop(columns='Avg. speed winner:', inplace=True)

    merged.rename(columns={'Distance:':'distance', 'Parcours type:':'parcours_type', 'ProfileScore:':"profile_score",\
    'Vert. meters:':'vert_meters', 'Startlist quality score:':'startlist_quality', 'Won how: ':'won_how', 'Date:':'date'}, inplace=True)
    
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
        
    
        
    
    
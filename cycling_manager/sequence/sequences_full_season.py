import datetime
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from tqdm import tqdm
import random

import tensorflow as tf
import json

from tensorflow.keras.applications import resnet50
from tensorflow.keras.utils import to_categorical, pad_sequences

from cycling_manager.mongodb import get_array_mongo_db, check_races_mongo_db
from cycling_manager.utils import write_to_csv

import os

from tqdm.contrib import itertools
import time

from sklearn.preprocessing import OneHotEncoder

from cycling_manager.preprocessing.preprocess import get_all_json


from colorama import Fore, Style

from cycling_manager.params import *

num_enc_ls = []
num_dec_ls = []

def get_season_sequence_fs(df : pd.DataFrame, name, year, tour):
    """
    Function that returns full sequence for numerical and imgage model
    
    - gets params from get_seq in main
    - gets images and numerical data per rider
    
    """
    
    try:
        df.drop(columns='_id', inplace=True)
    except:
        None
    
    ####
    # PERFORMANCE BLOCK
    ####
    
    import ipdb;ipdb.set_trace()

    # name_df = df[(df['name'] == name)].sort_values(by='date')
    
    # name_performance = name_df.pivot_table('adjusted_points', 'date','parcours_type_num', aggfunc='sum', fill_value=0.0).reset_index().rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0:'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
                
    # name_df = name_df.merge(name_performance, how='left', on='date')
    
    #sort dataframe
    df = df.sort_values(by='date')

    name_df = df[(df['name'] == name)].sort_values(by='date')
    name_performance = name_df.pivot_table('points', 'date','parcours_type_num', aggfunc='sum', fill_value=0.0).reset_index().rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0:'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
    
    #add column when exists
    for i in ['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']:
        if i not in name_performance.columns:
            name_performance[i] = 0.0
        name_performance[i] = name_performance.rolling('365d', on='date')[i].sum()
    name_performance[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']] = name_performance[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].cumsum()
    
    name_performance.index = name_performance.date
    name_performance.drop(columns='date', inplace=True)
    
    name_df = name_df.merge(name_performance, how='right', on='date')
    
    # #sprint_performance
    # name_sprint = name_df.pivot_table('points', 'date','Won how:', aggfunc='sum', fill_value=0.0).reset_index()
    
    # #add column when exists
    # for i in ['solo', 'sprint', 'tt']:
    #     if i not in name_sprint.columns:
    #         name_sprint[i] = 0.0
    #     name_sprint[i] = name_sprint.rolling('500d', on='date')[i].sum()
    # name_sprint[['solo', 'sprint', 'tt']] = name_sprint[['solo', 'sprint', 'tt']].cumsum()
    
    # name_sprint.index = name_sprint.date
    # name_sprint.drop(columns=['date'], inplace=True)
    
    # name_df = name_df.merge(name_sprint, how='right', on='date')
    
    
    ####
    # GET SEASON/TOUR BLOCK
    ####
    
    if tour == 'classics':
        tour_data = name_df[name_df['race_name'].str.contains('|'.join(CLASSICS_DEC))]
        tour_data = tour_data[(tour_data['name'] == name) & (tour_data['year'] == year)].sort_values(by='date').drop_duplicates(subset='race_ref').tail(21)
   
    else:
        #tour if not classics  
        tour_data = name_df[(name_df['name'] == name) & (name_df['year'] == year) & (name_df['race_name'] == tour)].sort_values(by='date').drop_duplicates(subset='race_ref')
    
    #import ipdb;ipdb.set_trace()
    pre_tour_performance = tour_data[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].iloc[0].to_numpy()
    tour_data[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']] = pre_tour_performance
       
    tour_start = tour_data.date.min()
    
    # new logic to integrate all models into one
    preseason_df = name_df[name_df['date']<tour_data.date.min()]
    
    try:
        preseason_max_date = max(preseason_df.date)
    except:
        preseason_max_date = tour_start
    
    if len(preseason_df[preseason_df['decoder']!=0]) == 0:
        season_data = name_df[(name_df['name'] == name) & (name_df['date'] <= preseason_max_date)].sort_values(by='date')
    else:
        last_tour_name = preseason_df[preseason_df['decoder']!=0].iloc[-1].decoder
        last_tour_year = preseason_df[preseason_df['decoder']!=0].iloc[-1].year
        last_tour_df= preseason_df[(preseason_df['decoder']==last_tour_name) & (preseason_df['year']==last_tour_year)]
        preseason_min_date = min(last_tour_df.date)
        
        season_data = name_df[(name_df['name'] == name) & (name_df['date'] <= preseason_max_date) & (name_df['date'] >= preseason_min_date)].sort_values(by='date')
    
    
    #add column for time to tour
    season_data['time'] = (tour_start - season_data.date).dt.days
    
    
    #add age based on tour
    season_data['age'] = season_data.year - season_data.birth_year
    tour_data['age'] = tour_data.year - tour_data.birth_year
    

    return tour_data, season_data


def get_num_sequence_fs(season_data, tour_data, binary,  name, year, tour,  maxlen_num, maxlen_img, num_cap, img_cap,img, y_encoder_get):
    
    if tour_data is not None:
        tour_data = tour_data.sort_values(by='date')
    # return correct target for y_decoder sequence
    if binary == 'binary':
        y_decoder = tour_data[['date', 'result_bin']].set_index('date')
    elif binary == 'multi':
        y_decoder = tour_data[['date', 'result_multi']].set_index('date')
    elif binary == 'points':
        y_decoder = tour_data[['date', 'points']].set_index('date')
            
        #, 'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo'
        # return values for X_decoder 
    

   # import ipdb;ipdb.set_trace()
    X_decoder_num = tour_data[['date', 'weight', 'height', 'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo','startlist_quality', 'distance', 'vert_meters', 'profile_score']].set_index('date')
    #X_decoder_num = tour_data[['date', 'startlist_quality', 'weight', 'height', 'birth_year', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num','fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].set_index('date')
    num_dec_ls.append(X_decoder_num.shape[0])
            
    if X_decoder_num.shape[0]>21:
        import ipdb; ipdb.set_trace()

    X_encoder = season_data[['date', 'weight', 'height','time_spent', 'time_to_first', 'time', 'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'startlist_quality', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num','race_ref','points','result_bin', 'result','result_multi']].set_index('date') #'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo'
    num_enc_ls.append(X_encoder.shape[0])
        
    X_encoder3 = X_encoder    

    X_encoder3.dropna(inplace=True)
    
    X_encoder_img_df = X_encoder3.copy()
    X_encoder3 = X_encoder3.drop(columns=['race_ref', 'parcours_type_num'])    
    
    #drop sequence if len is below 25% of maxlen
    if len(X_encoder3)<int(np.round(maxlen_num*0.25)):
        X_encoder_num = X_encoder3[X_encoder3['result']<=num_cap].tail(maxlen_num)
        print(f'passed for {name, year, tour} due to less then 25%')

        
        # dict = {
        #     'name':name,
        #     'year':year,
        #     'tour':tour
        # }
        
        # write_to_csv(f'model_bucket/diction_skip/{os.getenv("MODEL_TYPE")}.csv', dict)
        pass
        
    else:
        # one hot encode how won
        # encoder = OneHotEncoder(handle_unknown='ignore')
        # encoder_df = pd.DataFrame(encoder.fit_transform(X_encoder3[['Won how:']]).toarray())
        # X_encoder4 = X_encoder3.reset_index().join(encoder_df).set_index('date').drop(columns='Won how:')
        #import ipdb; ipdb.set_trace()
        X_encoder4 = X_encoder3
        X_encoder_last_df = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
        #import ipdb;ipdb.set_trace()
        #split for typing
        X_encoder_num = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num).sort_values(by='date')
        
        X_encoder_num_no_y = X_encoder_num.drop(columns=['result', 'result_bin', 'result_multi', 'points'])
        if binary=='binary':
            #import ipdb; ipdb.set_trace()

            y_encoder_num = X_encoder_num[['result_bin']]
            X_encoder_num = X_encoder_num.drop(columns=['result', 'result_multi','points'])
            
        elif binary=='multi': # KEEPING POINTS and MULTI
            y_encoder_num = X_encoder_num[['result_multi']]
            X_encoder_num = X_encoder_num.drop(columns=['result', 'result_bin'])
            
        elif binary=='points':
            y_encoder_num = X_encoder_num[['points']]
            X_encoder_num = X_encoder_num.drop(columns=['result_bin', 'result_multi', 'result'])
            
        if X_encoder_num.isna().sum().sum() > 0:
            print(Fore.RED + f"\n passed for {name, year, tour} due to nan" + Style.RESET_ALL)
            pass
        
        elif len(y_encoder_num) == 0:
            print(Fore.RED + f"\n passed for {name, year, tour} due to y_encoder empty" + Style.RESET_ALL)
            pass        
        
        else:
            #import ipdb;ipdb.set_trace()
            X_decoder_num = X_decoder_num.astype('float')
            X_decoder_num = tf.convert_to_tensor(X_decoder_num.to_numpy())
            y_decoder = y_decoder.astype('float')
            y_decoder = tf.convert_to_tensor(y_decoder.to_numpy())
            
            X_encoder_num = X_encoder_num.astype('float')
            X_encoder_num = tf.convert_to_tensor(X_encoder_num.to_numpy())
            X_encoder_num_no_y = X_encoder_num_no_y.astype('float')
            X_encoder_num_no_y = tf.convert_to_tensor(X_encoder_num_no_y.to_numpy())
            
            #y_encoder_num = tf.convert_to_tensor(y_encoder_num.to_numpy())
            y_encoder_num = tf.convert_to_tensor(y_encoder_num.to_numpy().astype('float'))
            
            #PREP TARGET FOR SPARSE
            y_encoder_num =  tf.squeeze(y_encoder_num, axis=-1)
            y_decoder =  tf.squeeze(y_decoder, axis=-1)
                        
            #if no image needed
            if img == False:
                
                if y_encoder_get == False:
                    return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num
                    
                else:
                    return X_decoder_num, y_decoder,X_encoder_num
            
            #if image needed
            else:
                #import ipdb;ipdb.set_trace()
                X_decoder_img_ls = tour_data[['race_ref', 'parcours_type_num']]#.sort_values(by='race_ref')
                    
                X_encoder_img = X_encoder_img_df[X_encoder_img_df['result']<=img_cap].tail(maxlen_img)
                X_encoder_img_ls = X_encoder_img[['race_ref', 'parcours_type_num']]
                if len(X_encoder_img_ls) == 0:
                    import ipdb;ipdb.set_trace()
                    
                if len(X_encoder_img_ls) != len(X_encoder_num):
                    import ipdb;ipdb.set_trace()
                
                if binary=='binary':
                    y_encoder_img_ls = list(X_encoder_img.result_bin)
                    
                elif binary=='multi':
                    y_encoder_img_ls = list(X_encoder_img.result_multi)
                    
                elif binary=='points':
                    y_encoder_img_ls = list(X_encoder_img.result)
                                
                if y_encoder_get == True:
                    
                    return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls
                    
                else:
                    return X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls

def split_df_fs(season_data:pd.DataFrame, tour_data:pd.DataFrame, maxlen_num):
    
    """
    Split tour and season data in subsequences
    -> returns tuple with new df
    """
    
    if len(tour_data) < 11:
        
        return (tour_data, None), (season_data,None )
    
    if len(tour_data) >= 11:
        
        ### SORT VALUES BY VERT METERS
        
        tour_data = tour_data.sort_values(by='vert_meters')
        
        mid = (len(tour_data)+1)//2
        
        #split tour
        tour_data1 = tour_data[:mid]
        tour_data2 = tour_data[mid:]
        
        if len(season_data) < maxlen_num:
            maxlen_num = len(season_data)
                    
        min_tour1 = max(tour_data1.vert_meters)
        min_tour2 = max(tour_data2.vert_meters)
        
        #only lower vertical meters for season 1
        season_data1 = season_data[season_data['vert_meters']<min_tour1].sort_values(by='date')
        
        if len(season_data1) < maxlen_num:
            maxlen_num = len(season_data1)
        
        season_data1 = season_data1.tail(maxlen_num+1)
        
        
        season_data = season_data.drop(season_data1.index)
        season_data2 = season_data.sort_values(by='date')
        
        
    return [tour_data1, tour_data2], [season_data1, season_data2]
    

def get_full_sequence_fs(df, riders, maxlen_num, maxlen_img, img, binary, y_encoder_get, num_cap, img_cap, resnet, moving_average_dict):
    
    """
    Combination function which returns full set for train/val/test:
    - gets full sequence for train/test/split
    - returns riders_ls for predict function
    """
    
    ## MANDATORY
    #numerical features
    X_decoder_num_ls = []
    X_encoder_num_ls = []
    
    #decoder image block
    X_decoder_profile_ls = []
    X_decoder_finish_ls = []
    
    #encoder image block
    X_encoder_profile_ls = []
    X_encoder_finish_ls = []
    
    #y_decoder
    y_decoder_ls = []
    
    ## OPTIONAL - depending on y_encoder
    y_encoder_num_ls = []
    
    json_full = get_all_json()
    
    shape_counter_enc = []
    shape_counter_dec = []
    rider_counter = []
    
    for rider, year, tour in tqdm(riders.values):
        try:
            
            tour_data, season_data = get_season_sequence_fs(df, name=rider, year=year, tour=tour)
            
            if 'fuse' in MODEL_TYPE:
                tour_data_ls, season_data_ls = split_df_fs(season_data=season_data, tour_data=tour_data, maxlen_num=maxlen_num)
                
            else:
                tour_data_ls = [tour_data]
                season_data_ls = [season_data]
                            
            for tour_df, season_df in zip(tour_data_ls, season_data_ls):
                
                if y_encoder_get==True:
                                    
                    X_decoder_num, y_decoder, X_encoder_num, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls=\
                            get_num_sequence_fs(season_df, tour_df, binary, rider, year, tour,  maxlen_num, maxlen_img, num_cap, img_cap,img, y_encoder_get)

                else:
                    X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
                            get_num_sequence_fs(season_df, tour_df, binary, rider, year, tour,  maxlen_num, maxlen_img, num_cap, img_cap,img,y_encoder_get)
            
                #check breaks
                if len(X_encoder_img_ls) == 0:
                    print(f'empty encoder img for {rider, year, tour}')
                    pass
                
                elif len(X_decoder_num) == 0:
                    print(f'empty decoder num for {rider, year, tour}')
                    pass
                
                elif len(X_encoder_num) != len(X_encoder_img_ls):
                    import ipdb;ipdb.set_trace()
                
                else:
                    #get numpy images for numerical data
                    X_decoder_profile, X_decoder_finish, X_encoder_profile, X_encoder_finish, y_encoder, to_drop_ls = get_image_numpy(X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, json_full, moving_average_dict)
                                        
                    #check len encoder
                    if len(X_encoder_num) != len(X_encoder_profile) != len(X_encoder_finish):
                        import ipdb;ipdb.set_trace()
                        
                    if len(X_encoder_profile) == 0:
                        import ipdb;ipdb.set_trace()
                                        
                    ## MANDATORY
                    shape_counter_enc.append(f"{X_encoder_num.shape}")
                    shape_counter_dec.append(f"{y_decoder.shape}")
                    rider_counter.append({'rider':rider, 'year':year, 'tour':tour, 'decoder_ls':list(X_decoder_img_ls.race_ref), 'encoder_ls': list(X_encoder_img_ls.race_ref)})
                    
                    X_decoder_num_ls.append(X_decoder_num)

                    X_decoder_profile_ls.append(X_decoder_profile)
                    X_decoder_finish_ls.append(X_decoder_finish)
                    
                    X_encoder_profile_ls.append(X_encoder_profile)
                    X_encoder_finish_ls.append(X_encoder_finish)
                    
                    # if binary == 'multi':
                    #     y_decoder = tf.keras.utils.to_categorical(y_decoder, num_classes=4)

                    y_decoder_ls.append(y_decoder)
                                                                            
                    #append encoder
                    if y_encoder_get==True:
                        # if  binary == 'multi':
                        #     y_encoder = tf.keras.utils.to_categorical(y_encoder, num_classes=4)
                        
                        #y_encoder_num_ls.append(np.expand_dims(y_encoder,-1))
                        y_encoder_num_ls.append(y_encoder)
                        X_encoder_num_ls.append(X_encoder_num) 

                    
                    else:
                        X_encoder_num_ls.append(X_encoder_num)                

        except TypeError as t:
            if tour != 'classics':
                print(f'Type error {t} -- for {rider, year, tour}')
                pass
            else:
                pass
    
    
    print('SHAPE COUNTER ENCODER')
    print(pd.DataFrame(shape_counter_enc, columns=['shape']).value_counts())
    
    print('SHAPE COUNTER DECODER')
    print(pd.DataFrame(shape_counter_dec, columns=['shape']).value_counts())
    
    
    
    #decoder block
    X_decoder_num_tensor = tf.ragged.stack(X_decoder_num_ls).to_tensor(default_value=-999)
    y_decoder_tensor = tf.ragged.stack(y_decoder_ls).to_tensor(default_value=-999).numpy()
    
    
    if y_encoder_get==True:
        y_encoder_num_tensor =  tf.ragged.stack(y_encoder_num_ls).to_tensor(default_value=-999).numpy()
        X_encoder_num_tensor =  tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=-999)
        
    else:
        X_encoder_num_tensor =  tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=-999)
    
    X_decoder_profile_tensor = tf.ragged.stack(X_decoder_profile_ls).to_tensor(default_value=-999)
    X_decoder_finish_tensor = tf.ragged.stack(X_decoder_finish_ls).to_tensor(default_value=-999)

    X_encoder_profile_tensor = tf.ragged.stack(X_encoder_profile_ls).to_tensor(default_value=-999)
    X_encoder_finish_tensor = tf.ragged.stack(X_encoder_finish_ls).to_tensor(default_value=-999)
    
    if resnet:
        X_img_decoder_ls = resnet50.preprocess_input(X_img_decoder_ls)
        X_img_encoder_ls = resnet50.preprocess_input(X_img_encoder_ls)
        
        
    if y_encoder_get==True:
        print(X_encoder_profile_tensor.shape, X_encoder_finish_tensor.shape, X_encoder_num_tensor.shape, X_decoder_profile_tensor.shape, X_decoder_finish_tensor.shape, X_decoder_num_tensor.shape, y_decoder_tensor.shape,  y_encoder_num_tensor.shape)
        return  X_encoder_profile_tensor, X_encoder_finish_tensor, X_encoder_num_tensor, X_decoder_profile_tensor, X_decoder_finish_tensor, X_decoder_num_tensor, y_decoder_tensor,  y_encoder_num_tensor, rider_counter
    
    else:
        
        if 'good_profiles' in MODEL_TYPE:
            X_encoder_profile_tensor = tf.expand_dims(X_encoder_profile_tensor, axis=-1)
            X_decoder_profile_tensor = tf.expand_dims(X_decoder_profile_tensor, axis=-1)
        
        print(X_encoder_profile_tensor.shape, X_encoder_finish_tensor.shape, X_encoder_num_tensor.shape, X_decoder_profile_tensor.shape, X_decoder_finish_tensor.shape, X_decoder_num_tensor.shape, y_decoder_tensor.shape)
        return X_encoder_profile_tensor, X_encoder_finish_tensor, X_encoder_num_tensor, X_decoder_profile_tensor, X_decoder_finish_tensor, X_decoder_num_tensor, y_decoder_tensor, rider_counter


def min_max(x, min, max):
    return (x - min)/(max-min)


def moving_average(a, n=3) :
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n


def get_image_numpy(X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, json_full, moving_average_dict, local=False):
    """
    Get all numpy extracted images
    """
    
    # if len(X_decoder_img_ls) == 1:
    #     import ipdb;ipdb.set_trace()
    
    X_encoder_parcours_type = X_encoder_img_ls.parcours_type_num
    X_encoder_img_ls = ["_".join(race.split('/')[1:])+'.jpg' for race in X_encoder_img_ls.race_ref]
    
    X_decoder_parcours_type = X_decoder_img_ls.parcours_type_num
    X_decoder_img_ls = ["_".join(race.split('/')[1:])+'.jpg' for race in X_decoder_img_ls.race_ref]
    
    
    X_encoder_profile_ls = []
    X_encoder_finish_ls = []
    X_encoder_result_ls = []
    to_drop_ls = []


    i = 0
    
    if 'good_profiles' in MODEL_TYPE:
        table_profile = 'good_profiles'
    else:
        table_profile = 'untreated_good_json'
        
    if 'cnn' in MODEL_TYPE:
        expand_dim_profile = True
    else:
        expand_dim_profile = False
    
    #import ipdb;ipdb.set_trace()
    #batch request mongo
    X_encoder_finish_batch = get_array_mongo_db(X_encoder_img_ls, 'finish')
    X_encoder_profile_batch = get_array_mongo_db(X_encoder_img_ls, table_profile)
            
    #ENCODER BLOCK
    for race, profile, finish, result, type in zip(list(X_encoder_img_ls), X_encoder_profile_batch, X_encoder_finish_batch, list(y_encoder_img_ls), list(X_encoder_parcours_type)):
        if type != np.nan:
            moving_average_val = 30 #moving_average_dict[type]
        else:
            import ipdb;ipdb.set_trace()
        
        if profile.shape[0]==0:
            import ipdb;ipdb.set_trace()
        
        if local:
            img = np.array(json_full[race])
        # else:
        #     #get profile image & finish image
        #     profile = np.array(get_array_mongo_db(img_url = race, table_name='untreated_good_json')[0]['array'])
        #     finish = np.array(get_array_mongo_db(img_url = race, table_name='finish')[0]['finish'])[:,1]
        else:
            def min_max_second(x):
                            return (x - 0)/(2800-0)
                        
            def min_max_first(x):
                            return (x - 0)/(280-0)

            if table_profile == 'good_profiles':
                
                #take moving average
                first = moving_average(profile[:,0], moving_average_val)
                second = moving_average(profile[:,1], moving_average_val)
                
                first_scaled = np.array(list(map(min_max_first, first)))
                second_scaled = np.array(list(map(min_max_second, second)))
                
                scaled_array = np.stack((first_scaled, second_scaled), axis=-1)
                
            else:                
                scaled_array = np.array(list(map(min_max_second, profile)))
                scaled_array =  np.expand_dims(scaled_array, -1)
            
            profile = pad_sequences(scaled_array.T, maxlen=1481, dtype='float32', padding='post', value=0, truncating='pre')
            
            model_type = os.environ.get('MODEL_TYPE')
                    
            if expand_dim_profile:
            
                profile = np.expand_dims(profile, -1)
            
            #finish image
            def min_max(x):
                return (x - 7-1)/(409-7-1)
            
            scaled_array = np.array(list(map(min_max, finish)))
            scaled_array =  np.expand_dims(scaled_array, -1)
        
            finish = pad_sequences(scaled_array.T, maxlen=371, dtype='float32', padding='post', value=0,truncating='pre')
        
            model_type = os.environ.get('MODEL_TYPE')
                
            if expand_dim_profile:
        
                finish = np.expand_dims(finish, -1)
            
        try:
            X_encoder_profile_ls.append(profile.T)
            X_encoder_finish_ls.append(finish.T)
            X_encoder_result_ls.append(result)
            i += 1
        except:
            to_drop_ls.append('race/'+race.split('/')[-1].split('.')[0].replace('_', '/'))
            pass
    
    ## block to combine to tensor
    X_encoder_profile = tf.convert_to_tensor(np.array(X_encoder_profile_ls))
    X_encoder_finish= tf.convert_to_tensor(np.array(X_encoder_finish_ls))
    y_encoder = tf.convert_to_tensor(np.array(X_encoder_result_ls).astype('int'))
    to_drop_ls = list(dict.fromkeys(to_drop_ls))
    
    X_decoder_profile_ls = []
    X_decoder_finish_ls = []
    
    X_decoder_finish_batch = get_array_mongo_db(X_decoder_img_ls, 'finish')
    
    X_decoder_profile_batch = get_array_mongo_db(X_decoder_img_ls, 'good_profiles')
    
    ## DECODER BLOCK
    for race, finish, profile, type in zip(list(X_decoder_img_ls), X_decoder_finish_batch, X_decoder_profile_batch, list(X_decoder_parcours_type)):
        
        try:
            moving_average_val = 30 #moving_average_dict[type]
        except:
            import ipdb;ipdb.set_trace()
            
        if local:
            img = np.array(json_full[race])
        else:
            # #get profile image & finish image
            # profile = np.array(get_array_mongo_db(img_url = race, table_name='untreated_good_json')[0]['array'])
            # finish = np.array(get_array_mongo_db(img_url = race, table_name='finish')[0]['finish'])[:,1]

            def min_max_second(x):
                            return (x - 0)/(2800-0)
                        
            def min_max_first(x):
                            return (x - 0)/(280-0)

            if table_profile == 'good_profiles':
                
                #take moving average
                first = moving_average(profile[:,0], moving_average_val)
                second = moving_average(profile[:,1], moving_average_val)
                
                first_scaled = np.array(list(map(min_max_first, first)))
                second_scaled = np.array(list(map(min_max_second, second)))
                
                scaled_array = np.stack((first_scaled, second_scaled), axis=-1)
                
            else:                
                scaled_array = np.array(list(map(min_max_second, profile)))
                scaled_array =  np.expand_dims(scaled_array, -1)
            
            profile = pad_sequences(scaled_array.T, maxlen=1481, dtype='float32', padding='post', value=0, truncating='pre')

            
            if expand_dim_profile:
            
                profile = np.expand_dims(profile, -1)
            
            #finish image
            def min_max(x):
                return (x - 7-1)/(409-7-1)
            scaled_array = np.array(list(map(min_max, finish)))
            scaled_array =  np.expand_dims(scaled_array, -1)
        
            finish = pad_sequences(scaled_array.T, maxlen=371, dtype='float32', padding='post', value=0,truncating='pre')
                        
            if expand_dim_profile:
        
                finish = np.expand_dims(finish, -1)
            
        try:
            X_decoder_profile_ls.append(profile.T)
            X_decoder_finish_ls.append(finish.T)
            i += 1
        except:
            print(race)
    
    X_decoder_profile = tf.convert_to_tensor(np.array(X_decoder_profile_ls))
    X_decoder_finish= tf.convert_to_tensor(np.array(X_decoder_finish_ls))
        
    return X_decoder_profile, X_decoder_finish, X_encoder_profile, X_encoder_finish, y_encoder, to_drop_ls      

                                 

if __name__ == '__main__':
    try:
        from cycling_manager.sequence.sequences_np_full_season import *
        from cycling_manager.preprocessing.preprocess import *
        df = preprocess(get_data(local=False))
        
        moving_average_val= 40
   
        moving_average_dict= {1.0:moving_average_val,
                              2.0:moving_average_val,
                              3.0:moving_average_val,
                              4.0:moving_average_val,
                              5.0:moving_average_val}
        y_encoder_get=True
        start = 2019
        end = 2023
        df_train, df_val, df_test = split(df, end = end, start = start, flow='full_season')
        
        riders = df_train[['name', 'year']].iloc[0:50]
       # riders['tour'] = 'classics'

       
        df_val = df_val.sample(10)
                
        merged_df = pd.read_csv('notebooks/giro_pred_df.csv', index_col = 0)
        riders_df = pd.read_csv('notebooks/giro_riders_df.csv', index_col = 0).sample(23)
        
        X_decoder_num_tensor, y_decoder_tensor,  X_decoder_profile_tensor, X_decoder_finish_ls_tensor, X_encoder_num_tensor, X_encoder_profile_tensor, X_encoder_finish_ls_tensor, y_encoder, riders_ls=get_full_sequence_fs(df=merged_df, riders=riders_df, maxlen_num=20, maxlen_img=20, img=True, binary='multi', y_encoder_get=y_encoder_get, num_cap= 999, img_cap=999, resnet=False, moving_average_dict=moving_average_dict)
        
        # tour_ls = []
        # season_ls = []
        
        # for rider, year, tour in df_train.values:
        #     tour_data, season_data = get_season_sequence(df, rider, year, tour)
            
        #     tour_ls.append(len(tour_data))
        #     season_ls.append(len(season_data))
            
        import ipdb;ipdb.set_trace()
        

            
        
    except Exception as e:
            print(e)
            import ipdb, traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            ipdb.post_mortem(tb)
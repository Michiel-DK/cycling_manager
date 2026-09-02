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


def get_num_sequence(df : pd.DataFrame, name, year, tour, maxlen_num, maxlen_img, img, binary, y_encoder_get, num_cap, img_cap, shapes=False):
    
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

    name_df = df[(df['name'] == name)].sort_values(by='date')
    
    name_performance = name_df.pivot_table('adjusted_points', 'date','parcours_type_num', aggfunc='sum', fill_value=0.0).reset_index().rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0:'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
                
    name_df = name_df.merge(name_performance, how='left', on='date')
    
    #sort dataframe
    df = df.sort_values(by='date')

    name_df = df[(df['name'] == name)].sort_values(by='date')
    name_performance = name_df.pivot_table('points', 'date','parcours_type_num', aggfunc='sum', fill_value=0.0).reset_index().rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0:'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
    
    #add column when exists
    for i in ['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']:
        if i not in name_performance.columns:
            name_performance[i] = 0.0
        name_performance[i] = name_performance.rolling('500d', on='date')[i].sum()
    name_performance[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']] = name_performance[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].cumsum()
    
    name_performance.index = name_performance.date
    name_performance.drop(columns='date', inplace=True)
    
    name_df = name_df.merge(name_performance, how='right', on='date')
    
    
    #filter for classics if not tour
    if tour == 'classics':
        tour_data = name_df[name_df['race_name'].str.contains('|'.join(CLASSICS_DEC))]
        tour_data = tour_data[(tour_data['name'] == name) & (tour_data['year'] == year)].sort_values(by='date').drop_duplicates(subset='race_ref').tail(21)
   
    else:
        #tour if not classics  
        tour_data = name_df[(name_df['name'] == name) & (name_df['year'] == year) & (name_df['race_name'] == tour)].sort_values(by='date').drop_duplicates(subset='race_ref')
    
    pre_tour_performance = tour_data[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].iloc[0].to_numpy()
    tour_data[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']] = pre_tour_performance
       
    tour_start = tour_data.date.min()
    # return correct target for y_decoder sequence
    if binary == 'binary':
        y_decoder = tour_data[['date', 'result_bin']].set_index('date')
    elif binary == 'multi':
        y_decoder = tour_data[['date', 'result_multi']].set_index('date')
    elif binary == 'points':
        y_decoder = tour_data[['date', 'points']].set_index('date')
        
        
    # return values for X_decoder 
    X_decoder_num = tour_data[['date', 'startlist_quality', 'weight', 'height', 'birth_year', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num']].set_index('date')
    #X_decoder_num = tour_data[['date', 'startlist_quality', 'weight', 'height', 'birth_year', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num','fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].set_index('date')
    num_dec_ls.append(X_decoder_num.shape[0])
        
    if X_decoder_num.shape[0]>21:
        import ipdb; ipdb.set_trace()
    
    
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
    

    # if tour == 'classics':
    # #     #import ipdb;ipdb.set_trace()
    #     last_season_data = name_df[(name_df.date <= datetime.datetime(year-1,5,1))&((name_df['name'] == name))&(name_df['year'] == year-1)]
        
    #     classics_data = name_df[name_df['race_name'].str.contains('|'.join(CLASSICS_TRUE))]
    #     classics_data = classics_data[(classics_data['name'] == name) & (classics_data['year'] == year-1)].sort_values(by='date').drop_duplicates(subset='race_ref')
        
    #     if len(last_season_data) < maxlen_num:
    #         pre_season_data = name_df[(name_df.date < datetime.datetime(year,2,20))&((name_df.date >= datetime.datetime(year,5,1)))]
    #         pre_season_data = pre_season_data.sort_values(by=['result_bin','startlist_quality'],ascending=False)[:maxlen_num - len(last_season_data)]
            
    #         season_data = pd.concat([last_season_data, pre_season_data]).sort_values(by='date')
    #     else:
    #          season_data = last_season_data.sort_values(by='date')
        
    # else:
    #     season_data = name_df[(name_df['name'] == name) & (name_df['date'] < min(tour_data['date'])) & (name_df['date'] >= min(tour_data['date']) - datetime.timedelta(weeks=52))].sort_values(by='date')
    
    season_data['time'] = (tour_start - season_data.date).dt.days

    #X_encoder = season_data[['date', 'points','result_bin', 'result','result_multi','distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'gt_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height', 'birth_year','time_spent', 'time_to_first']].set_index('date')
    X_encoder = season_data[['date', 'startlist_quality', 'weight', 'height', 'birth_year', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num', 'gt_binary','race_ref','points','result_bin', 'result','result_multi', 'time','time_spent', 'time_to_first','fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].set_index('date')
    num_enc_ls.append(X_encoder.shape[0])
    
    #old cumulative logic
    #performance = X_encoder.pivot_table('points', 'date','parcours_type_num').shift(0).fillna(0).cumsum().reset_index()
    #X_encoder_merged = performance.merge(X_encoder, on='date').set_index('date').drop(columns='points').rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0: 'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
    # no , 'Won how:'
    X_encoder3 = X_encoder
    #X_encoder3 = season_data[['result', 'result_bin', 'points', 'result_multi','startlist_quality', 'gt_binary', 'time', 'race_ref', 'weight', 'height','birth_year','time_spent', 'time_to_first', 'parcours_type_num']]
    X_encoder3 = X_encoder
    
    

    X_encoder3.dropna(inplace=True)
    
    X_encoder_img_df = X_encoder3.copy()
    X_encoder3 = X_encoder3.drop(columns=['race_ref', 'parcours_type_num'])    
    
    #drop sequence if len is below 25% of maxlen
    if len(X_encoder3)<int(np.round(maxlen_num*0.25)):
        X_encoder_num = X_encoder3[X_encoder3['result']<=num_cap].tail(maxlen_num)
        print(f'passed for {name, year, tour} due to less then 25%')
        #import ipdb;ipdb.set_trace()
        # import ipdb;ipdb.set_trace()

        
        dict = {
            'name':name,
            'year':year,
            'tour':tour
        }
        
        write_to_csv(f'model_bucket/diction_skip/{os.getenv("MODEL_TYPE")}.csv', dict)
        pass
    
    else:
        # one hot encode how won
        # encoder = OneHotEncoder(handle_unknown='ignore')
        # encoder_df = pd.DataFrame(encoder.fit_transform(X_encoder3[['Won how:']]).toarray())
        # X_encoder4 = X_encoder3.reset_index().join(encoder_df).set_index('date').drop(columns='Won how:')
        #import ipdb; ipdb.set_trace()
        X_encoder4 = X_encoder3
        X_encoder_last_df = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
    
        #split for typing
        X_encoder_num = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
        
        X_encoder_num_no_y = X_encoder_num.drop(columns=['result', 'result_bin', 'result_multi', 'points'])
        if binary=='binary':
            #import ipdb; ipdb.set_trace()

            y_encoder_num = X_encoder_num[['result_bin']]
            X_encoder_num = X_encoder_num.drop(columns=['result', 'result_multi'])
            
        elif binary=='multi':
            y_encoder_num = X_encoder_num[['result_multi']]
            X_encoder_num = X_encoder_num.drop(columns=['result', 'result_bin'])
            
        elif binary=='points':
            y_encoder_num = X_encoder_num[['result']]
            X_encoder_num = X_encoder_num.drop(columns=['result_bin', 'result_multi', 'result'])
            
        if X_encoder_num.isna().sum().sum() > 0:
            print(Fore.RED + f"\n passed for {name, year, tour} due to nan" + Style.RESET_ALL)
            pass
        
        elif len(y_encoder_num) == 0:
            print(Fore.RED + f"\n passed for {name, year, tour} due to y_encoder empty" + Style.RESET_ALL)
            pass        
        
        else:
            X_decoder_num = X_decoder_num.astype('float')
            X_decoder_num = tf.convert_to_tensor(X_decoder_num.to_numpy())
            y_decoder = y_decoder.astype('float')
            y_decoder = tf.convert_to_tensor(y_decoder.to_numpy())
            
            X_encoder_num = X_encoder_num.astype('float')
            X_encoder_num = tf.convert_to_tensor(X_encoder_num.to_numpy())
            X_encoder_num_no_y = X_encoder_num_no_y.astype('float')
            X_encoder_num_no_y = tf.convert_to_tensor(X_encoder_num_no_y.to_numpy())
            
            #y_encoder_num = tf.convert_to_tensor(y_encoder_num.to_numpy())
            y_encoder_num = tf.convert_to_tensor(y_encoder_num.to_numpy().astype(np.float32))
                        
            #if no image needed
            if img == False:
                
                if y_encoder_get == False:
                    return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num
                    
                else:
                    return X_decoder_num, y_decoder,X_encoder_num
            
            #if image needed
            else:
                X_decoder_img_ls = tour_data[['race_ref', 'parcours_type_num']].sort_values(by='race_ref')
                    
                X_encoder_img = X_encoder_img_df[X_encoder_img_df['result']<=img_cap].tail(maxlen_img)
                X_encoder_img_ls = X_encoder_img[['race_ref', 'parcours_type_num']]
                if len(X_encoder_img_ls) == 0:
                    import ipdb;ipdb.set_trace()
                    
                if len(X_encoder_img_ls) != len(X_encoder_num):
                    import ipdb;ipdb.set_trace()
                
                if binary=='binary':
                    y_encoder_img_ls = list(X_encoder_img.result_bin)
                    
                elif binary=='multi':
                    y_encoder_img_ls = list(X_encoder_img.multi)
                    
                elif binary=='points':
                    y_encoder_img_ls = list(X_encoder_img.result)
                                
                if y_encoder_get == True:
                    
                    return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls
                    
                else:
                    return X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls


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
    
    X_encoder_parcours_type = X_encoder_img_ls.parcours_type_num
    X_encoder_img_ls = ["_".join(race.split('/')[1:])+'.jpg' for race in X_encoder_img_ls.race_ref]
    
    X_decoder_parcours_type = X_decoder_img_ls.parcours_type_num
    X_decoder_img_ls = ["_".join(race.split('/')[1:])+'.jpg' for race in X_decoder_img_ls.race_ref]
    
    
    X_encoder_profile_ls = []
    X_encoder_finish_ls = []
    X_encoder_result_ls = []
    to_drop_ls = []


    i = 0
    
    #batch request mongo
    X_encoder_finish_batch = get_array_mongo_db(X_encoder_img_ls, 'finish')
    X_encoder_profile_batch = get_array_mongo_db(X_encoder_img_ls, 'untreated_good_json')
            
    #ENCODER BLOCK
    for race, profile, finish, result, type in zip(list(X_encoder_img_ls), X_encoder_profile_batch, X_encoder_finish_batch, list(y_encoder_img_ls), list(X_encoder_parcours_type)):
        if type != np.nan:
            moving_average_val = moving_average_dict[type]
        else:
            import ipdb;ipdb.set_trace()
        
        if local:
            img = np.array(json_full[race])
        # else:
        #     #get profile image & finish image
        #     profile = np.array(get_array_mongo_db(img_url = race, table_name='untreated_good_json')[0]['array'])
        #     finish = np.array(get_array_mongo_db(img_url = race, table_name='finish')[0]['finish'])[:,1]
        else:
            def min_max(x):
                return (x - 9)/(337-9)
            
            scaled_array = np.array(list(map(min_max, profile)))
            scaled_array =  np.expand_dims(scaled_array, -1)
            
            padding = random.choice(['post', 'pre'])
            profile = pad_sequences(scaled_array.T, maxlen=1567, dtype='float32', padding=padding, value=-1000.)
            
            model_type = os.environ.get('MODEL_TYPE')
                    
            if model_type == '1d_cnn_multi':
            
                profile = np.expand_dims(profile, -1)
            
            #finish image
            def min_max(x):
                return (x - 7)/(409-7)
            scaled_array = np.array(list(map(min_max, finish)))
            scaled_array =  np.expand_dims(scaled_array, -1)
        
            padding = random.choice(['post', 'pre'])
            finish = pad_sequences(scaled_array.T, maxlen=372, dtype='float32', padding=padding, value=-1000.)
        
            model_type = os.environ.get('MODEL_TYPE')
                
            if model_type == '1d_cnn_multi':
        
                finish = np.expand_dims(finish, -1)
            
        try:
            X_encoder_profile_ls.append(profile)
            X_encoder_finish_ls.append(finish)
            X_encoder_result_ls.append(result)
            i += 1
        except:
            to_drop_ls.append('race/'+race.split('/')[-1].split('.')[0].replace('_', '/'))
            pass
    
    ## block to combine to tensor
    X_encoder_profile = tf.convert_to_tensor(np.array(X_encoder_profile_ls))
    X_encoder_finish= tf.convert_to_tensor(np.array(X_encoder_finish_ls))
    y_encoder = tf.convert_to_tensor(np.array(X_encoder_result_ls))
    to_drop_ls = list(dict.fromkeys(to_drop_ls))
    
    X_decoder_profile_ls = []
    X_decoder_finish_ls = []
    
    X_decoder_finish_batch = get_array_mongo_db(X_decoder_img_ls, 'finish')
    X_decoder_profile_batch = get_array_mongo_db(X_decoder_img_ls, 'untreated_good_json')
    
    ## DECODER BLOCK
    for race, finish, profile, type in zip(list(X_decoder_img_ls), X_decoder_finish_batch, X_decoder_profile_batch, list(X_decoder_parcours_type)):
        
        try:
            moving_average_val = moving_average_dict[type]
        except:
            import ipdb;ipdb.set_trace()
            
        if local:
            img = np.array(json_full[race])
        else:
            # #get profile image & finish image
            # profile = np.array(get_array_mongo_db(img_url = race, table_name='untreated_good_json')[0]['array'])
            # finish = np.array(get_array_mongo_db(img_url = race, table_name='finish')[0]['finish'])[:,1]

            def min_max(x):
                return (x - 9)/(337-9)
            scaled_array = np.array(list(map(min_max, profile)))
            scaled_array =  np.expand_dims(scaled_array, -1)
            
            padding = random.choice(['post', 'pre'])
            profile = pad_sequences(scaled_array.T, maxlen=1567, dtype='float32', padding=padding, value=-1000.)
            
            model_type = os.environ.get('MODEL_TYPE')
                    
            if model_type == '1d_cnn_multi':
            
                profile = np.expand_dims(profile, -1)
            
            #finish image
            def min_max(x):
                return (x - 7)/(409-7)
            scaled_array = np.array(list(map(min_max, finish)))
            scaled_array =  np.expand_dims(scaled_array, -1)
        
            padding = random.choice(['post', 'pre'])
            finish = pad_sequences(scaled_array.T, maxlen=372, dtype='float32', padding=padding, value=-1000.)
        
            model_type = os.environ.get('MODEL_TYPE')
                
            if model_type == '1d_cnn_multi':
        
                finish = np.expand_dims(finish, -1)
            
        try:
            X_decoder_profile_ls.append(profile)
            X_decoder_finish_ls.append(finish)
            i += 1
        except:
            print(race)
    
    X_decoder_profile = tf.convert_to_tensor(np.array(X_decoder_profile_ls))
    X_decoder_finish= tf.convert_to_tensor(np.array(X_decoder_finish_ls))
        
    return X_decoder_profile, X_decoder_finish, X_encoder_profile, X_encoder_finish, y_encoder, to_drop_ls      


def get_full_sequence(df, riders, maxlen_num, maxlen_img, img, binary, y_encoder_get, num_cap, img_cap, resnet, moving_average_dict):
    
    """
    Combination function which returns full set for train/val/test:
    - merges get_new_sequence
    - merges images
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
    
    shape_counter = []
    
    for rider, year, tour in tqdm(riders.values):
        try:
            if y_encoder_get==True:
                X_decoder_num, y_decoder, X_encoder_num, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls=\
                        get_num_sequence(df, rider, year, tour, maxlen_num = maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder_get=y_encoder_get, num_cap=num_cap, img_cap=img_cap)

            else:
                X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
                        get_num_sequence(df, rider, year, tour, maxlen_num = maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder_get=y_encoder_get, num_cap=num_cap, img_cap=img_cap)
            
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
                                    
                ## MANDATORY
                shape_counter.append(f"{X_encoder_num.shape}__{year}")
                
                X_decoder_num_ls.append(X_decoder_num)

                X_decoder_profile_ls.append(X_decoder_profile)
                X_decoder_finish_ls.append(X_decoder_finish)
                
                X_encoder_profile_ls.append(X_encoder_profile)
                X_encoder_finish_ls.append(X_encoder_finish)
                
                y_decoder_ls.append(y_decoder)
                                
                #append encoder
                if y_encoder_get==True:
                    y_encoder_num_ls.append(np.expand_dims(y_encoder,-1))
                    X_encoder_num_ls.append(X_encoder_num) 

                
                else:
                    X_encoder_num_ls.append(X_encoder_num)                

        except TypeError as t:
            print(t)
            print(rider, year, tour)
            pass
    
    
    #decoder block
    X_decoder_num_tensor = tf.ragged.stack(X_decoder_num_ls).to_tensor()#(default_value=-999.99)
    y_decoder_tensor = tf.ragged.stack(y_decoder_ls).to_tensor()#(default_value=-999.99)
    
    if y_encoder_get==True:
        y_encoder_num_tensor =  tf.ragged.stack(y_encoder_num_ls).to_tensor()#(default_value=-999.99)
        X_encoder_num_tensor =  tf.ragged.stack(X_encoder_num_ls).to_tensor()#(default_value=-999.99)
        
    else:
        X_encoder_num_tensor =  tf.ragged.stack(X_encoder_num_ls).to_tensor()#(default_value=-999.99)
    
    X_decoder_profile_tensor = tf.ragged.stack(X_decoder_profile_ls).to_tensor()#(default_value=-999.99)
    X_decoder_finish_tensor = tf.ragged.stack(X_decoder_finish_ls).to_tensor()#(default_value=-999.99)

    X_encoder_profile_tensor = tf.ragged.stack(X_encoder_profile_ls).to_tensor()#(default_value=-999.99)
    X_encoder_finish_tensor = tf.ragged.stack(X_encoder_finish_ls).to_tensor()#(default_value=-999.99)
    
    if resnet:
        X_img_decoder_ls = resnet50.preprocess_input(X_img_decoder_ls)
        X_img_encoder_ls = resnet50.preprocess_input(X_img_encoder_ls)
        
    if y_encoder_get==True:
        print(X_encoder_profile_tensor.shape, X_encoder_finish_tensor.shape, X_encoder_num_tensor.shape, X_decoder_profile_tensor.shape, X_decoder_finish_tensor.shape, X_decoder_num_tensor.shape, y_decoder_tensor.shape,  y_encoder_num_tensor.shape)
        return  X_encoder_profile_tensor, X_encoder_finish_tensor, X_encoder_num_tensor, X_decoder_profile_tensor, X_decoder_finish_tensor, X_decoder_num_tensor, y_decoder_tensor,  y_encoder_num_tensor
    
    else:
        print(X_encoder_profile_tensor.shape, X_encoder_finish_tensor.shape, X_encoder_num_tensor.shape, X_decoder_profile_tensor.shape, X_decoder_finish_tensor.shape, X_decoder_num_tensor.shape, y_decoder_tensor.shape,  y_encoder_num_tensor.shape)
        return X_encoder_profile_tensor, X_encoder_finish_tensor, X_encoder_num_tensor, X_decoder_profile_tensor, X_decoder_finish_tensor, X_decoder_num_tensor, y_decoder_tensor 

                                 


def get_pred_sequence(df, riders, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap, resnet, moving_average_dict):
    
    """
    Combination function which returns full set for train/val/test:
    - merges get_new_sequence
    - merges images
    """
    
    X_decoder_num_ls = []
    X_encoder_num_no_y_ls = []
    y_encoder_num_ls = []
    
    X_img_decoder_ls = []
    X_img_encoder_ls = []
    y_img_encoder_ls = []
    
    X_encoder_num_ls = []
    
    json_full = get_all_json(local=False)
        
    
    for rider, year, tour in tqdm(riders.values):
        try:
            if y_encoder==True:
                X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls=\
                        get_num_sequence(df, rider, year, tour, maxlen_num = maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap)
            else:
                X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
                        get_num_sequence(df, rider, year, tour, maxlen_num = maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=False, num_cap=num_cap, img_cap=img_cap)
                                    
            if len(X_encoder_img_ls) == 0:
                print(f'empty encoder img for {rider, year, tour}')
                pass
            
            elif len(X_decoder_num) == 0:
                print(f'empty decoder num for {rider, year, tour}')
                pass
            
            elif X_decoder_num.shape[1] > 5:
                import ipdb; ipdb.set_trace()
            
            else:
                
                X_encoder_img, X_decoder_img, y_encoder_img, to_drop_ls = get_image_numpy(X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, json_full, moving_average_dict)
                
                X_decoder_num_ls.append(X_decoder_num)
                y_decoder_ls.append(y_decoder)
                
                
                if y_encoder==True:
                    X_encoder_num_no_y_ls.append(X_encoder_num_no_y)
                    y_encoder_num_ls.append(y_encoder_num)
                
                else:
                    X_encoder_num_ls.append(X_encoder_num)
                
                X_img_decoder_ls.append(X_decoder_img)
                X_img_encoder_ls.append(X_encoder_img)
                y_img_encoder_ls.append(y_encoder_img)
                                
        except TypeError as t:
            print(t)
            print(rider, year, tour)
            pass
        
        
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor()#(default_value=-999.99)
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor()#(default_value=-999.99)
    
    if y_encoder:
        y_encoder_num_ls =  tf.ragged.stack(y_encoder_num_ls).to_tensor()#(default_value=-999.99)
        X_encoder_num_no_y_ls =  tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor()#(default_value=-999.99)
        
    else:
        #X_encoder_num_ls = tf.convert_to_tensor(X_encoder_num_ls)
        X_encoder_num_ls =  tf.ragged.stack(X_encoder_num_ls).to_tensor()#(default_value=-999.99)
    
    X_img_decoder_ls = tf.ragged.stack(X_img_decoder_ls).to_tensor()#(default_value=-999.99)
    X_img_encoder_ls = tf.ragged.stack(X_img_encoder_ls).to_tensor()#(default_value=-999.99)
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor()#(default_value=-999.99)
    
    if resnet:
        X_img_decoder_ls = resnet50.preprocess_input(X_img_decoder_ls)
        X_img_encoder_ls = resnet50.preprocess_input(X_img_encoder_ls)
            
    if y_encoder==True:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_no_y_ls.shape, y_encoder_num_ls.shape, X_img_decoder_ls.shape, X_img_encoder_ls.shape, y_img_encoder_ls.shape)
        return X_decoder_num_ls, y_decoder_ls, X_encoder_num_no_y_ls, y_encoder_num_ls, X_img_decoder_ls, X_img_encoder_ls, y_img_encoder_ls
    else:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_ls.shape, X_img_decoder_ls.shape, X_img_encoder_ls.shape, y_img_encoder_ls.shape)
        return X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_img_decoder_ls, X_img_encoder_ls, y_img_encoder_ls
                                 

if __name__ == '__main__':
    try:
        from cycling_manager.sequence.sequences_np_classics import *
        from cycling_manager.preprocessing.preprocess import *
        df = preprocess(get_data(local=False))
        
   
        moving_average_dict= {1.0:1,
                              2.0:1,
                              3.0:1,
                              4.0:1,
                              5.0:1}
        y_encoder_get=True
        start = 2019
        end = 2023
        df_train, df_val, df_test = split(df, end = end, start = start, flow='full_season')
        import ipdb;ipdb.set_trace()
        
        # riders = df_train[['name', 'year']].iloc[0:50]
        # riders['tour'] = 'classics'
        
        if y_encoder_get == False:
            X_decoder_num_tensor, y_decoder_tensor,  X_decoder_profile_tensor, X_decoder_finish_ls_tensor, X_encoder_num_tensor, X_encoder_profile_tensor, X_encoder_finish_ls_tensor=get_full_sequence(df=df, riders=df_train, maxlen_num=20, maxlen_img=20, img=True, binary='points', y_encoder_get=y_encoder_get, num_cap= 999, img_cap=999, resnet=False, moving_average_dict=moving_average_dict)
        else:
            X_decoder_num_tensor, y_decoder_tensor, X_decoder_profile_tensor, X_decoder_finish_ls_tensor, X_encoder_num_no_y_tensor, y_encoder_num_tensor, X_encoder_profile_tensor, X_encoder_finish_ls_tensor  = get_full_sequence(df=df, riders=df_train, maxlen_num=20, maxlen_img=20, img=True, binary='points', y_encoder_get=y_encoder_get, num_cap= 999, img_cap=999, resnet=False, moving_average_dict=moving_average_dict)
            
        import ipdb;ipdb.set_trace()

            
        
    except Exception as e:
            print(e)
            import ipdb, traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            ipdb.post_mortem(tb)
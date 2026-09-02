import datetime
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from tqdm import tqdm

import tensorflow as tf
import json

from tensorflow.keras.applications import resnet50
from tensorflow.keras.utils import to_categorical, pad_sequences

from cycling_manager.mongodb import get_array_mongo_db, check_races_mongo_db
from cycling_manager.params import *

import os



from sklearn.preprocessing import OneHotEncoder

from cycling_manager.preprocessing.preprocess import get_all_json


from colorama import Fore, Style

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
        
    #sort dataframe
    df = df.sort_values(by='date')
    
    name_df = df[(df['name'] == name)].sort_values(by='date')

    #### PERFORMANCE PARCOURS TYPE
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
    
    ### END PERFORMANCE PARCOURS TYPE
    
    #### PERFORMANCE SPRINT

    #sprint_performance
    name_sprint = name_df.pivot_table('points', 'date','Won how:', aggfunc='sum', fill_value=0.0).reset_index()
    
    #add column when exists
    for i in ['solo', 'sprint', 'tt', 'not_found']:
        if i not in name_sprint.columns:
            name_sprint[i] = 0.0
        name_sprint[i] = name_sprint.rolling('365d', on='date')[i].sum()
    name_sprint[['solo', 'sprint', 'tt', 'not_found']] = name_sprint[['solo', 'sprint', 'tt', 'not_found']].cumsum()

    name_df = name_sprint.merge(name_df, on='date', how='right').set_index('date')

    ### END PERFORMANCE SPRINT
    
    ##MERGE COLUMNS
    name_df['hil'] = name_df['hi_fl'] + name_df['hi_hi']
    name_df['mon'] = name_df['mo_fl'] + name_df['mo_mo']
    
    #import ipdb;ipdb.set_trace()
    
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
    # pre_tour_performance = tour_data[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].iloc[0].to_numpy()
    # tour_data[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']] = pre_tour_performance
    
    tour_data.reset_index(inplace=True)
    name_df.reset_index(inplace=True)
    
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
    if name == 'jonas-vingegaard':
        import ipdb;ipdb.set_trace()
    
    #add column for time to tour
    season_data['time'] = (tour_start - season_data.date).dt.days
    
    
    #add age based on tour
    # season_data['age'] = season_data.year - season_data.birth_year
    # tour_data['age'] = tour_data.year - tour_data.birth_year
    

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
    X_decoder_num = tour_data[['date', 'weight', 'height','startlist_quality', 'distance', 'vert_meters', 'profile_score']].set_index('date')
    #X_decoder_num = tour_data[['date', 'startlist_quality', 'weight', 'height', 'birth_year', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num','fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo']].set_index('date')
    num_dec_ls.append(X_decoder_num.shape[0])
            
    if X_decoder_num.shape[0]>21:
        import ipdb; ipdb.set_trace()

    X_encoder = season_data[['date', 'weight', 'height','time_spent', 'time_to_first', 'time', 'hil', 'mon', 'fl', 'sprint', 'tt', 'startlist_quality', 'distance', 'vert_meters', 'profile_score', 'parcours_type_num','race_ref','points','result_bin', 'result','result_multi']].set_index('date') #'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo'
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
            X_encoder_num = X_encoder_num.drop(columns=['result', 'result_bin', 'result_multi'])
            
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


def min_max_0(x):
    return (x - 280.0)/280.0

def min_max_1(x):
    return (x - 2800.0)/2800.0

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
    
    
    #import ipdb;ipdb.set_trace()
    img_ls = []
    result_ls = []
    to_drop_ls = []
    #tour_ls_img = []
    
    #import ipdb;ipdb.set_trace()
    
    i = 0
    
    if 'good_profiles' in MODEL_TYPE:
        table_profile = 'good_profiles'
    else:
        table_profile = 'untreated_good_json'
        
    #batch request mongo
    X_encoder_profile_batch = get_array_mongo_db(X_encoder_img_ls, table_profile)
    
    for race ,result, type in zip(list(X_encoder_profile_batch), list(y_encoder_img_ls), list(X_encoder_parcours_type)):
        #import ipdb;ipdb.set_trace()
        #import ipdb;ipdb.set_trace()
        if type != np.nan:
            moving_average_val = moving_average_dict[type]
        else:
            import ipdb;ipdb.set_trace()
        
        if local:
            img = np.array(json_full[race])
        else:
            #img = np.array(get_array_mongo_db(race, 'good_profiles'))
            img = race
        
        ### rolling try
        first = moving_average(img[:,0], n = moving_average_val)
        second = moving_average(img[:,1], n = moving_average_val)
        
        #scale
        #first = np.array(list(map(min_max_0, img[:,0])))
        #second = np.array(list(map(min_max_0, img[:,1])))
        
        #pad
        # first = np.pad(first, (0,1567-len(first)), mode='constant', constant_values=-1000.)
        # second = np.pad(second, (0,1567-len(second)), mode='constant', constant_values=-1000.)
        
        img = np.stack((first, second), axis=-1)
        
        #img = pad_sequences(img.T, maxlen=1567, dtype='float32', padding='post', value=-1000.)
        img = pad_sequences(img.T, maxlen=1567, dtype='float32', padding='post', value=-9999., truncating='pre')
        
        model_type = os.environ.get('MODEL_TYPE')
        
       # import ipdb;ipdb.set_trace()
                
        if '1d_cnn_multi' in model_type:
        
            img = np.expand_dims(img, -1)
        
        # img[:,0] = first
        # img[:,1] = second
        
        #import ipdb;ipdb.set_trace()
        try:
            #img = tf.convert_to_tensor(img, dtype=tf.float32)
            #result = tf.convert_to_tensor(result, dtype=tf.float32)
            img_ls.append(img)
            result_ls.append(result)
            i += 1
        except:
            to_drop_ls.append('race/'+race.split('/')[-1].split('.')[0].replace('_', '/'))
            pass
    
    #import ipdb; ipdb.set_trace()
    #X_encoder_img = tf.ragged.stack([tf.ragged.stack(arr) for arr in img_ls], axis=0)
    #y_encoder_img = tf.ragged.stack([tf.ragged.stack(arr) for arr in result_ls], axis=0)
    X_encoder_img = tf.convert_to_tensor(np.array(img_ls))
    y_encoder_img = tf.convert_to_tensor(np.array(result_ls))
    to_drop_ls = list(dict.fromkeys(to_drop_ls))
    
    img_ls = []
    
    X_decoder_profile_batch = get_array_mongo_db(X_decoder_img_ls, table_profile)
        
    for race, type in zip(list(X_decoder_profile_batch), list(X_decoder_parcours_type)):
        
        #import ipdb;ipdb.set_trace()
        try:
            moving_average_val = moving_average_dict[type]
        except:
            import ipdb;ipdb.set_trace()
            
        if local:
            img = np.array(json_full[race])
        else:
            #img = np.array(get_array_mongo_db(race, 'good_profiles'))
            img = race

        ### rolling try
        first = moving_average(img[:,0], moving_average_val)
        second = moving_average(img[:,1], moving_average_val)
        
        #scale
        #first = np.array(list(map(min_max_0, first)))
        #second = np.array(list(map(min_max_0, first)))
        
        #pad
        # first = np.pad(first, (0,1567-len(first)), mode='constant', constant_values=-1000.)
        # second = np.pad(second, (0,1567-len(second)), mode='constant', constant_values=-1000.)
        
        img = np.stack((first, second), axis=-1)
                
        #img = pad_sequences(img.T, maxlen=1567, dtype='float32', padding='post', value=-1000.)
        img = pad_sequences(img.T, maxlen=1567, dtype='float32', padding='post', value=-9999., truncating='pre')
        model_type = os.environ.get('MODEL_TYPE')
        
        if '1d_cnn_multi' in model_type:
        
            img = np.expand_dims(img, -1)
        
        try:
            #img = tf.convert_to_tensor(img)
            img_ls.append(img)
        except:
            print(race)
    
    #X_decoder_img = tf.ragged.stack([tf.convert_to_tensor(arr) for arr in img_ls], axis=0)
    #tour_ls_img.append(np.array(img_ls))
    X_decoder_img = tf.convert_to_tensor(np.array(img_ls))
            
    return X_encoder_img, X_decoder_img, y_encoder_img, to_drop_ls


def get_full_sequence(df, riders, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap, resnet, moving_average_dict):
    
    """
    Combination function which returns full set for train/val/test:
    - merges get_new_sequence
    - merges images
    """
    
    X_decoder_num_ls = []
    y_decoder_ls = []
    X_encoder_num_no_y_ls = []
    y_encoder_num_ls = []
    
    X_img_decoder_ls = []
    X_img_encoder_ls = []
    y_img_encoder_ls = []
    
    X_encoder_num_ls = []
    
    json_full = get_all_json()
    
    
    for rider, year, tour in tqdm(riders.values):
        try:
            
            tour_data, season_data = get_season_sequence_fs(df, name=rider, year=year, tour=tour)
            
            # if 'fuse' in MODEL_TYPE:
            #     tour_data_ls, season_data_ls = split_df_fs(season_data=season_data, tour_data=tour_data, maxlen_num=maxlen_num)
                
            tour_data_ls = [tour_data]
            season_data_ls = [season_data]
                            
            for tour_df, season_df in zip(tour_data_ls, season_data_ls):
                
                if y_encoder==True:
                                    
                    X_decoder_num, y_decoder, X_encoder_num, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls=\
                            get_num_sequence_fs(season_df, tour_df, binary, rider, year, tour,  maxlen_num, maxlen_img, num_cap, img_cap,img, y_encoder)

                else:
                    X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
                            get_num_sequence_fs(season_df, tour_df, binary, rider, year, tour,  maxlen_num, maxlen_img, num_cap, img_cap,img,                            get_num_sequence_fs(season_df, tour_df, binary, rider, year, tour,  maxlen_num, maxlen_img, num_cap, img_cap,img, y_encoder)
)
                             
            #import ipdb;ipdb.set_trace()
            #print(len(X_encoder_img_ls))
            if len(X_encoder_img_ls) == 0:
                print(f'empty encoder img for {rider, year, tour}')
                pass
            
            elif len(X_decoder_num) == 0:
                print(f'empty decoder num for {rider, year, tour}')
                pass
            
            # elif X_decoder_num.shape[1] > 5:
            #     import ipdb; ipdb.set_trace()
                
            elif len(X_encoder_num) != len(X_encoder_img_ls):
                import ipdb;ipdb.set_trace()
            
            else:
                
                X_encoder_img, X_decoder_img, y_encoder_img, to_drop_ls = get_image_numpy(X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, json_full, moving_average_dict)
                #print(rider, year, tour, np.array(X_encoder_num).shape, np.array(X_encoder_img).shape) 
                
                if len(X_encoder_num) != len(X_encoder_img):
                    import ipdb;ipdb.set_trace()
                
                X_decoder_num_ls.append(X_decoder_num)
                y_decoder_ls.append(y_decoder)
                
                
                if y_encoder==True:
                    #X_encoder_num_no_y_ls.append(X_encoder_num_no_y)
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
        
        
    
    #X_decoder_num_ls = tf.convert_to_tensor(X_decoder_num_ls)
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor(default_value=-9999.)
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor(default_value=-9999.)
    
    if y_encoder:
        #y_encoder_num_ls = tf.convert_to_tensor(y_encoder_num_ls)
        #X_encoder_num_no_y_ls = tf.convert_to_tensor(X_encoder_num_no_y_ls)
        y_encoder_num_ls =  tf.ragged.stack(y_encoder_num_ls).to_tensor(default_value=-9999.)
        X_encoder_num_no_y_ls =  tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor(default_value=-9999.)
        
    else:
        #X_encoder_num_ls = tf.convert_to_tensor(X_encoder_num_ls)
        X_encoder_num_ls =  tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=-9999.)
    
    X_img_decoder_ls = tf.ragged.stack(X_img_decoder_ls).to_tensor(default_value=-9999.)
    X_img_encoder_ls = tf.ragged.stack(X_img_encoder_ls).to_tensor(default_value=-9999.)
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor(default_value=-9999.)
    if resnet:
        X_img_decoder_ls = resnet50.preprocess_input(X_img_decoder_ls)
        X_img_encoder_ls = resnet50.preprocess_input(X_img_encoder_ls)
            
    if y_encoder==True:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_no_y_ls.shape, y_encoder_num_ls.shape, X_img_decoder_ls.shape, X_img_encoder_ls.shape, y_img_encoder_ls.shape)
        return X_decoder_num_ls, y_decoder_ls, X_encoder_num_no_y_ls, y_encoder_num_ls, X_img_decoder_ls, X_img_encoder_ls, y_img_encoder_ls
    else:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_ls.shape, X_img_decoder_ls.shape, X_img_encoder_ls.shape, y_img_encoder_ls.shape)
        return X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_img_decoder_ls, X_img_encoder_ls, y_img_encoder_ls
                                 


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
                                    
            #print(len(X_encoder_img_ls))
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
                #print(rider, year, tour, np.array(X_encoder_num).shape, np.array(X_encoder_img).shape) 
                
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
        
        
        
    #X_decoder_num_ls = tf.convert_to_tensor(X_decoder_num_ls)
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor()
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor()
    
    if y_encoder:
        #y_encoder_num_ls = tf.convert_to_tensor(y_encoder_num_ls)
        #X_encoder_num_no_y_ls = tf.convert_to_tensor(X_encoder_num_no_y_ls)
        y_encoder_num_ls =  tf.ragged.stack(y_encoder_num_ls).to_tensor()
        X_encoder_num_no_y_ls =  tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor()
        
    else:
        #X_encoder_num_ls = tf.convert_to_tensor(X_encoder_num_ls)
        X_encoder_num_ls =  tf.ragged.stack(X_encoder_num_ls).to_tensor()
    
    X_img_decoder_ls = tf.ragged.stack(X_img_decoder_ls).to_tensor()
    X_img_encoder_ls = tf.ragged.stack(X_img_encoder_ls).to_tensor()
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor()
    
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
    
    merged_df = pd.read_csv('notebooks/giro_pred_df.csv', index_col = 0).drop_duplicates(subset=['name', 'race_ref'])
    riders_df = pd.read_csv('notebooks/giro_riders_df.csv', index_col = 0)
    
    merged_df.date = pd.to_datetime(merged_df.date)
    
    maxlen_num = 20
    maxlen_img = maxlen_num
    img=True
    binary='multi'
    y_encoder = False
    moving_average_val= 30
    img_cap = 999
    num_cap = img_cap
    resnet=False
    
    moving_average_dict= {1.0:moving_average_val,
                                2.0:moving_average_val,
                                3.0:moving_average_val,
                                4.0:moving_average_val,
                                5.0:moving_average_val}
    
    X_decoder_num_tensor, y_decoder_tensor, X_encoder_num_tensor, X_decoder_img_ls_tensor, X_encoder_img_ls_tensor, y_encoder_img_ls_tensor =\
        get_full_sequence(merged_df, riders_df, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
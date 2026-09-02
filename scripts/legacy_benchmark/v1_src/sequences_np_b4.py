_BENCH_SUCCESS = []  # BENCHMARK: survived-rider tracker (cleared by caller)
import datetime
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from tqdm import tqdm

import tensorflow as tf
import json

from tensorflow.keras.applications import resnet50
from tensorflow.keras.utils import to_categorical, pad_sequences

try:
    from cycling_manager.mongodb import get_array_mongo_db, get_array_ls_mongo_db
except ImportError:  # image fns removed since 2024; images are masked here anyway
    def get_array_mongo_db(*a, **k): raise RuntimeError('images masked')
    def get_array_ls_mongo_db(*a, **k): raise RuntimeError('images masked')

import os



from sklearn.preprocessing import OneHotEncoder

try:
    from cycling_manager.preprocess import get_all_json
except ImportError:  # old module path; json store bypassed here
    def get_all_json(*a, **k): return {}


from colorama import Fore, Style


def get_num_sequence(df : pd.DataFrame, name, year, tour, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap):
    
    """
    Function that returns full sequence for numerical and imgage model
    
    - gets params from get_seq in main
    - gets images and numerical data per rider
    
    """
    
    name_df = df[(df['name'] == name)].sort_values(by='date')
    
    #if img return full sequence
    #pass  # ipdb neutralized
    tour_data = df[(df['name'] == name) & (df['year'] == year) & (df['race_name'] == tour)].sort_values(by='date').drop_duplicates(subset='race_ref')
    
    tour_start = tour_data.date.min()
        # return correct target for y_decoder sequence
    if binary == 'binary':
        y_decoder = tour_data[['date', 'result_bin']].set_index('date')
    elif binary == 'multi':
        y_decoder = tour_data[['date', 'result_multi']].set_index('date')
    else:
        y_decoder = tour_data[['date', 'result']].set_index('date')    
        
    # return values for X_decoder 
    X_decoder_num = tour_data[['date', 'weight', 'height', 'birth_year', 'distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'vert_meters']].set_index('date')
        
    if X_decoder_num.shape[0]>21:
        pass  # ipdb neutralized
    
    import os
    
    ## CHECK TOUR FOR CUT OFF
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
        
        
    #season_data = df[(df['name'] == name) & (df['date'] < min(tour_data['date'])) & (df['date'] >= min(tour_data['date']) - datetime.timedelta(weeks=52))].sort_values(by='date')
    
    season_data['time'] = (tour_start - season_data.date).dt.days
    
    #missings = check_races_mongo_db(season_data, 'img_url', 'good_profiles')
        
    #season_data2 = season_data[~season_data['img_url'].isin(missings)]
    
    
   #X_encoder = season_data2[['date', 'adjusted_points','result_bin', 'result','distance', 'profile_score', '', 'startlist_quality', 'parcours_type_num', 'icon_bin','Avg. speed winner:', 'types_bin', 'gt_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height']].set_index('date')
    #X_encoder = season_data[['date', 'points','result_bin', 'result','result_multi','distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'gt_binary', 'cl_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height', 'birth_year','time_spent', 'time_to_first']].set_index('date')
    
    X_encoder = season_data[['date', 'points','result_bin', 'result','result_multi','distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'gt_binary', 'cl_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height', 'birth_year','time_spent', 'time_to_first']].set_index('date')
    
    if len(X_encoder) <= 1:
        pass
    
    else:
        #pass  # ipdb neutralized
        #X_encoder = season_data[['date', 'result_bin', 'result','distance', 'profile_score', '', 'startlist_quality', 'parcours_type_num']].set_index('date')
        #performance = X_encoder.pivot_table('points', 'date','parcours_type_num').shift(0).fillna(0).cumsum().reset_index()
        performance_profile=  X_encoder.pivot_table('points', 'date','parcours_type_num').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum().rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0: 'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
        
        performance_sprint = X_encoder.pivot_table('points', 'date','Won how:').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
        
        performance_gt = X_encoder.pivot_table('points', 'date','gt_binary').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
        
        X_encoder['one_day'] = X_encoder.race_ref.apply(lambda x: 'one_day_race' if x.split('/')[-1]=='result' else 'stage_race')
        
        performance_type = X_encoder.pivot_table('points', 'date','one_day').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
                
        X_encoder_merged = performance_profile.merge(X_encoder, on='date').merge(performance_sprint, on='date').merge(performance_gt, on='date').merge(performance_type, on='date').set_index('date')#.merge(performance_gt, on='date').set_index('date')
        
        pass  # ipdb neutralized
        
        X_encoder_merged.dropna(inplace=True)
        
        #pass  # ipdb neutralized
        
        for i in ['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 1, 'one_day_race', 'stage_race']:
            if i not in X_encoder_merged.columns:
                X_encoder_merged[i] = 0.0
                
        X_encoder_merged.rename({1:'gt_score'}, axis=1, inplace=True)
                
        #pass  # ipdb neutralized
            
        #X_encoder3 = X_encoder_merged[['fl', 'mo_fl', 'hi_fl', 'hi_hi', 'mo_mo','result', 'result_bin', 'startlist_quality', 'icon_bin','Avg. speed winner:', 'types_bin', 'gt_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height']]
        #X_encoder3 = X_encoder_merged[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_binary', 'cl_binary', 'result', 'result_bin', 'result_multi','startlist_quality', 'time', 'race_ref', 'weight', 'height','birth_year','time_spent', 'time_to_first', 'parcours_type_num']]
        X_encoder3 = X_encoder_merged[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race', 'result', 'result_bin', 'result_multi','startlist_quality', 'Won how:', 'time', 'race_ref', 'weight', 'height','birth_year','time_spent', 'time_to_first', 'parcours_type_num', 'gt_binary', 'cl_binary']]

        
        #adding to decoder
        try:
            pretour_performance = X_encoder3.iloc[-1][['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race']]  # BENCHMARK: fixed 'one_day' typo -> decoder now 21 feats (matches checkpoint)
            X_decoder_num[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race']] = pretour_performance
        except Exception as e:
            print(e)
            #pass  # ipdb neutralized
        
        X_encoder3.dropna(inplace=True)
        
        X_encoder_img_df = X_encoder3.copy()
        X_encoder3 = X_encoder3.drop(columns=['race_ref', 'parcours_type_num'])
        #pass  # ipdb neutralized
        
        
        #drop sequence if len is below 25% of maxlen
        if len(X_encoder3)<int(np.round(maxlen_num*0.25)):
            
            X_encoder_num = X_encoder3[X_encoder3['result']<=num_cap].tail(maxlen_num)
            print(f'passed for {name, year, tour} due to less then 25%')
            pass
        
        else:
            
            # one hot encode how won
            encoder = OneHotEncoder(handle_unknown='ignore')
            encoder_df = pd.DataFrame(encoder.fit_transform(X_encoder3[['Won how:']]).toarray())
            X_encoder4 = X_encoder3.reset_index().join(encoder_df).set_index('date').drop(columns='Won how:')
            #X_encoder4 = X_encoder3
            #pass  # ipdb neutralized
            X_encoder_last_df = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
        
            #split for typing
            X_encoder_num = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
            
            X_encoder_num_no_y = X_encoder_num.drop(columns=['result', 'result_bin'])
            if binary=='binary':
                #pass  # ipdb neutralized

                y_encoder_num = X_encoder_num[['result_bin']]
                X_encoder_num = X_encoder_num.drop(columns=['result', 'result_multi'])
                
            elif binary=='multi':
                y_encoder_num = X_encoder_num[['result_multi']]
                X_encoder_num = X_encoder_num.drop(columns=['result', 'result_bin'])
                
            elif binary=='regression':
                y_encoder_num = X_encoder_num[['result']]
                X_encoder_num = X_encoder_num.drop(columns=['result_bin', 'result_multi'])
                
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
                
                y_encoder_num = tf.convert_to_tensor(y_encoder_num.to_numpy())
                
                #if no image needed
                if img == False:
                    
                    if y_encoder == False:
                        return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num
                        
                    else:
                        return X_decoder_num, y_decoder,X_encoder_num
                
                #if image needed
                else:
                    #pass  # ipdb neutralized
                    X_decoder_img_ls = tour_data[['race_ref', 'parcours_type_num']].sort_values(by='race_ref')
                        
                    X_encoder_img = X_encoder_img_df[X_encoder_img_df['result']<=img_cap].tail(maxlen_img)
                    X_encoder_img_ls = X_encoder_img[['race_ref', 'parcours_type_num']]
                    if len(X_encoder_img_ls) == 0:
                        pass  # ipdb neutralized
                        
                    if len(X_encoder_img_ls) != len(X_encoder_num):
                        pass  # ipdb neutralized
                        
                    y_encoder_img_ls = list(X_encoder_img.result_bin)
                    
                    if y_encoder == True:
                        
                        return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls
                        
                    else:
                        return X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls


def min_max_0(x):
    return (x - 280.0)/280.0

def min_max_1(x):
    return (x - 2800.0)/2800.0
    #return (x - 0.0)/(1240.0 - 0.0)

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
    
    
    #pass  # ipdb neutralized
    img_ls = []
    result_ls = []
    to_drop_ls = []
    #tour_ls_img = []
    
    #pass  # ipdb neutralized
    
    i = 0
    
    MONGO_PROFILES = "profiles_tour_de_france"
    
    X_encoder_img_ls = get_array_ls_mongo_db(X_encoder_img_ls, MONGO_PROFILES)
    
    for race ,result, type in zip(list(X_encoder_img_ls), list(y_encoder_img_ls), list(X_encoder_parcours_type)):
        #pass  # ipdb neutralized
        #pass  # ipdb neutralized
        if type != np.nan:
            moving_average_val = moving_average_dict[type]
        else:
            pass  # ipdb neutralized
        
        if local:
            img = np.array(json_full[race])
        else:
            img = np.array(race)

        ### rolling try
        if MONGO_PROFILES == 'profiles_tour_de_france':
            first = moving_average(img[:,0], n = moving_average_val)
            second = moving_average(img[:,1], n = moving_average_val)
            
            #scale
            first = np.array(list(map(min_max_0, img[:,0])))
            second = np.array(list(map(min_max_0, img[:,1])))
            
            #pad
            # first = np.pad(first, (0,1567-len(first)), mode='constant', constant_values=-1000.)
            # second = np.pad(second, (0,1567-len(second)), mode='constant', constant_values=-1000.)
            
            img = np.stack((first, second), axis=-1)
        
        elif MONGO_PROFILES == 'untreated_good_json':
            img = moving_average(img, n = moving_average_val)
            img = np.array(list(map(min_max_1, img)))
            img = np.expand_dims(img, -1)

                
        img = pad_sequences(img.T, maxlen=1499, dtype='float32', padding='post', value=-1000.)
        
        model_type = os.environ.get('MODEL_TYPE')
        
        if model_type == '1d_cnn_multi':
        
            img = np.expand_dims(img, -1)
        
        # img[:,0] = first
        # img[:,1] = second
        
        #pass  # ipdb neutralized
        try:
            #img = tf.convert_to_tensor(img, dtype=tf.float32)
            #result = tf.convert_to_tensor(result, dtype=tf.float32)
            img_ls.append(img)
            result_ls.append(result)
            i += 1
        except:
            to_drop_ls.append('race/'+race.split('/')[-1].split('.')[0].replace('_', '/'))
            pass
    
    #pass  # ipdb neutralized
    #X_encoder_img = tf.ragged.stack([tf.ragged.stack(arr) for arr in img_ls], axis=0)
    #y_encoder_img = tf.ragged.stack([tf.ragged.stack(arr) for arr in result_ls], axis=0)
    X_encoder_img = tf.convert_to_tensor(np.array(img_ls))
    y_encoder_img = tf.convert_to_tensor(np.array(result_ls))
    to_drop_ls = list(dict.fromkeys(to_drop_ls))
    
    img_ls = []
    
    #pass  # ipdb neutralized
    
    X_decoder_img_ls = get_array_ls_mongo_db(X_decoder_img_ls, MONGO_PROFILES)
    
        
    for race, type in zip(list(X_decoder_img_ls), list(X_decoder_parcours_type)):
        
        #pass  # ipdb neutralized
        try:
            moving_average_val = moving_average_dict[type]
        except:  # noqa: fail-loud (faithful 2024 extraction)
            pass  # ipdb neutralized
            
        if local:
            img = np.array(json_full[race])
        else:
            img = np.array(race)
        ### rolling try
        if MONGO_PROFILES == 'profiles_tour_de_france':

            first = moving_average(img[:,0], moving_average_val)
            second = moving_average(img[:,1], moving_average_val)
            
            #scale
            first = np.array(list(map(min_max_0, first)))
            second = np.array(list(map(min_max_0, first)))
            
            #pad
            # first = np.pad(first, (0,1567-len(first)), mode='constant', constant_values=-1000.)
            # second = np.pad(second, (0,1567-len(second)), mode='constant', constant_values=-1000.)
            
            img = np.stack((first, second), axis=-1)

        elif MONGO_PROFILES == 'untreated_good_json':
            img = moving_average(img, n = moving_average_val)
            img = np.array(list(map(min_max_1, img)))
            img = np.expand_dims(img, -1)
            
        img = pad_sequences(img.T, maxlen=1499, dtype='float32', padding='post', value=-1000.)
        
        model_type = os.environ.get('MODEL_TYPE')
        
        if model_type == '1d_cnn_multi':
        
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
    
    json_full = {}  # BENCHMARK: images masked
    
    
    for rider, year, tour in tqdm(riders.values):
        try:
            if y_encoder==True:
                X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls=\
                        get_num_sequence(df, rider, year, tour, maxlen_num = maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap)
            else:
                X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
                        get_num_sequence(df, rider, year, tour, maxlen_num = maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=False, num_cap=num_cap, img_cap=img_cap)
                                    
                                    
            #pass  # ipdb neutralized
            #print(len(X_encoder_img_ls))
            if len(X_encoder_img_ls) == 0:
                print(f'empty encoder img for {rider, year, tour}')
                pass
            
            elif len(X_decoder_num) == 0:
                print(f'empty decoder num for {rider, year, tour}')
                pass
            
            # elif X_decoder_num.shape[1] > 5:
            #     print(X_decoder_num.shape[1])
            #     pass  # ipdb neutralized
                
            elif len(X_encoder_num) != len(X_encoder_img_ls):
                print(len(X_encoder_num), len(X_encoder_img_ls))
                pass  # ipdb neutralized
            
            else:
                
                X_encoder_img = np.full((len(X_encoder_img_ls), 2, 1499), -9999., dtype='float32'); X_decoder_img = np.full((len(X_decoder_img_ls), 2, 1499), -9999., dtype='float32'); y_encoder_img = list(y_encoder_img_ls); to_drop_ls = []  # BENCHMARK: masked images
                #print(rider, year, tour, np.array(X_encoder_num).shape, np.array(X_encoder_img).shape) 
                
                if len(X_encoder_num) != len(X_encoder_img):
                    print(len(X_encoder_num), len(X_encoder_img))
                    pass  # ipdb neutralized
                
                X_decoder_num_ls.append(X_decoder_num)
                y_decoder_ls.append(y_decoder)
                _BENCH_SUCCESS.append(rider)  # BENCHMARK: track survived riders for alignment


                if y_encoder==True:
                    X_encoder_num_no_y_ls.append(X_encoder_num_no_y)
                    y_encoder_num_ls.append(y_encoder_num)
                
                else:
                    X_encoder_num_ls.append(X_encoder_num)
                
                X_img_decoder_ls.append(X_decoder_img)
                X_img_encoder_ls.append(X_encoder_img)
                y_img_encoder_ls.append(y_encoder_img)
                                
        except Exception as t:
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
    
    json_full = {}  # BENCHMARK: images masked
        
    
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
                pass  # ipdb neutralized
            
            else:
                
                X_encoder_img = np.full((len(X_encoder_img_ls), 2, 1499), -9999., dtype='float32'); X_decoder_img = np.full((len(X_decoder_img_ls), 2, 1499), -9999., dtype='float32'); y_encoder_img = list(y_encoder_img_ls); to_drop_ls = []  # BENCHMARK: masked images
                #print(rider, year, tour, np.array(X_encoder_num).shape, np.array(X_encoder_img).shape) 
                
                X_decoder_num_ls.append(X_decoder_num)
                y_decoder_ls.append(y_decoder)
                _BENCH_SUCCESS.append(rider)  # BENCHMARK: track survived riders for alignment


                if y_encoder==True:
                    X_encoder_num_no_y_ls.append(X_encoder_num_no_y)
                    y_encoder_num_ls.append(y_encoder_num)
                
                else:
                    X_encoder_num_ls.append(X_encoder_num)
                
                X_img_decoder_ls.append(X_decoder_img)
                X_img_encoder_ls.append(X_encoder_img)
                y_img_encoder_ls.append(y_encoder_img)
                                
        except Exception as t:
            print(t)
            print(rider, year, tour)
            pass
        
        
        
    #X_decoder_num_ls = tf.convert_to_tensor(X_decoder_num_ls)
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor(default_value=-1000.)
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor(default_value=-1000.)
    
    if y_encoder:
        #y_encoder_num_ls = tf.convert_to_tensor(y_encoder_num_ls)
        #X_encoder_num_no_y_ls = tf.convert_to_tensor(X_encoder_num_no_y_ls)
        y_encoder_num_ls =  tf.ragged.stack(y_encoder_num_ls).to_tensor(default_value=-1000.)
        X_encoder_num_no_y_ls =  tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor(default_value=-1000.)
        
    else:
        #X_encoder_num_ls = tf.convert_to_tensor(X_encoder_num_ls)
        X_encoder_num_ls =  tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=-1000.)
    
    X_img_decoder_ls = tf.ragged.stack(X_img_decoder_ls).to_tensor(default_value=-1000.)
    X_img_encoder_ls = tf.ragged.stack(X_img_encoder_ls).to_tensor(default_value=-1000.)
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor(default_value=-1000.)
    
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
        from cycling_manager.preprocess import *
        df = preprocess(get_data(local=False))
        
   
        moving_average_dict= {1.0:1,
                              2.0:1,
                              3.0:1,
                              4.0:1,
                              5.0:1}
        y_encoder_get=True
        start = 2019
        end = 2023
        df_train, df_val, df_test = split(df, end = end, start = start)
        pass  # ipdb neutralized
        import random

        riders = df_train[['name', 'year', 'race_name']].iloc[0:50]
        # riders['tour'] = 'classics'
        maxlen_num = random.choice([15, 20])
        maxlen_img = maxlen_num
        img = True,
        binary = 'multi',
        y_encoder = False,
        num_cap = 999,
        img_cap = 999,
        resnet = False,
        
        X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
    get_full_sequence(df, riders, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)              
        pass  # ipdb neutralized

            
        
    except Exception as e:
            print(e)
            import ipdb, traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            ipdb.post_mortem(tb)
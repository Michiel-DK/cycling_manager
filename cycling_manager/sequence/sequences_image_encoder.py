import os
# Disable MPS (Apple GPU) BEFORE importing TensorFlow to avoid Metal shader errors
os.environ['TF_DISABLE_MPS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import datetime
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial

import tensorflow as tf
# Actually hide GPU from TensorFlow
tf.config.set_visible_devices([], 'GPU')
import json

from tensorflow.keras.applications import resnet50
from tensorflow.keras.utils import to_categorical, pad_sequences

import os

import cv2


from sklearn.preprocessing import OneHotEncoder

from cycling_manager.preprocessing.preprocess_v2 import get_all_json
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.sequence.sequence_plot import *

from cycling_manager.params import ENCODER_TOTAL_FEATURES, DECODER_TOTAL_FEATURES, MASK_VALUE
from cycling_manager.mongodb import *



from colorama import Fore, Style


def get_num_sequence(df : pd.DataFrame, name, year, tour, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap):
    
    """
    Function that returns full sequence for numerical and imgage model
    
    - gets params from get_seq in main
    - gets images and numerical data per rider
    
    """
    
    name_df = df[(df['name'] == name)].sort_values(by='date')
    
    #if img return full sequence
    tour_data = df[(df['name'] == name) & (df['year'] == year) & (df['race_name'] == tour)].sort_values(by='date').drop_duplicates(subset='race_ref')
    
    tour_start = tour_data.date.min()
        # return correct target for y_decoder sequence
    if binary == 'binary':
        y_decoder = tour_data[['date', 'result_bin']].set_index('date')
    elif binary == 'multi':
        y_decoder = tour_data[['date', 'result_multi']].set_index('date')
    else:
        y_decoder = tour_data[['date', 'result']].set_index('date')

    # Raw result for position-based sample weights (not fed to model)
    result_positions = tour_data[['date', 'result']].set_index('date')

    # return values for X_decoder 
    X_decoder_num = tour_data[['date', 'sin_date', 'cos_date', 'weight', 'height', 'birth_year', 'distance','profile_score', 'startlist_quality', 'parcours_type_num', 'vert_meters']].set_index('date')
        
    if X_decoder_num.shape[0]>21:
        print(f"WARNING: decoder has {X_decoder_num.shape[0]} timesteps (>21) for {name}, {year}, {tour}")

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
    
   # season_data['time'] = (tour_start - season_data.date).dt.days
    
    #missings = check_races_mongo_db(season_data, 'img_url', 'good_profiles')
        
    #season_data2 = season_data[~season_data['img_url'].isin(missings)]
    
    
   #X_encoder = season_data2[['date', 'adjusted_points','result_bin', 'result','distance', 'profile_score', '', 'startlist_quality', 'parcours_type_num', 'icon_bin','Avg. speed winner:', 'types_bin', 'gt_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height']].set_index('date')
    #X_encoder = season_data[['date', 'points','result_bin', 'result','result_multi','distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'gt_binary', 'cl_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height', 'birth_year','time_spent', 'time_to_first']].set_index('date')
    
    # Deduplicate by race_ref before building rolling features.
    # Duplicate race_refs (same race appearing multiple times on same date)
    # cause pivot_table to collapse rows, then merge back produces fewer rows
    # than the image list → shape mismatch. This fixes 16% of skipped riders.
    season_data = season_data.drop_duplicates(subset='race_ref', keep='first')

    X_encoder = season_data[['date', 'sin_date', 'cos_date', 'points','result_bin', 'result','result_multi','distance', \
        'profile_score', 'startlist_quality', 'parcours_type_num', 'gt_binary', 'cl_binary', 'won_how', 'race_ref', 'weight', \
            'height', 'birth_year','time_spent', 'time_to_first', 'vert_meters', 'won_how_bunch', 'won_how_not', 'won_how_reduced', 'won_how_solo','won_how_tt']].set_index('date')
    
    if len(X_encoder) <= 1:
        pass
    
    else:
        #X_encoder = season_data[['date', 'result_bin', 'result','distance', 'profile_score', '', 'startlist_quality', 'parcours_type_num']].set_index('date')
        #performance = X_encoder.pivot_table('points', 'date','parcours_type_num').shift(0).fillna(0).cumsum().reset_index()
        performance_profile=  X_encoder.pivot_table('points', 'date','parcours_type_num').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum().rename(columns={1.0 : 'fl', 2.0:'hi_fl', 3.0: 'hi_hi', 4.0:'mo_fl', 5.0:'mo_mo'})
        
        performance_sprint = X_encoder.pivot_table('points', 'date','won_how').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
        
        performance_gt = X_encoder.pivot_table('points', 'date','gt_binary').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
        
        X_encoder['one_day'] = X_encoder.race_ref.apply(lambda x: 'one_day_race' if x.split('/')[-1]=='result' else 'stage_race')
        
        performance_type = X_encoder.pivot_table('points', 'date','one_day').fillna(0).shift(1).reset_index().rolling('500d', on='date').sum()
                
        X_encoder_merged = performance_profile.merge(X_encoder, on='date').merge(performance_sprint, on='date').merge(performance_gt, on='date').merge(performance_type, on='date').set_index('date')#.merge(performance_gt, on='date').set_index('date')
        
        X_encoder_merged.dropna(inplace=True)

        for i in ['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 1, 'one_day_race', 'stage_race']:
            if i not in X_encoder_merged.columns:
                X_encoder_merged[i] = 0.0
                
        X_encoder_merged.rename({1:'gt_score'}, axis=1, inplace=True)

        #X_encoder3 = X_encoder_merged[['fl', 'mo_fl', 'hi_fl', 'hi_hi', 'mo_mo','result', 'result_bin', 'startlist_quality', 'icon_bin','Avg. speed winner:', 'types_bin', 'gt_binary', 'Won how:', 'time', 'race_ref', 'weight', 'height']]
        #X_encoder3 = X_encoder_merged[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_binary', 'cl_binary', 'result', 'result_bin', 'result_multi','startlist_quality', 'time', 'race_ref', 'weight', 'height','birth_year','time_spent', 'time_to_first', 'parcours_type_num']]
        X_encoder3 = X_encoder_merged[['race_ref',
            'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race', 'weight', 'height','birth_year',
                                       'result', 'result_bin', 'result_multi', 'won_how',  'time_spent', 'time_to_first',
                                       'vert_meters', 'distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'gt_binary', 'cl_binary', 'sin_date', 'cos_date', 'won_how_bunch', 'won_how_not', 'won_how_reduced', 'won_how_solo','won_how_tt']]
        
        #adding to decoder
        try:
            pretour_performance = X_encoder3.iloc[-1][['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race']]
            X_decoder_num[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race']] = pretour_performance
        except Exception as e:
            print(e)
        X_encoder3.dropna(inplace=True)

        X_encoder_img_df = X_encoder3.copy()
        X_encoder3 = X_encoder3.drop(columns=['race_ref'])

        #drop sequence if len is below 25% of maxlen
        if len(X_encoder3)<int(np.round(maxlen_num*0.25)):

            X_encoder_num = X_encoder3[X_encoder3['result']<=num_cap].tail(maxlen_num)
            print(f'passed for {name, year, tour} due to less then 25%')
            pass
        
        else:
            
            # one hot encode how won
            #encoder = OneHotEncoder(handle_unknown='ignore')
            #encoder_df = pd.DataFrame(encoder.fit_transform(X_encoder3[['Won how:']]).toarray())
            X_encoder4 = X_encoder3.drop(columns='won_how')#.reset_index().join(encoder_df).set_index('date').drop(columns='Won how:')
            #X_encoder4 = X_encoder3
            X_encoder_last_df = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
        
            #split for typing
            X_encoder_num = X_encoder4[X_encoder4['result']<=num_cap].tail(maxlen_num)
            
            X_encoder_num_no_y = X_encoder_num.drop(columns=['result', 'result_bin'])
            if binary=='binary':
                y_encoder_num = X_encoder_num[['result_bin']]
                X_encoder_num = X_encoder_num.drop(columns=['result', 'result_multi'])
                
            elif binary=='multi':
                y_encoder_num = X_encoder_num[['result_multi']]
                X_encoder_num = X_encoder_num.drop(columns=['result', 'result_bin'])
                
            elif binary=='regression':
                y_encoder_num = X_encoder_num[['result']]
                X_encoder_num = X_encoder_num.drop(columns=['result_bin', 'result_multi'])
                
            assert X_encoder_num.shape[1] == ENCODER_TOTAL_FEATURES, (
                f"Encoder feature count mismatch for {name}, {year}, {tour}: "
                f"got {X_encoder_num.shape[1]}, expected {ENCODER_TOTAL_FEATURES}"
            )

            if X_encoder_num.isna().sum().sum() > 0:
                print(Fore.RED + f"\n passed for {name, year, tour} due to nan" + Style.RESET_ALL)
                return None

            elif len(y_encoder_num) == 0:
                print(Fore.RED + f"\n passed for {name, year, tour} due to y_encoder empty" + Style.RESET_ALL)
                return None
            
            else:
                X_decoder_num = X_decoder_num.astype('float')
                X_decoder_num = X_decoder_num[['fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo', 'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other', 'gt_score', 'one_day_race', 'stage_race', 'weight', 'height','birth_year',
                                       'vert_meters', 'distance', 'profile_score', 'startlist_quality', 'parcours_type_num', 'sin_date', 'cos_date']]

                assert X_decoder_num.shape[1] == DECODER_TOTAL_FEATURES, (
                    f"Decoder feature count mismatch for {name}, {year}, {tour}: "
                    f"got {X_decoder_num.shape[1]}, expected {DECODER_TOTAL_FEATURES}"
                )

                X_decoder_num = tf.convert_to_tensor(X_decoder_num.to_numpy())
                y_decoder = y_decoder.astype('float')
                y_decoder = tf.convert_to_tensor(y_decoder.to_numpy())
                result_positions = result_positions.astype('float')
                result_positions = tf.convert_to_tensor(result_positions.to_numpy())
                
                if X_encoder_num.to_numpy().shape[-1]<33:
                    print(f"WARNING: encoder has {X_encoder_num.to_numpy().shape[-1]} features (<33) for {name}, {year}, {tour}")
                    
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
                    X_decoder_img_ls = tour_data.sort_values(by='date')[['race_ref', 'parcours_type_num']]
                    
                    X_encoder_img = X_encoder_img_df[X_encoder_img_df['result']<=img_cap].tail(maxlen_img)
                    X_encoder_img_ls = X_encoder_img[['race_ref', 'parcours_type_num']]
                    if len(X_encoder_img_ls) == 0:
                        print(f"WARNING: encoder img list is empty for {name}, {year}, {tour}")

                    if len(X_encoder_img_ls) != len(X_encoder_num):
                        print(f"WARNING: encoder img/num length mismatch for {name}, {year}, {tour} — skipping rider")
                        return None

                    y_encoder_img_ls = list(X_encoder_img.result_bin)
                                        
                    if y_encoder == True:
                        
                        return X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls
                        
                    else:
                        return X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, result_positions


def get_encoder_image(X_decoder_img_ls, X_encoder_img_ls, prefetched=None):
    """Fetch profile + finish images for encoder and decoder sequences.

    If prefetched dict is provided, looks up images from it instead of
    querying MongoDB (bulk prefetch optimization — S19-4).

    Args:
        X_decoder_img_ls: DataFrame with race_ref column (decoder/tour races)
        X_encoder_img_ls: DataFrame with race_ref column (encoder/season races)
        prefetched: Optional dict of {collection_name: {img_url: array}}

    Returns:
        tuple: (encoder_profile, encoder_finish, decoder_profile, decoder_finish) or None
    """
    X_encoder_urls = ["_".join(race.split('/')[1:])+'.jpg' for race in X_encoder_img_ls.race_ref]
    X_decoder_urls = ["_".join(race.split('/')[1:])+'.jpg' for race in X_decoder_img_ls.race_ref]

    MONGO_PROFILES = os.getenv('MONGO_PROFILES')
    MONGO_FINISH = os.getenv('MONGO_FINISH')

    if prefetched:
        # Use bulk-prefetched images
        prof_cache = prefetched.get(MONGO_PROFILES, {})
        fin_cache = prefetched.get(MONGO_FINISH, {})

        enc_prof = [prof_cache[u] for u in X_encoder_urls if u in prof_cache]
        enc_fin = [fin_cache[u] for u in X_encoder_urls if u in fin_cache]
        dec_prof = [prof_cache[u] for u in X_decoder_urls if u in prof_cache]
        dec_fin = [fin_cache[u] for u in X_decoder_urls if u in fin_cache]

        if len(enc_prof) != len(X_encoder_urls) or len(enc_fin) != len(X_encoder_urls):
            return None
        if len(dec_prof) != len(X_decoder_urls) or len(dec_fin) != len(X_decoder_urls):
            return None

        return np.array(enc_prof), np.array(enc_fin), np.array(dec_prof), np.array(dec_fin)

    # Fallback: per-rider MongoDB queries
    if 'encoded' in MONGO_PROFILES:
        X_encoder_profile = np.array(get_array_mongo_db(X_encoder_urls, MONGO_PROFILES))
        X_encoder_finish = np.array(get_array_mongo_db(X_encoder_urls, MONGO_FINISH))
        X_decoder_profile = np.array(get_array_mongo_db(X_decoder_urls, MONGO_PROFILES))
        X_decoder_finish = np.array(get_array_mongo_db(X_decoder_urls, MONGO_FINISH))
        return X_encoder_profile, X_encoder_finish, X_decoder_profile, X_decoder_finish

    elif 'raw' in MONGO_PROFILES:
        X_encoder_profile = get_processed_array_mongo_db(X_encoder_urls, MONGO_PROFILES)
        X_encoder_finish = get_processed_array_mongo_db(X_encoder_urls, MONGO_FINISH)
        X_decoder_profile = get_processed_array_mongo_db(X_decoder_urls, MONGO_PROFILES)
        X_decoder_finish = get_processed_array_mongo_db(X_decoder_urls, MONGO_FINISH)

        if len(X_decoder_profile) != len(X_decoder_finish):
            print(f"WARNING: decoder profile/finish length mismatch — skipping rider")
            return None

        return X_encoder_profile, X_encoder_finish, X_decoder_profile, X_decoder_finish
        


def process_single_rider(args, df, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap):
    """
    Process one rider - runs in parallel worker.
    Returns dict of all data for that rider, or None if failed.
    """
    rider, year, tour = args
    try:
        if y_encoder:
            X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, \
            X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls = \
                get_num_sequence(df, rider, year, tour, maxlen_num=maxlen_num, 
                               maxlen_img=maxlen_img, img=img, binary=binary, 
                               y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap)
        else:
            X_decoder_num, y_decoder, X_encoder_num, \
            X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls = \
                get_num_sequence(df, rider, year, tour, maxlen_num=maxlen_num, 
                               maxlen_img=maxlen_img, img=img, binary=binary, 
                               y_encoder=False, num_cap=num_cap, img_cap=img_cap)
        
        # Validation checks
        if len(X_encoder_img_ls) == 0:
            print(f'empty encoder img for {rider, year, tour}')
            return None
        
        if len(X_decoder_num) == 0:
            print(f'empty decoder num for {rider, year, tour}')
            return None
        
        if not y_encoder and len(X_encoder_num) != len(X_encoder_img_ls):
            print(f'length mismatch for {rider, year, tour}')
            return None
        
        # Get images
        X_encoder_profile, X_encoder_finish, X_decoder_profile, X_decoder_finish = \
            get_encoder_image(X_decoder_img_ls, X_encoder_img_ls)
        
        if not y_encoder and len(X_encoder_num) != len(X_encoder_profile):
            print(f'profile/finish length mismatch for {rider, year, tour}')
            return None
        
        # Return all data for this rider
        if y_encoder:
            return {
                'X_decoder_num': X_decoder_num,
                'y_decoder': y_decoder,
                'X_encoder_num_no_y': X_encoder_num_no_y,
                'y_encoder_num': y_encoder_num,
                'X_decoder_profile': X_decoder_profile,
                'X_decoder_finish': X_decoder_finish,
                'X_encoder_profile': X_encoder_profile,
                'X_encoder_finish': X_encoder_finish,
                'y_img_encoder': y_encoder_img_ls
            }
        else:
            return {
                'X_decoder_num': X_decoder_num,
                'y_decoder': y_decoder,
                'X_encoder_num': X_encoder_num,
                'X_decoder_profile': X_decoder_profile,
                'X_decoder_finish': X_decoder_finish,
                'X_encoder_profile': X_encoder_profile,
                'X_encoder_finish': X_encoder_finish,
                'y_img_encoder': y_encoder_img_ls
            }
            
    except Exception as e:
        print(f"Error processing {rider, year, tour}: {e}")
        return None


def get_full_sequence(df, riders, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap, resnet, n_workers=None):
    
    """
    Combination function which returns full set for train/val/test.
    NOTE: Sequential processing is faster for MongoDB I/O operations.
    """
    
    X_decoder_num_ls = []
    X_encoder_num_ls = []
    y_decoder_ls = []
    result_positions_ls = []

    X_encoder_num_no_y_ls = []
    y_encoder_num_ls = []

    X_profile_decoder_ls = []
    X_finish_decoder_ls = []
    X_profile_encoder_ls = []
    X_finish_encoder_ls = []
    y_img_encoder_ls = []
    
    # S19-4: Bulk prefetch images before the rider loop.
    # Only works for 'encoded' collections (stored as 'array' field).
    # For 'raw' collections, images need per-image cv2 preprocessing — no bulk benefit.
    MONGO_PROFILES = os.getenv('MONGO_PROFILES')
    MONGO_FINISH = os.getenv('MONGO_FINISH')
    prefetched = None

    if img and MONGO_PROFILES and MONGO_FINISH and 'encoded' in MONGO_PROFILES:
        all_img_urls = list(df['img_url'].dropna().unique())
        print(f"Bulk prefetching {len(all_img_urls)} images from {MONGO_PROFILES} + {MONGO_FINISH}...")

        from cycling_manager.mongodb import get_mongo_client
        client = get_mongo_client()
        db = client.cycling_db

        prof_cache = {}
        for doc in db[MONGO_PROFILES].find({'img_url': {'$in': all_img_urls}}, {'img_url': 1, 'array': 1, '_id': 0}):
            prof_cache[doc['img_url']] = np.array(doc['array'])

        fin_cache = {}
        for doc in db[MONGO_FINISH].find({'img_url': {'$in': all_img_urls}}, {'img_url': 1, 'array': 1, '_id': 0}):
            fin_cache[doc['img_url']] = np.array(doc['array'])

        prefetched = {MONGO_PROFILES: prof_cache, MONGO_FINISH: fin_cache}
        print(f"Prefetched: {len(prof_cache)} profiles, {len(fin_cache)} finish images")
    elif img and MONGO_PROFILES:
        print(f"Using per-rider MongoDB queries (raw mode: {MONGO_PROFILES})")

    skipped_nan = 0
    skipped_empty = 0
    skipped_mismatch = 0
    skipped_error = 0

    print(f"\n{Fore.CYAN}Processing {len(riders)} riders...{Style.RESET_ALL}")

    pbar = tqdm(riders.values, desc="Building sequences", total=len(riders))
    for rider, year, tour in pbar:
        try:
            seq_result = get_num_sequence(df, rider, year, tour, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap)

            if seq_result is None:
                tqdm.write(f'get_num_sequence returned None for {rider, year, tour} — skipping rider')
                skipped_nan += 1
                continue

            if y_encoder==True:
                X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, result_positions = seq_result
            else:
                X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls, result_positions = seq_result

            if len(X_encoder_img_ls) == 0:
                tqdm.write(f'empty encoder img for {rider, year, tour}')
                skipped_empty += 1
                continue

            elif len(X_decoder_num) == 0:
                tqdm.write(f'empty decoder num for {rider, year, tour}')
                skipped_empty += 1
                continue

            elif len(X_encoder_num) != len(X_encoder_img_ls):
                tqdm.write(f'WARNING: length mismatch {len(X_encoder_num)} vs {len(X_encoder_img_ls)} for {rider, year, tour} — skipping rider')
                skipped_mismatch += 1
                continue

            else:
                image_result = get_encoder_image(X_decoder_img_ls, X_encoder_img_ls, prefetched=prefetched)

                if image_result is None:
                    tqdm.write(f'WARNING: image retrieval returned None for {rider, year, tour} — skipping rider')
                    skipped_mismatch += 1
                    continue

                X_encoder_profile, X_encoder_finish, X_decoder_profile, X_decoder_finish = image_result

                if len(X_encoder_num) != len(X_encoder_profile) or len(X_encoder_num) != len(X_encoder_finish):
                    tqdm.write(f'WARNING: shape mismatch {len(X_encoder_num)} vs {len(X_encoder_profile)} vs {len(X_encoder_finish)} for {rider, year, tour} — skipping rider')
                    skipped_mismatch += 1
                    continue
                
                X_decoder_num_ls.append(X_decoder_num)
                y_decoder_ls.append(y_decoder)
                result_positions_ls.append(result_positions)

                if y_encoder==True:
                    X_encoder_num_no_y_ls.append(X_encoder_num_no_y)
                    y_encoder_num_ls.append(y_encoder_num)
                else:
                    X_encoder_num_ls.append(X_encoder_num)
                
                y_img_encoder_ls.append(y_encoder_img_ls)
                
                X_profile_decoder_ls.append(X_decoder_profile)
                X_finish_decoder_ls.append(X_decoder_finish)
                
                X_profile_encoder_ls.append(X_encoder_profile)
                X_finish_encoder_ls.append(X_encoder_finish)
                                
        except TypeError as t:
                tqdm.write(str(t))
                skipped_error += 1

    total_processed = len(riders)
    total_skipped = skipped_nan + skipped_empty + skipped_mismatch + skipped_error
    print(f"Sequence summary: {total_processed - total_skipped}/{total_processed} riders used, "
          f"{total_skipped} skipped (nan={skipped_nan}, empty={skipped_empty}, "
          f"mismatch={skipped_mismatch}, error={skipped_error})")

    print(f"\n{Fore.YELLOW}Converting to tensors ({len(X_decoder_num_ls)} sequences)...{Style.RESET_ALL}")
    #X_decoder_num_ls = tf.convert_to_tensor(X_decoder_num_ls)
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor(default_value=MASK_VALUE)
    print(f"{Fore.GREEN}✓ Decoder num converted{Style.RESET_ALL}")
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor(default_value=MASK_VALUE)
    result_positions_ls = tf.ragged.stack(result_positions_ls).to_tensor(default_value=0.)
    print(f"{Fore.GREEN}✓ Decoder y + result_positions converted{Style.RESET_ALL}")
    
    if y_encoder:
        #y_encoder_num_ls = tf.convert_to_tensor(y_encoder_num_ls)
        #X_encoder_num_no_y_ls = tf.convert_to_tensor(X_encoder_num_no_y_ls)
        y_encoder_num_ls =  tf.ragged.stack(y_encoder_num_ls).to_tensor(default_value=MASK_VALUE)
        print(f"{Fore.GREEN}✓ Encoder y converted{Style.RESET_ALL}")
        X_encoder_num_no_y_ls =  tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor(default_value=MASK_VALUE)
        print(f"{Fore.GREEN}✓ Encoder num (no y) converted{Style.RESET_ALL}")
        
    else:
        #X_encoder_num_ls = tf.convert_to_tensor(X_encoder_num_ls)
        X_encoder_num_ls =  tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=MASK_VALUE)
        print(f"{Fore.GREEN}✓ Encoder num converted{Style.RESET_ALL}")
    
    X_profile_decoder_ls = tf.ragged.stack(X_profile_decoder_ls).to_tensor(default_value=MASK_VALUE)
    print(f"{Fore.GREEN}✓ Profile decoder converted{Style.RESET_ALL}")
    X_finish_decoder_ls = tf.ragged.stack(X_finish_decoder_ls).to_tensor(default_value=MASK_VALUE)
    print(f"{Fore.GREEN}✓ Finish decoder converted{Style.RESET_ALL}")
    
    X_profile_encoder_ls = tf.ragged.stack(X_profile_encoder_ls).to_tensor(default_value=MASK_VALUE)
    print(f"{Fore.GREEN}✓ Profile encoder converted{Style.RESET_ALL}")
    X_finish_encoder_ls = tf.ragged.stack(X_finish_encoder_ls).to_tensor(default_value=MASK_VALUE)
    print(f"{Fore.GREEN}✓ Finish encoder converted{Style.RESET_ALL}")
    
    #X_img_encoder_ls = tf.ragged.stack(X_img_encoder_ls).to_tensor()
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor(default_value=MASK_VALUE)
    
    if resnet:
        X_img_decoder_ls = resnet50.preprocess_input(X_img_decoder_ls)
        X_img_encoder_ls = resnet50.preprocess_input(X_img_encoder_ls)

    if y_encoder==True:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_no_y_ls.shape, y_encoder_num_ls.shape, X_profile_decoder_ls.shape, X_finish_decoder_ls.shape, X_profile_encoder_ls.shape, X_finish_encoder_ls.shape,y_img_encoder_ls.shape)
        return X_decoder_num_ls, y_decoder_ls, X_encoder_num_no_y_ls, y_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls, result_positions_ls
    else:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_ls.shape,X_profile_decoder_ls.shape, X_finish_decoder_ls.shape, X_profile_encoder_ls.shape, X_finish_encoder_ls.shape, y_img_encoder_ls.shape)
        return X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls, result_positions_ls
                                 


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
                print(f'WARNING: decoder num has {X_decoder_num.shape[1]} features (>5) for {rider, year, tour}')

            else:
                X_encoder_img, X_decoder_img, y_encoder_img, to_drop_ls = get_encoder_image(X_decoder_img_ls, X_encoder_img_ls)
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
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor(default_value=MASK_VALUE)
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor(default_value=MASK_VALUE)
    
    if y_encoder:
        #y_encoder_num_ls = tf.convert_to_tensor(y_encoder_num_ls)
        #X_encoder_num_no_y_ls = tf.convert_to_tensor(X_encoder_num_no_y_ls)
        y_encoder_num_ls =  tf.ragged.stack(y_encoder_num_ls).to_tensor(default_value=MASK_VALUE)
        X_encoder_num_no_y_ls =  tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor(default_value=MASK_VALUE)
        
    else:
        #X_encoder_num_ls = tf.convert_to_tensor(X_encoder_num_ls)
        X_encoder_num_ls =  tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=MASK_VALUE)
    
    X_img_decoder_ls = tf.ragged.stack(X_img_decoder_ls).to_tensor(default_value=MASK_VALUE)
    X_img_encoder_ls = tf.ragged.stack(X_img_encoder_ls).to_tensor(default_value=MASK_VALUE)
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor(default_value=MASK_VALUE)
    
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
        df = preprocess(get_data(local=False))
        
        y_encoder_get=True
        start = 2019
        end = 2025
        df_train, df_val, df_test = split(df, end = end, start = start)
        import random

        riders = df_test[['name', 'year', 'race_name']].sample(20)
        # riders['tour'] = 'classics'
        maxlen_num = random.choice([15, 20])
        maxlen_img = maxlen_num
        img = True
        binary = 'multi'
        y_encoder = False
        num_cap = 999
        img_cap = 999
        resnet = False
        
        X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls =\
            get_full_sequence(df, riders, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap,resnet=resnet)    
        
        #plot_random_images(X_profile_decoder_ls)
        
        #plot_random_images(X_finish_encoder_ls)
        
    except Exception as e:
            import traceback
            print(e)
            traceback.print_exc()
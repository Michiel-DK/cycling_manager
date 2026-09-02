import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import keras_ocr
import re
import json
import random
from tqdm import tqdm

from colorama import Fore, Style

import colored
from colored import stylize


from cycling_manager.utils import NumpyEncoder
from cycling_manager.preprocessing.preprocess import preprocess, get_data
from cycling_manager.preprocessing.preprocess import get_all_json
from cycling_manager.mongodb import insert_json, check_races_mongo_db

def match_df_distance(year_cutoff: int, path: str) -> pd.DataFrame:

    def get_imgs(year_cutoff:int, path:str) -> pd.DataFrame:
        
        '''
        Function to get images
        year_cutoff = year to filter races
        path = path to image directory
        
        Returns df with race_ref
        '''

        imgs = os.listdir(path)

        imgs_filtered = [img for img in imgs if int(img.split('_')[1]) == year_cutoff]
        
        imgs_df = pd.DataFrame(imgs_filtered, columns=['img_url'])
        
        imgs_filtered = check_races_mongo_db(imgs_df, 'img_url', 'untreated_good_json')

        shape_ls = []
        img_ls = []
        

        for img in imgs_filtered:
            try:
                shape_ls.append(str(cv2.imread(path+img).shape))
                img_ls.append(img)
            except:
                import ipdb;ipdb.set_trace()
                print(img)
        
        #set to df
        df = pd.DataFrame([shape_ls, img_ls]).T
        df.columns = ['shapes', 'race']
        
        #import ipdb;ipdb.set_trace()
        
        # only these shapes fit for algo
        good_shapes = ['(1410, 1570, 3)','(625, 1450, 3)', '(625, 1400, 3)', '(625, 1250, 3)',\
                       '(625, 1200, 3)', '(625, 1650, 3)', '(625, 1600, 3)', '(300, 600, 3)', '(227, 600, 3)', '(258, 600, 3)']
        
        #import ipdb;ipdb.set_trace()
        
        df = df[df['shapes'].isin(good_shapes)]
        df['race_ref'] = df['race'].apply(lambda x: 'race/'+'/'.join(x.replace('.jpg','').split('_')))
        
        return df


    def match_get_distance(df):
        
        '''
        Function to get race distance
        '''
        
        # num_df = preprocess(get_data(local=False), sequences=False)
        
        # #print(num_df[num_df['year']==2024].race_name.value_counts())
        
        # import ipdb;ipdb.set_trace()
        
        # num_df = num_df.groupby('race_ref')[['distance']].mean().reset_index()
        
        # num_df['distance'] = num_df['distance'].astype(int)
        
        
        # merged_df = df.merge(num_df, how='left', on='race_ref')

            
        # return merged_df
    
        return df
    
    match_df = match_get_distance(get_imgs(year_cutoff, path))
    
    import ipdb;ipdb.set_trace()    
    
    return match_df


def boxes_treat_img(img:np.array) -> dict:
    
    """
    Takes in image, crops image and transforms to dictionary
    """
        
    def get_bounding_boxes(img_path:str) -> np.array:
        
        img = cv2.imread(img_path, cv2.COLOR_BGR2RGB)
        
        img = cv2.resize(img, (1600,625))
            
        #import ipdb;ipdb.set_trace()
        
        #crop image and get middle points
        if img.shape in [(625, 1650, 3), (625, 1250, 3) , (625, 1450, 3)]:
            cropped_image = img[100:560, int(img.shape[1]*0.03):int(img.shape[1]*0.97)]
            
    
        elif img.shape in [(625, 1600, 3), (625, 1200, 3), (625, 1400, 3)]:
            cropped_image = img[100:560, int(img.shape[1]*0.01):int(img.shape[1]*0.99)]
        
        
        hsv = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2HSV)

        ## mask of green (36,25,25) ~ (86, 255,255)
        mask_green = cv2.inRange(hsv, (36, 25, 25), (86, 255,255))

        mask =  mask_green


        ## slice the green
        imask = mask>0
        green = np.zeros_like(cropped_image, np.uint8)
        green[imask] = cropped_image[imask]

        # convert to RGB
        image = cv2.cvtColor(green, cv2.COLOR_BGR2RGB)
        
        #get outline
        green_only = image[:,:,1]
        green_only = image[:,:,1]
        green_only[np.logical_and(green_only <= 200, green_only>0)] = 255
        green_only[np.logical_and(green_only > 200, green_only != 255)] = 0
        
        #remove whitespaces ends
        check_masek = ~np.all(green_only[1:] == green_only[:-1], axis=0)
        
        #remove whitespaces
        green_crop_test = green_only[:,check_masek]
        
        #extra pixel off the end -> empirical
        green_crop_test = green_crop_test[:,:-1]
                
        return green_crop_test
    
    def to_np(img:np.array) -> dict:
        #import ipdb;ipdb.set_trace()
        y, x = np.where(img>0)
        
        max_y = max(y)
        max_x = max(x)
        #print(max(x), max(y))

        contour = {}
        for l in range(max(x)+1):
            contour[l] = max(y)

        for elx, ely in zip(x,y):
            
            contour[elx] = min(contour[elx], ely)
            
        contour_rescaled = {}
        interpolation_threshold = 5
        for x, y in contour.items():
            contour_rescaled[x] =  max_y - contour[x]
            if x > 0:
                diff = abs(contour_rescaled[x-1] - contour_rescaled[x])
                    #print(diff)
                if x == 1 and  diff >= interpolation_threshold:
                    contour_rescaled[x-1] = contour_rescaled[x]
                elif x > 1 and  diff >= interpolation_threshold:
                    contour_rescaled[x] = contour_rescaled[x-1]

        return contour_rescaled
    
    cropped_img = get_bounding_boxes(img)
    
    np_img = to_np(cropped_img)
        
    return np_img



def treat_imgs(match_df: pd.DataFrame, path: str, year: int, local=False, save=True) -> None:
    
    """
    Full function to treat images and save on mongo_db
    """
    
    race_list = match_df['race'].values

    good_dictionary = {}
        
    js_list = [i['img_url'] for i in get_all_json(local=False)]
        
    race_list = list(set(race_list)-set(js_list))
        
        #import ipdb;ipdb.set_trace()
                
    for race in tqdm(sorted(race_list)):
                
            treated_img = boxes_treat_img(path + race)
                
            good_dictionary.update({race: treated_img})

    if local == True:
            good_path = f'raw_data/json_resized/giro_{year}_good_profiles_latest.json'
            with open(good_path, 'w') as f:
                good_dumped = json.dumps(good_dictionary, cls=NumpyEncoder)
                json.dump(good_dumped, f)
        
    else:
        if save == True:
            insert_json(good_dictionary, to_check=False, table_name_good='untreated_good_json', table_name_check='untreated_to_check_json', treated=False)
            print(Fore.GREEN + f"\n Added {len(good_dictionary)} good profiles" + Style.RESET_ALL)
        
        else:
            return good_dictionary

if __name__ == '__main__':
    
    try:
    
        path = 'raw_data/img/profiles/'
        
        for year in [2024]:
                                
            match_df = match_df_distance(year, path)
            
            treat_imgs(match_df, path, year, local=False, save=True)
                
    except Exception as e:
        import ipdb, traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()
        ipdb.post_mortem(tb)
    
    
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
from cycling_manager.params import MONGO_PROFILES_PRODUCTION


WORKING_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                    
IMG_DIR = os.path.join(WORKING_DIR, 'raw_data/img')

CHECK_DIR = os.path.join(WORKING_DIR, 'raw_data/')

def match_df_distance(year_cutoff, path):

    def get_imgs(year_cutoff:int, path:str):
        
        '''
        Function to get images
        year_cutoff = year to filter races
        path = path to image directory
        '''

        imgs = os.listdir(path)

        #get imgs after cutoff year + check if in mongo_db
        imgs_filtered = [img for img in imgs if int(img.split('_')[1]) == year_cutoff]
        
        #imgs_filtered = [k for k in imgs_filtered if 'vuelta-a-espana' in k]
        
        imgs_df = pd.DataFrame(imgs_filtered, columns=['img_url'])
        
        imgs_filtered = check_races_mongo_db(imgs_df, 'img_url', MONGO_PROFILES_PRODUCTION)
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
        
        import ipdb;ipdb.set_trace()
        
        df = df[df['shapes'].isin(good_shapes)]
        df['race_ref'] = df['race'].apply(lambda x: 'race/'+'/'.join(x.replace('.jpg','').split('_')))
                
        return df


    def match_get_distance(df):
        
        '''
        Function to get race distance
        '''
        
        num_df = preprocess(get_data(local=False), sequences=False)
        
        import ipdb;ipdb.set_trace()
        
        print(num_df[num_df['year']==2024].race_name.value_counts())
        
        num_df = num_df.groupby('race_ref')[['distance']].mean().reset_index()
        
        num_df['distance'] = num_df['distance'].astype(int)
        
        #num_df.rename(columns={'Distance:': 'distance'}, inplace=True)
        
        merged_df = df.merge(num_df, how='left', on='race_ref')
                
        #merged_df.dropna(inplace=True)
        
        #import ipdb;ipdb.set_trace()
            
        return merged_df
    
    match_df = match_get_distance(get_imgs(year_cutoff, path))
    
    return match_df


def boxes_treat_img(img, pipeline):
    
    def midpoint(x1, y1, x2, y2):
        #gets midpoint of bounding box
        x_mid = int((x1 + x2)/2)
        y_mid = int((y1 + y2)/2)
        return (x_mid, y_mid)
    
    def cut_array(arr, value):
        # Iterate over the rows of the array and checks where all elements == 255 -> to cut off pixels below to cut-out wrongly read 
        for i, row in enumerate(arr):
            if np.all(row == value):
                return arr[:i+2]
        return arr
        
    def get_bounding_boxes(img_path, pipeline):
        
        img = cv2.imread(img_path, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (1600,625))
    
        new_dict = {}

        #get start finish on original image
        prediction_groups = pipeline.recognize([img])
        
        ls = [prediction_groups[0][0][0], prediction_groups[0][1][0], prediction_groups[0][2][0], prediction_groups[0][3][0]]
        
        digit_ls = [elem for elem in ls if any(char.isdigit() for char in str(elem))]
        
        if len(digit_ls) == 2:
            height_start = digit_ls[0]
            height_finish = digit_ls[-1]
        
        else:
            height_start = prediction_groups[0][0][0].replace('m', '')  
            
            if prediction_groups[0][1][0] == 'm':
                height_finish = prediction_groups[0][2][0].replace('m', '')
            else:
                height_finish = prediction_groups[0][1][0].replace('m', '')
        
        if height_start == '':
            height_start = '0'
        else:
            height_start = height_start.replace('o', '0').replace('a', '4').replace('z', '2').replace('s', '5').replace('m', '')\
                .replace('g', '9').replace('l', '1').replace('d', '0').replace('e', '9')
        try:
            height_start = int(height_start)
        except:
            #import ipdb; ipdb.set_trace()
            print(f"{img_path} issue height start")
            
        if height_finish == '':
            height_finish = '0'
        else:
            height_finish = height_finish.replace('o', '0').replace('a', '4').replace('z', '2').replace('s', '5').replace('m', '')\
                .replace('g', '9').replace('l', '1').replace('d', '0').replace('e', '9')
        try:
            height_finish = int(height_finish)
        except:
            #import ipdb; ipdb.set_trace()
            print(f"{img_path} issue height finish")
        
        #crop image and get middle points
        if img.shape in [(625, 1650, 3), (625, 1250, 3) , (625, 1450, 3)]:
            cropped_image = img[100:560, int(img.shape[1]*0.03):int(img.shape[1]*0.97)]
            
    
        elif img.shape in [(625, 1600, 3), (625, 1200, 3), (625, 1400, 3)]:
            cropped_image = img[100:560, int(img.shape[1]*0.01):int(img.shape[1]*0.99)]
        
        #r
        prediction_groups = pipeline.recognize([cropped_image])[0]
        
        #get all heights middle points
        prediction_groups_middle = [g for g in prediction_groups if re.search(r"\d+m", g[0])]
        
        #add middle heights to dict
        for box in prediction_groups_middle:
                
                x0, y0 = box[1][0]
                x1, y1 = box[1][1] 
                x2, y2 = box[1][2]
                x3, y3 = box[1][3] 
                
                x_mid0, y_mid0 = midpoint(x1, y1, x2, y2)
                x_mid1, y_mi1 = midpoint(x0, y0, x3, y3)
                
                x = int(np.mean([x_mid0, x_mid1]))            
                h = box[0].replace('m', '')
                
                try:
                    h = int(h)
                    new_dict[x] = h
                except:
                    #print(h)
                    try:
                        new_dict[x] = int(h.replace('a','4').replace('s', '5'))
                    except:
                        print(f'{img_path} no end or start value')
        
        ## convert original hsv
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
                
        #updates dictionary with start & finish values        
        try:
            new_dict.update({
                0:height_start,
                int(green_crop_test.shape[-1])-1:height_finish
            })
            #import ipdb;ipdb.set_trace()
        # except ValueError as v:
        #     try:
        #      new_dict.update({
        #             0:int(prediction_groups_start_fin[0][0].replace('m','').replace('o','0')),
        #             int(green_crop_test.shape[-1])-1:int(prediction_groups_start_fin[-1][0].replace('m', '').replace('z', '7').replace('o','0'))
        #         })
        #     except:
        #         pass
        # except TypeError as t:
        #     try:
        #         new_dict.update({
        #             0:int(prediction_groups_start_fin[0][0]),
        #             int(green_crop_test.shape[-1])-1:int(prediction_groups_start_fin[-1][0])
        #         })
        #     except Exception as e:
        #         print(f'{img_path} no end or start value')
        #         pass
        except Exception as e:
            print(f'{img_path} no end or start value')
            pass
        
        return new_dict, green_crop_test
    
    #import ipdb;ipdb.set_trace()
    
    height_dict, treated_img = get_bounding_boxes(img, pipeline)
        
    return height_dict, treated_img

def img_to_np(img, height_dict, length, race):
    
    def to_np(img):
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
        interpolation_threshold = 10
        for x, y in contour.items():
            contour_rescaled[x] =  max_y - contour[x]
            if x > 0:
                diff = abs(contour_rescaled[x-1] - contour_rescaled[x])
                    #print(diff)
                if x == 1 and  diff >= interpolation_threshold:
                    contour_rescaled[x-1] = contour_rescaled[x]
                elif x > 1 and  diff >= interpolation_threshold:
                    contour_rescaled[x] = contour_rescaled[x-1]
                    
        #contour_rescaled = list(contour_rescaled.values())
        
        #import ipdb;ipdb.set_trace()
        
        return contour_rescaled
    
    def add_heights(contour_rescaled, height_dict, lenght, race):
                
        to_check = False
        dict_pix = {}
        wrong_dict = {}
        
        ##### MANUAL CHECK HEIGHT DICTIONARY 

        height_dict =  dict(sorted(height_dict.items()))
        
        print(race)
        print(height_dict)
        
        import ipdb;ipdb.set_trace()
        ## ADD ZERO!

        for k, v in height_dict.items():            
            
            if type(v) == str:
                import ipdb; ipdb.set_trace()
                continue
            elif v > 2500:
                print(f"problem with {k, v} for {race}")
                print(sorted(height_dict.items()))
                import ipdb; ipdb.set_trace()
                continue
            else:
                try:
                    #if big difference height & pixel value
                    if v / contour_rescaled[k] > 4:
                        #print(f"changed for {race}: {k}={v / contour_rescaled[k]}")
                        #split digits into string and replace 8 -> 3 (empirical) but log into dictionary to check after
                        # list_of_digits = [int(x) for x in str(v)]
                        # if list_of_digits[0]==8:
                        #     list_of_digits[0] = 3
                        # v_corr = int(''.join(map(str,list_of_digits)))
                        dict_pix[k] = (v / contour_rescaled[k])
                        wrong_dict[k] = (v / contour_rescaled[k])
                    elif v / contour_rescaled[k] < 1:
                        #import ipdb;ipdb.set_trace()
                        dict_pix[k] = (v / contour_rescaled[k])
                    else:
                        dict_pix[k] = (v / contour_rescaled[k])
                except KeyError:
                    dict_pix.update({k:v / len(contour_rescaled)-1})
        

        if wrong_dict:
            if len(wrong_dict.keys()) <= 2:
                to_check = True                

        dict_pix = dict(sorted(dict_pix.items()))

        lenght_img = len(contour_rescaled)

        distance = np.linspace(0,lenght, lenght_img)

        pix_df = pd.DataFrame.from_dict([contour_rescaled]).T
        diff_df = pd.DataFrame.from_dict([dict_pix]).T

        merged = pix_df.merge(diff_df, left_index=True, right_index=True, how='left')

        merged['0_y'] = merged['0_y'].interpolate(method='linear')
        
        heights = list(merged['0_y'])
        
       # import ipdb;ipdb.set_trace()
            
        combo_ls = []
        #distance_ls = []

        for d, h, c in zip(distance, contour_rescaled.values(), heights):
            #new_dict[k] = v * height
            combo_ls.append([d, h*c])
            
        combo_ls = np.array(combo_ls) 
        
        return combo_ls, to_check
    
    #import ipdb;ipdb.set_trace()
    
    contour_rescaled = to_np(img)
    
    #import ipdb;ipdb.set_trace()
    
    processed_img, to_check = add_heights(contour_rescaled, height_dict, length, race)
    
    #import ipdb;ipdb.set_trace()
    
    return processed_img, to_check

def reset(percent=10):
    return random.randrange(100) < percent

def plot(path, race, midway_img, processed_img, to_check):
    
    original_img_path = path+race
    
    original_img = cv2.imread(original_img_path)
    
    original_img = cv2.resize(original_img, (1600,625))
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(20,20))
    fig.suptitle(f"{original_img_path}", fontsize=16)
    ax1.imshow(original_img)
    ax2.imshow(midway_img)
    ax3.plot(processed_img[:,0], processed_img[:,1])
    
    path = f'{CHECK_DIR}/img_check_resized/'
    if to_check:
        check_path = 'gc_' + race
        #print(f'to check {check_path}')
        fig.savefig(path + check_path, bbox_inches="tight")
        plt.close(fig)
        
    else:
        check_path = 'go_' + race
        #save x percent of all good images to spot check
        if reset(percent=100):
            fig.savefig(path + check_path, bbox_inches="tight")
            plt.close(fig)


def treat_imgs(match_df, path, year, pipeline, local=False, umbrella=True):
    
        race_list = match_df['race'].values

        good_dictionary = {}
        to_check_dictionary = {}
        
        js_list = [i['img_url'] for i in get_all_json(local=False, scraping=True)]
        
        import ipdb;ipdb.set_trace()
        
        race_list = list(set(race_list)-set(js_list))
        
        print(Fore.YELLOW + f"\n To add new races {len(race_list)}" + Style.RESET_ALL)
        if umbrella == True:
            for race in tqdm(sorted(race_list)):
                print(race)
                
                height_dict, treated_img = boxes_treat_img(path + race, pipeline)
                
               # import ipdb;ipdb.set_trace()
                
                try:
                    distance = int(match_df[match_df['race']==race].distance)
                except:
                    import ipdb;ipdb.set_trace()
                    continue
                
                processed_img, to_check = img_to_np(treated_img, height_dict, distance, race)
                
                if np.isnan(np.min(processed_img)):
                    to_check=True
                    print(Fore.RED + f"\n Found Nan -> set to_check to {to_check}" + Style.RESET_ALL)
                
                #import ipdb;ipdb.set_trace()
                
                plot(path, race, treated_img, processed_img, to_check)
                
                if to_check:
                    #to_check_dictionary.update({race: processed_img})
                    insert_json({race: processed_img}, to_check=True, table_name_good='treated_good_json', table_name_check='treated_to_check_json')
                    print(Fore.RED + f"\n Added {len(to_check_dictionary)} bad profiles" + Style.RESET_ALL)
                
                else:
                #good_dictionary.update({race: processed_img})
                    insert_json({race: processed_img}, to_check=False, table_name_good='treated_good_json', table_name_check='treated_to_check_json')
                    print(Fore.GREEN + f"\n Added {len(good_dictionary)} good profiles" + Style.RESET_ALL)
                
        else:
            for race in tqdm(sorted(race_list)):
                print(race)
                
                height_dict, treated_img = boxes_treat_img(path + race, pipeline)
                
                good_dictionary.update({race: treated_img})

        if local == True:
            good_path = f'{IMG_DIR}/json_resized/giro_{year}_good_profiles_latest.json'
            with open(good_path, 'w') as f:
                good_dumped = json.dumps(good_dictionary, cls=NumpyEncoder)
                json.dump(good_dumped, f)

            if to_check_dictionary:
                bad_path = f'{IMG_DIR}/json_resized/giro_{year}_bad_profiles_latest.json'
                with open(bad_path, 'w') as f:
                    bad_dumped = json.dumps(to_check_dictionary, cls=NumpyEncoder)
                    json.dump(bad_dumped, f)
        
        else:
            if umbrella == True:
                pass
            else:
                insert_json(good_dictionary, to_check=False, table_name_good='untreated_good_json', table_name_check='untreated_to_check_json')
                print(Fore.GREEN + f"\n Added {len(good_dictionary)} good profiles" + Style.RESET_ALL)
                
                insert_json(to_check_dictionary, to_check=True, table_name_good='untreated_good_json', table_name_check='untreated_to_check_json')
                print(Fore.RED + f"\n Added {len(to_check_dictionary)} bad profiles" + Style.RESET_ALL)

if __name__ == '__main__':
    
    try:
    
        path = f'{IMG_DIR}/profiles/'
        
        #for year in [2018, 2019, 2020, 2021, 2022]:
        for year in [2024]:
                                
            match_df = match_df_distance(year, path)
            
            import ipdb; ipdb.set_trace()
            
            #match_df = match_df[match_df['race'].isin(check_ls)]
                        
            pipeline = keras_ocr.pipeline.Pipeline()
            
            treat_imgs(match_df, path, year, pipeline, local=False, umbrella=True)
                
    except Exception as e:
        import ipdb, traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()
        ipdb.post_mortem(tb)
    
    
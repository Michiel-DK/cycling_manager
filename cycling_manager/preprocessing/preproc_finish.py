import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pymongo
from tqdm import tqdm

from colorama import Fore, Style

from colored import stylize


from cycling_manager.utils import NumpyEncoder
from cycling_manager.preprocessing.preprocess import preprocess, get_data
from cycling_manager.preprocessing.preprocess import get_all_json
from cycling_manager.mongodb import insert_json, check_races_mongo_db

BASE_PATH = 'raw_data/img/finish/'

def get_finish(year:int):

    imgs = os.listdir(BASE_PATH)

    imgs_filtered = [img for img in imgs if int(img.split('_')[1]) >= year]

    shape_ls = []
    img_ls = []

    for img in imgs_filtered:
        try:
            shape_ls.append(str(cv2.imread(BASE_PATH+img).shape))
            img_ls.append(img)
        except:
            print(Fore.RED + f"\n Finish failed for {img}" + Style.RESET_ALL)
            
    df_shapes = pd.DataFrame([img_ls, shape_ls]).T.rename(columns={0:'img_url', 1:'shape'})
    df_shapes_small = df_shapes[df_shapes['shape']== '(600, 500, 3)']
    
    import ipdb;ipdb.set_trace()
            
    missing = check_races_mongo_db(df_shapes_small, 'img_url', 'finish')
    
    print(Fore.YELLOW + f"\n Initial races {len(df_shapes_small)} - to update {len(missing)}" + Style.RESET_ALL)
    
    return missing


def finish_to_np(img_path, scale):
    
    
    def cv_preprocessing(img_path:str):
    
        img = cv2.imread(BASE_PATH + img_path)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        mask_green = cv2.inRange(hsv, (36, 25, 25), (86, 255,255))


        mask = mask_green #+ mask_red + mask_blue

        ## slice the green
        imask = mask>0
        green = np.zeros_like(img, np.uint8)
        green[imask] = img[imask]

        # convert to RGB
        image = cv2.cvtColor(green, cv2.COLOR_BGR2RGB)
        # convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


        green_only = image[:,:,1]
        green_only[green_only ==255] = 0
        green_only[np.logical_and(green_only <= 200, green_only>0)] = 255
        green_only[np.logical_and(green_only > 200, green_only != 255)] = 0

        green_crop = green_only[:, ~np.all(green_only[1:] == green_only[:-1], axis=0)][...,:-1]
        
        return green_crop
    

    def crop_img(img:np.array, scale:float):
        center_x, center_y = img.shape[1] / 2, img.shape[0] / 2
        width_scaled, height_scaled = img.shape[1] * scale, img.shape[0] * scale
        left_x, right_x = center_x - width_scaled / 2, center_x + width_scaled / 2
        top_y, bottom_y = center_y - height_scaled / 2, center_y + height_scaled / 2
        img_cropped = img[int(top_y):int(bottom_y), int(left_x):int(right_x)]
        return img_cropped   
    
    
    def cv2_to_np(img:np.array):
        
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
                    
        return list(contour_rescaled.items())
    
    green_img = cv_preprocessing(img_path)
    cropped_img = np.array(crop_img(green_img, scale=scale))
    finish_list = cv2_to_np(cropped_img)
    
    # x, y = zip(*finish_list) # unpack a list of pairs into two tuples

    # plt.plot(x, y)
    # plt.axis([0, 400, 0, 400])
    # plt.show()
    
    return finish_list

if __name__=='__main__':
    
    missing = tqdm(get_finish(2024))
    
    
    for race in missing:
        
        scale = 0.85
        
        try:
            finish_list = np.array(finish_to_np(race, scale), dtype='int16').tolist()
    
                    
            insert_dict = {
                'img_url':race,
                'finish':finish_list
            }
        
            client = pymongo.MongoClient(os.getenv('MONGO_CONNECTION_STRING'))
            
            collection = client.cycling_db['finish']
            
            collection.insert_one(insert_dict)
            
        except:
            import ipdb;ipdb.set_trace()
            pass
        
        
        missing.set_description(f'Inserted {race}')
        
        

        
        
    
    
    
        
        
        
        
        
        
        

    
    
        
        
        
        
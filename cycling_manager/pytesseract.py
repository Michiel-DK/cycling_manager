from PIL import Image

import pandas as pd

import pytesseract
import re

import os
import random

import matplotlib.pyplot as plt

def return_meters(df:pd.DataFrame) -> dict:
    
    """return dictionary including 'm' in pytesseract data"""
    
    pattern = r"^\d{0,4}m$"
    
    ls = df[df.text.str.contains(pattern, regex=True)]#.to_list()
    
    meters_df = ls.sort_values(by='left')
    meters_df['clean_text'] = meters_df.text.apply(lambda x: int(x.replace('m', '')))
    meters_df = meters_df.set_index('left').to_dict()['clean_text']
    
    return meters_df 

        
def return_incline(df:pd.DataFrame) -> dict:
    
    """return dictionary including '%' in pytesseract data"""

        
    pattern = r"%"
        
    ls = df[df.text.str.contains(pattern, regex=True)]
    
    meters_df = ls.sort_values(by='left')
    
    meters_df['clean_text'] = meters_df.text.apply(lambda x: ''.join(x.split('-')[-1]) if len(x)>5 else x)
        
    #remove all non essential characters
    
    pattern = r'(?<=[%0-9.])[^%0-9.]+'
    
    meters_df['clean_text'] = meters_df.clean_text.str.replace(pattern, '', regex=True)
    
    #remove remaining . at the end
    
    pattern = r'[^0-9.%]+'

    meters_df.clean_text = meters_df.clean_text.str.replace(pattern, '', regex=True)
    
    meters_df.clean_text = meters_df.clean_text.apply(lambda x: x.replace('-',''))
    
    meters_df.clean_text = meters_df.clean_text.apply(lambda x: x.replace('%', '').lstrip('. '))
    
    pattern = r'[.\s]+$'
    
    meters_df.clean_text = meters_df.clean_text.str.replace(pattern, '', regex=True)
    
    meters_df = meters_df[meters_df.clean_text != '']
    
    meters_df.clean_text = meters_df.clean_text.astype(float)
    
    meters_df.clean_text = meters_df.clean_text.apply(lambda x: x/10. if x>15.0 else x)
    
    meters_df = meters_df.set_index('left').to_dict()['clean_text']
                        
    return meters_df


def get_pytesseract(race_name:str) -> tuple:
    
    """returns tuple of two dictionaries containing pytesseract data"""
    
        #open image
    im = Image.open(f'raw_data/img/profiles/{race_name}')
    
    #output all pytesseract data
    data = pd.DataFrame(pytesseract.image_to_data(im, output_type=pytesseract.Output.DICT))
    
    filtered_data = data[(data['conf']>10) & (data['text'].apply(lambda x: x.lstrip())!='')\
    & (data['text'].apply(lambda x: x.lstrip())!='m')\
        & (data['text'].apply(lambda x: x.lstrip())!='km')\
        & (data['text'].apply(lambda x: x.lstrip())!='%')]
    
    pd.options.mode.chained_assignment = None

    filtered_data.text=filtered_data.text.apply(lambda x: x.replace('im', '1m'))
    
    pd.options.mode.chained_assignment = 'warn'
    
    meters_dict = return_meters(filtered_data)
    
    incline_dict = return_incline(filtered_data)
    
   # print(len(meters_dict), len(incline_dict))
    
    return (meters_dict, incline_dict)


if __name__ == '__main__':
    
    imgs = os.listdir('raw_data/img/profiles')
    
    imgs = [x for x in imgs if "2023" in x]
    
    meters = []
    incline = []
    
    for i in random.sample(imgs, 200):
        print(i)
        meters_dict, incline_dict = get_pytesseract(i)
        
        meters.append(len(meters_dict))
        incline.append(len(incline_dict))
        
        
    fig, (ax1, ax2) = plt.subplots(1,2)
    
    ax1.hist(meters)
    ax2.hist(incline)
    
    plt.show()
    
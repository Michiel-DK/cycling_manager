from bs4 import BeautifulSoup
import pandas as pd
from cycling_manager.preprocessing.preprocess import get_data
from cycling_manager.scraper.utils import make_request, SESSION

import colored
from colored import stylize

import os
import itertools

from tqdm import tqdm

                    
WORKING_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                    
IMG_DIR = os.path.join(WORKING_DIR, 'raw_data/img')

def get_imgs_to_scrape(year, scrape_finish=False, manual_df=None):
    
    if manual_df is not None:
        df = manual_df
        
    else:
        df = get_data(local=False)
            
    df_small = df[df['year']>=year].sort_values('date', ascending=False)
    
    all_races = list(df_small.img_url.unique())
    
    
    if scrape_finish:
        finish = 'finish'
        current_imgs = os.listdir(f'{IMG_DIR}/{finish}')
        print(stylize(f" scraping raw_data/img/{finish}", colored.fg("red")))

    
    else:
        finish = 'profiles'
        current_imgs = os.listdir(f'{IMG_DIR}/{finish}')
        print(stylize(f" scraping raw_data/img/{finish}", colored.fg("red")))

    missing = [i for i in set(all_races) - set(current_imgs)]
    
    missing = ["race/"+"/".join(x.replace('.jpg','').split('_')) for x in missing] 

    missing = [el for el in missing if 'nc-' not in el]

    return missing
    
    
def scrape_imgs(missing, type_check="finish"):
    
    base_url = 'https://www.procyclingstats.com/'
    missing = [el for el in missing if '/nc-' not in el]
    
    print(stylize(f"missing amount of races {len(missing)}", colored.fg("yellow")))

    for race in tqdm(missing):
        
        url = base_url + race + '/info/profiles'
        
                
        response = make_request(url)
        
        soup = BeautifulSoup(response, 'html.parser')
        
        try: 
            
            img_urls = soup.find_all('img')
            
            try:
                    img_url = [element for element in img_urls if type_check in element['src']][0]['src']       
                    full_url = base_url + img_url
                    
                    #print(full_url)
                                                
                    response = make_request(full_url)
                    
                    image_name = "_".join(race.split('/')[1:])
                                                            
                    with open(f'{IMG_DIR}/{type_check}/{image_name}.jpg', 'wb') as handler:
                            handler.write(response)
                    print(stylize(f"saved {race}", colored.fg("green")))
                            
            except IndexError as i:
                
                    #print(f"Indexerror {i}")
                    bold = soup.find_all('div', class_='fs14 bold')
                    
                    if len(bold)==0:
                        bold = soup.find_all('div', class_=' fs14 bold')
                    
                    finish_el = [el for el in bold if type_check in el.text.lower()]
                    
                    [el.text for el in bold]
                    
                    parent_el = finish_el[0].parent
                        
                    img_url = parent_el.find('img')['src']
                        
                    full_url = base_url + img_url
                                                                        
                    response = make_request(full_url)
                        
                    image_name = "_".join(race.split('/')[1:])
                            
                    with open(f'{IMG_DIR}/{type_check}/{image_name}.jpg', 'wb') as handler:
                            handler.write(response)
                                
                    print(stylize(f"{i} for {race}", colored.fg("yellow")))

        except Exception as e:
            print(stylize(f"{e} for {url}", colored.fg("red")))
            
            
if __name__ == '__main__':
    year = [2025]
    types = ['profiles', 'finish']
    
    for y, t in list(itertools.product(year, types)):
        
        print(f"Scraping images for {y,t}")
        
        if t == 'finish':
            scrape_finish = True
        else:
            scrape_finish = False
    
        try:
            imgs = get_imgs_to_scrape(y, scrape_finish=scrape_finish, manual_df=None)

            scrape_imgs(imgs, type_check=t)
                
        except Exception as e:
            import traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()

    
    
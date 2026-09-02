import os

from tensorflow.keras.models import load_model
from cycling_manager.mongodb import insert_encoded_images, check_races_mongo_db, insert_raw_images

import cv2
import numpy as np
import pandas as pd

from tqdm import tqdm
import pymongo

from bson.binary import Binary  

def preprocess_imgs(image_type:str = 'profiles', input_shape=(128, 128, 1)):
    
    table_name = f'encoded_{image_type}_100'
    
    base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    original_img_path = os.path.join(base_path, 'raw_data', 'img', image_type)
    #encoded_img_path = os.path.join(base_path, 'raw_data', 'img_encoded', image_type)
    
    original_imgs = os.listdir(original_img_path)
    #encoded_imgs = os.listdir(encoded_img_path)
    
    #missing = list(set(original_imgs) - set(encoded_imgs))
    original_imgs_df = pd.DataFrame({'img_url':original_imgs})
    
    missing = check_races_mongo_db(original_imgs_df, 'img_url', table_name)
        
    encoder_path = os.path.join(base_path, 'results_autoencoder', image_type, 'encoder_model.h5' )
        
    # Load the trained encoder
    encoder = load_model(encoder_path)
    print(f"Loaded encoder model from {encoder_path}")
    
    # Process images
    processed_images = []
        
    for path in tqdm(missing):
        try:
            img = cv2.imread(os.path.join(original_img_path, path), cv2.IMREAD_GRAYSCALE)
            
            img = cv2.resize(img, (input_shape[0], input_shape[1]))

            img = img.astype('float32') / 255.0
            
            img = np.expand_dims(img, axis=[0, -1])
            
            encoded_img = encoder.predict(img)
            
            encoded_img = encoded_img.squeeze()
            encoded_img = encoded_img.tolist()
            
            processed_img = {'img_url':path, 'array' :encoded_img}
            
            processed_images.append(processed_img)
        
        except Exception as e:
            print(e)
            
    insert_encoded_images(table_name, processed_images)
    
def preprocess_raw_imgs(image_type:str = 'profiles', input_shape=None):
    """
    Processes raw images and saves them directly to MongoDB without using an autoencoder.
    
    Args:
        image_type (str): Type of images to process ('profiles', etc.)
        input_shape: Not used in this version as we're storing raw images
    """
    table_name = f'raw_{image_type}_images'
    
    base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    original_img_path = os.path.join(base_path, 'raw_data', 'img', image_type)
    
    original_imgs = os.listdir(original_img_path)
    original_imgs_df = pd.DataFrame({'img_url': original_imgs})
    
    # Check which images are not yet in MongoDB
    missing = check_races_mongo_db(original_imgs_df, 'img_url', table_name)
        
    # Process images
    processed_images = []
        
    for path in tqdm(missing):
        try:
            # Full path to the image
            full_path = os.path.join(original_img_path, path)
            
            # Read the image file in binary mode
            with open(full_path, 'rb') as img_file:
                img_binary = img_file.read()
            
            # Check file size (in MB)
            file_size_mb = len(img_binary) / (1024 * 1024)
            
            # Get image dimensions for reference
            img = cv2.imread(full_path)
            height, width = img.shape[:2] if img is not None else (None, None)
            
            # Create document to insert
            processed_img = {
                'img_url': path,
                'image_binary': Binary(img_binary),  # MongoDB Binary type
            }
            
            processed_images.append(processed_img)
            
            print(f"Processed {path} - Size: {file_size_mb:.2f} MB")
        
        except Exception as e:
            print(f"Error processing {path}: {e}")
            
    # Insert images into MongoDB
    insert_raw_images(table_name, processed_images)
            
                
if __name__ == '__main__':
    
    import sys
    
    # Check command line argument
    mode = sys.argv[1] if len(sys.argv) > 1 else 'encoded'
    
    for image_type in ['finish', 'profiles']:
        
        if mode == 'raw':
            print(f"\n{'='*60}\nProcessing RAW images for {image_type}\n{'='*60}")
            preprocess_raw_imgs(image_type=image_type)
        else:
            print(f"\n{'='*60}\nEncoding images for {image_type}\n{'='*60}")
            preprocess_imgs(image_type=image_type)
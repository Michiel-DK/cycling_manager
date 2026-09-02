#!/usr/bin/env python3
"""
Encode raw images using pretrained autoencoders and store in MongoDB
This will speed up training by 5-10x
"""

import os
import sys
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from colorama import Fore, Style

# Disable MPS before TensorFlow loads
os.environ['TF_DISABLE_MPS'] = '1'

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cycling_manager.mongodb import get_mongo_client, get_processed_array_mongo_db

def load_encoders():
    """Load pretrained autoencoder models"""
    
    encoder_finish_path = os.getenv('ENCODER_FINISH', 'finish/encoder_model_cpu.h5')
    encoder_profile_path = os.getenv('ENCODER_PROFILE', 'profiles/encoder_model_cpu.h5')
    
    print(f"\n{Fore.CYAN}Loading pretrained encoders...{Style.RESET_ALL}")
    print(f"Finish encoder: {encoder_finish_path}")
    print(f"Profile encoder: {encoder_profile_path}")
    
    try:
        encoder_finish = tf.keras.models.load_model(encoder_finish_path)
        encoder_profile = tf.keras.models.load_model(encoder_profile_path)
        print(f"{Fore.GREEN}✓ Encoders loaded successfully{Style.RESET_ALL}\n")
        return encoder_finish, encoder_profile
    except Exception as e:
        print(f"{Fore.RED}✗ Error loading encoders: {e}{Style.RESET_ALL}")
        return None, None


def encode_collection(collection_name, encoder, batch_size=100):
    """
    Fetch raw images from MongoDB, encode them, and store encoded versions
    
    Args:
        collection_name: 'raw_profiles_images' or 'raw_finish_images'
        encoder: Pretrained encoder model
        batch_size: Number of images to process at once
    """
    
    client = get_mongo_client()
    db = client.cycling_db
    
    source_collection = db[collection_name]
    
    # Determine target collection name
    if 'profile' in collection_name:
        target_name = 'encoded_profiles_100'
        encoding_dim = 100  # Adjust based on your encoder output
    else:
        target_name = 'encoded_finish_100'
        encoding_dim = 100
    
    target_collection = db[target_name]
    
    # Get all image URLs from source
    print(f"\n{Fore.CYAN}Processing {collection_name}...{Style.RESET_ALL}")
    all_docs = list(source_collection.find({}, {'img_url': 1, '_id': 0}))
    img_urls = [doc['img_url'] for doc in all_docs]
    
    print(f"Found {len(img_urls)} images")
    
    # Check which ones are already encoded
    encoded_urls = set(target_collection.distinct('img_url'))
    urls_to_encode = [url for url in img_urls if url not in encoded_urls]
    
    print(f"Already encoded: {len(encoded_urls)}")
    print(f"Need to encode: {len(urls_to_encode)}")
    
    if not urls_to_encode:
        print(f"{Fore.GREEN}✓ All images already encoded!{Style.RESET_ALL}")
        return
    
    # Process in batches
    total_encoded = 0
    
    for i in tqdm(range(0, len(urls_to_encode), batch_size), desc=f"Encoding {collection_name}"):
        batch_urls = urls_to_encode[i:i+batch_size]
        
        try:
            # Fetch and process raw images
            raw_images = get_processed_array_mongo_db(batch_urls, collection_name)
            
            if not raw_images:
                continue
            
            # Stack into array and add channel dimension if needed
            images_array = np.array(raw_images)
            
            # Ensure correct shape for encoder (batch, height, width, channels)
            if len(images_array.shape) == 3:
                images_array = np.expand_dims(images_array, axis=-1)
            
            # Encode images
            encoded = encoder.predict(images_array, verbose=0)
            
            # Prepare documents for insertion
            documents = []
            for url, encoding in zip(batch_urls, encoded):
                documents.append({
                    'img_url': url,
                    'array': encoding.tolist()  # Convert numpy array to list
                })
            
            # Insert into target collection
            if documents:
                target_collection.insert_many(documents, ordered=False)
                total_encoded += len(documents)
            
        except Exception as e:
            print(f"\n{Fore.YELLOW}Warning: Error processing batch {i//batch_size}: {e}{Style.RESET_ALL}")
            continue
    
    print(f"{Fore.GREEN}✓ Encoded {total_encoded} new images for {collection_name}{Style.RESET_ALL}")


def create_indexes():
    """Create indexes on encoded collections"""
    
    client = get_mongo_client()
    db = client.cycling_db
    
    print(f"\n{Fore.CYAN}Creating indexes on encoded collections...{Style.RESET_ALL}")
    
    for collection_name in ['encoded_profiles_100', 'encoded_finish_100']:
        try:
            collection = db[collection_name]
            collection.create_index([('img_url', 1)], background=True, unique=False)
            count = collection.count_documents({})
            print(f"{Fore.GREEN}✓ Index created on {collection_name} ({count:,} documents){Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.YELLOW}Warning: {e}{Style.RESET_ALL}")


def main():
    """Main execution"""
    
    print(f"{Fore.CYAN}=" * 60)
    print("Image Encoding Pipeline")
    print("=" * 60 + Style.RESET_ALL)
    
    # Load encoders
    encoder_finish, encoder_profile = load_encoders()
    
    if encoder_finish is None or encoder_profile is None:
        print(f"{Fore.RED}Failed to load encoders. Exiting.{Style.RESET_ALL}")
        return
    
    # Encode profiles
    encode_collection('raw_profiles_images', encoder_profile, batch_size=50)
    
    # Encode finish images
    encode_collection('raw_finish_images', encoder_finish, batch_size=50)
    
    # Create indexes
    create_indexes()
    
    print(f"\n{Fore.GREEN}{'=' * 60}")
    print("✓ Encoding complete!")
    print("=" * 60 + Style.RESET_ALL)
    print(f"\n{Fore.CYAN}To use encoded images, update .env:{Style.RESET_ALL}")
    print(f'MONGO_PROFILES = "encoded_profiles_100"')
    print(f'MONGO_FINISH = "encoded_finish_100"\n')


if __name__ == '__main__':
    main()

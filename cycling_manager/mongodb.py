import os
import pymongo
import pandas as pd
import numpy as np
import json

import colored
from colored import stylize

from cycling_manager.utils import CustomEncoder

import cv2

# Create a global MongoDB client with connection pooling
_mongo_client = None

def get_mongo_client():
    """Get or create a MongoDB client with connection pooling"""
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = pymongo.MongoClient(
            os.getenv('MONGO_URI', 'mongodb://mongo_admin:mongo_admin@localhost:27017'),
            maxPoolSize=20,  # Reduced from 50
            minPoolSize=5,    # Reduced from 10
            maxIdleTimeMS=45000,
            serverSelectionTimeoutMS=10000,
            connectTimeoutMS=10000,
            socketTimeoutMS=30000
        )
    return _mongo_client

def get_processed_array_mongo_db(img_url_ls: list, table_name: str, 
                        target_size=(128, 128), 
                        green_hsv_range=((40, 20, 50), (90, 255, 255))) -> list:
    '''
    Retrieves raw images from MongoDB based on image URLs, converts them to numpy arrays,
    and applies the green profile preprocessing directly.
    
    Args:
        img_url_ls (list): List of image URLs to retrieve
        table_name (str): Name of the MongoDB collection
        target_size (tuple): Size to resize the image to (dynamic)
        green_hsv_range (tuple): HSV range for green color detection ((h_min, s_min, v_min), (h_max, s_max, v_max))
        
    Returns:
        list: List of preprocessed numpy arrays (float32) representing the processed images
    '''
    
    client = get_mongo_client()  # Use connection pool
    
    db = client.cycling_db
    
    collection = db[table_name]
    
    # Find all documents with matching img_url - use projection to limit data transfer
    profiles = list(collection.find(
        { 'img_url' : { '$in' : img_url_ls }},
        {'img_url': 1, 'image_binary': 1, '_id': 0}  # Only fetch needed fields
    ))

    profiles_df = pd.DataFrame(profiles)
    
    # Check for duplicates and keep only the first occurrence
    profiles_df = profiles_df.iloc[profiles_df['img_url'].drop_duplicates().index]

    # Sort the dataframe to match the original order of img_url_ls
    sorted_profiles_df = profiles_df[profiles_df['img_url'].isin(img_url_ls)].sort_values(
        by='img_url', 
        key=lambda x: x.map({v: i for i, v in enumerate(img_url_ls)})
    )
    
    
    
    # Convert binary image data to numpy arrays and process them
    processed_arrays = []
    
    for _, row in sorted_profiles_df.iterrows():
        try:
            # Get binary image data
            binary_data = row['image_binary']
            
            # Convert binary to numpy array
            if not isinstance(binary_data, bytes):
                binary_data = binary_data.encode('latin1')
                
            # Convert bytes to numpy array
            nparr = np.frombuffer(binary_data, np.uint8)
            
            # Decode the image
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise ValueError(f"Could not decode image data for {row['img_url']}")
            
            # Apply the processing steps directly - adapted from treat_images function
            img = cv2.resize(img, target_size)
            
            # Convert to HSV for better color segmentation
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            # Create mask for green parts of the elevation profile
            lower_green, upper_green = green_hsv_range
            mask_green = cv2.inRange(hsv, lower_green, upper_green)  # Green mask
            
            # Use only the green mask
            mask = mask_green
            
            # Apply mask to original image
            imask = mask > 0
            extracted = np.zeros_like(img, np.uint8)
            extracted[imask] = img[imask]
            
            # Convert to grayscale
            gray = cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
            
            # Apply thresholding to create binary image
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            
            # Convert to float32 for Metal compatibility
            processed_img = (binary / 255.0).astype(np.float32)
            
            # Append to list
            processed_arrays.append(processed_img)
            
        except Exception as e:
            print(f"Error processing image {row['img_url']}: {e}")
            # Append None or a placeholder in case of error
            # You might want to create a blank image of the correct size instead
            # blank_img = np.zeros(target_size, dtype=np.float32)
            # processed_arrays.append(blank_img)
            pass
    
    # Don't close the shared connection pool
    # client.close()
    
    return processed_arrays

def insert_raw_images(table_name, images):
    """
    Insert raw images into MongoDB.
    
    Args:
        table_name (str): Name of the MongoDB collection
        images (list): List of dictionaries containing image data
    """
    try:
        client = pymongo.MongoClient(os.getenv('MONGO_CONNECTION_STRING'))
        db = client['cycling_db']
        collection = db[table_name]
        
        if images:
            result = collection.insert_many(images)
            print(f"Inserted {len(result.inserted_ids)} images into {table_name}")
        else:
            print("No new images to insert")
            
    except Exception as e:
        print(f"Error inserting images into MongoDB: {e}")
    finally:
        client.close()

def insert_encoded_images(image_type, records:list):
    
    """insert encoded images in mongo_db"""
    
    client = pymongo.MongoClient(os.getenv('MONGO_CONNECTION_STRING'))
    
    collection = client.cycling_db[image_type]
    
    result = collection.insert_many(records)
    print(f"Inserted {len(result.inserted_ids)} documents")
    return None

def insert_tabular(df: pd.DataFrame):
    
    """ insert df in mongo_db tabular"""
    
    client = pymongo.Mongoclient(os.getenv('MONGO_CONNECTION_STRING'))
    
    collection = client.cycling_db.tabular
    
    collection.insert_many(df.to_dict('records'))
    return None

def insert_json(profile_dict: dict, to_check: bool, table_name_good:str, table_name_check:str, treated:bool = True):
    
    ''' profile dictionary to good/bad mongo collection '''
    
    client = pymongo.MongoClient(os.getenv('MONGO_CONNECTION_STRING'))
    
    dict_ls = []

    if treated:
        for k, v in profile_dict.items():
            dict_ls.append({'img_url':k, 'array':v.tolist()})
    else:
        for k, v in profile_dict.items():
            dict_ls.append({'img_url':k, 'array':list(v.values())}) 
        
        dict_ls = json.dumps(dict_ls,cls=CustomEncoder)
        dict_ls  = json.loads(dict_ls)
        
    
    if to_check == True:
        #collection = client.cycling_db.to_check_json
        collection = client.cycling_db[table_name_check]
        collection.insert_many(dict_ls, ordered=False)
        print(stylize(f"added to mongo {len(dict_ls)}", colored.fg("red")))
        return None

    #collection = client.cycling_db.good_json    
    collection = client.cycling_db[table_name_good]
    collection.insert_many(dict_ls, ordered=False)
    print(stylize(f"added to mongo {len(dict_ls)}", colored.fg("green")))
    return None
    
    
def check_races_mongo_db(df:pd.DataFrame, column_name:str, table_name:str) -> list:
    
    '''return missing profiles df'''
    
    client = pymongo.MongoClient(os.getenv('MONGO_CONNECTION_STRING'))

    collection = client.cycling_db[table_name]
    
    mongo_ls = collection.distinct(column_name)
        
    db_check = df[column_name].unique().tolist()
    
    missing_profiles = list(set(db_check) - set(mongo_ls))
    
    missing_profiles = df[df[column_name].isin(missing_profiles)][column_name].unique().tolist()
    
    print(len(missing_profiles))
    
    return missing_profiles


def check_birthyear_mongo_db(table:str) -> pd.DataFrame:
    
    """returns birthyear per rider"""

    client = pymongo.MongoClient(os.getenv('MONGO_CONNECTION_STRING'))

    collection = client.cycling_db[table]
    
    column1 = 'name'
    column2 = 'weight'
    column3 = 'height'
    column4 = 'year'
    filter_value = 2023

    pipeline = [
            {"$match": {column4: filter_value}},
            {"$group": {"_id": {"column1": f"${column1}", "column2": f"${column2}", "column3": f"${column3}", "column4": f"${column4}"}}},
            {"$project": {"column1": "$_id.column1", "column2": "$_id.column2", "column3": "$_id.column3", "column4": "$_id.column4", "_id": 0}}
        ]
    
    result = collection.aggregate(pipeline)
    
    mongo_df = pd.DataFrame(list(result)).rename(columns={'column1':'name', 'column2':'weight', 'column3':'height', 'column4':'year'})
    
    return mongo_df

def get_array_mongo_db(img_url_ls:list, table_name:str) -> list:
    
    '''
    batch request via img_url_ls
    -> returns list of numpy arrays
    '''
    
    client = get_mongo_client()  # Use connection pool
    
    db = client.cycling_db
    
    collection = db[table_name]
    
    # Determine column name based on table
    if table_name == 'finish':
        column_name = 'finish'
    else:
        column_name = 'array'
    
    # Use projection to only fetch needed fields
    projection = {'img_url': 1, column_name: 1, '_id': 0}
    
    profiles = list(collection.find(
        { 'img_url' : { '$in' : img_url_ls }},
        projection
    ))
    
    if not profiles:
        return []
    
    profiles_df = pd.DataFrame(profiles)
    
    #check for duplicates
    profiles_df = profiles_df.iloc[profiles_df['img_url'].drop_duplicates().index]

    # O(n) dict lookup instead of O(n log n) sort
    if table_name == 'finish' or table_name == 'profiles':
        url_to_data = {
            row['img_url']: np.array(row[column_name])[:,1] if table_name == 'finish' else np.array(row[column_name])
            for _, row in profiles_df.iterrows()
        }
        return [url_to_data[url] for url in img_url_ls if url in url_to_data]

    elif 'encoded' in table_name:
        url_to_data = {row['img_url']: row[column_name] for _, row in profiles_df.iterrows()}
        result = [url_to_data[url] for url in img_url_ls if url in url_to_data]
        return np.array(result)
    
import pymongo
from pymongo import MongoClient
import sys
import datetime

def copy_collection(connection_string, database_name, source_collection_name, target_collection_name=None):
    """
    Copy a MongoDB collection from source to target within the same database.
    If target_collection_name is not provided, it will use the same as source with '_copy' suffix.
    """
    # Set default values if not provided
    if target_collection_name is None:
        target_collection_name = f"{source_collection_name}_copy"
    
    # Connect to MongoDB
    client = MongoClient(connection_string)
    db = client[database_name]
    
    # Verify source collection exists
    if source_collection_name not in db.list_collection_names():
        raise ValueError(f"Source collection '{source_collection_name}' does not exist in database '{database_name}'")
    
    source_collection = db[source_collection_name]
    
    # Create target collection if it doesn't exist
    if target_collection_name not in db.list_collection_names():
        db.create_collection(target_collection_name)
    
    target_collection = db[target_collection_name]
    
    # Copy all documents from source to target
    documents = list(source_collection.find())
    
    print(f"Found {len(documents)} documents in source collection '{source_collection_name}'")
    
    if documents:
        # First, clear the target collection to avoid duplicates
        target_collection.delete_many({})
        
        # Then insert the documents
        target_collection.insert_many(documents)
        print(f"Copied {len(documents)} documents to target collection '{target_collection_name}'")
    else:
        print("No documents to copy")
    
    # Copy indexes
    indexes = source_collection.index_information()
    for index_name, index_info in indexes.items():
        # Skip the default _id index
        if index_name == '_id_':
            continue
            
        keys = index_info['key']
        options = {k: v for k, v in index_info.items() if k != 'key' and k != 'v'}
        
        print(f"Creating index: {index_name}")
        target_collection.create_index(keys, **options)
    
    print(f"Collection copy completed: '{source_collection_name}' -> '{target_collection_name}'")

if __name__ == "__main__":
    # Use the provided connection string and fixed database name
    MONGO_CONNECTION_STRING = os.getenv('MONGO_CONNECTION_STRING')
    DATABASE_NAME = "cycling_db"
    MONGO_TABULAR_PRODUCTION = os.getenv('MONGO_TABULAR_PRODUCTION')
    
    # Generate target collection name with today's date
    today = datetime.datetime.now().strftime("%Y%m%d")
    
    target_collection_name = f"{MONGO_TABULAR_PRODUCTION}_backup_{today}"
    
    print(f"Starting collection copy: '{MONGO_TABULAR_PRODUCTION}' -> '{target_collection_name}'")
    
    try:
        copy_collection(
            connection_string=MONGO_CONNECTION_STRING,
            database_name=DATABASE_NAME,
            source_collection_name=MONGO_TABULAR_PRODUCTION,
            target_collection_name=target_collection_name
        )
    except Exception as e:
        print(f"Error occurred: {e}")
        sys.exit(1)
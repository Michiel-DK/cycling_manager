#!/usr/bin/env python3
"""
Add MongoDB indexes to speed up img_url queries
Run once to optimize database performance
"""

import pymongo
import os
from colorama import Fore, Style

def create_indexes():
    """Create indexes on all image collections"""
    
    # Connect to MongoDB
    connection_string = os.getenv('MONGO_CONNECTION_STRING', 'mongodb://mongo_admin:mongo_admin@127.0.0.1:27017')
    client = pymongo.MongoClient(connection_string)
    db = client.cycling_db
    
    # Collections that use img_url queries
    collections = [
        'finish',
        'profiles', 
        'encoded_profiles',
        'encoded_finish',
        'raw_profiles',
        'raw_finish'
    ]
    
    print(f"\n{Fore.CYAN}Creating MongoDB indexes...{Style.RESET_ALL}\n")
    
    for collection_name in collections:
        try:
            collection = db[collection_name]
            
            # Check if collection exists
            if collection_name not in db.list_collection_names():
                print(f"{Fore.YELLOW}⊘ Skipping {collection_name} (doesn't exist){Style.RESET_ALL}")
                continue
            
            # Create index on img_url
            result = collection.create_index([('img_url', 1)], background=True, unique=False)
            
            # Get collection stats
            count = collection.count_documents({})
            
            print(f"{Fore.GREEN}✓ Index created on {collection_name}.img_url ({count:,} documents){Style.RESET_ALL}")
            
        except pymongo.errors.OperationFailure as e:
            if "already exists" in str(e):
                print(f"{Fore.BLUE}✓ Index already exists on {collection_name}.img_url{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}✗ Error creating index on {collection_name}: {e}{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}✗ Error with {collection_name}: {e}{Style.RESET_ALL}")
    
    print(f"\n{Fore.GREEN}Index creation complete!{Style.RESET_ALL}")
    print(f"{Fore.CYAN}Expected query speedup: 50-70% on large collections{Style.RESET_ALL}\n")
    
    client.close()

if __name__ == '__main__':
    create_indexes()

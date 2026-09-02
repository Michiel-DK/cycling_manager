import keras.backend as K
import pandas as pd
import numpy as np
import json
import csv
import os
import ast
from datetime import datetime




def abs_KL_div(y_true, y_pred):
    y_true = K.clip(y_true, K.epsilon(), None)
    y_pred = K.clip(y_pred, K.epsilon(), None)
    return K.sum( K.abs( (y_true- y_pred) * (K.log(y_true / y_pred))), axis=-1)


def top_classic_riders2(preds, test_df, path, y_encoder=False):
    
    if y_encoder:
        preds_enc = preds[0][:,:,1]
        preds_dec = preds[1][:,:,1]
        
        test_df['array_preds_dec'] = preds_dec.tolist()
        test_df['array_preds_enc'] = preds_enc.tolist()
        
    else:
        preds_dec = preds
        test_df['array_preds_dec'] = preds_dec.tolist()
        
    test_df['score'] = preds_dec.sum(axis=1)
    test_df = test_df.sort_values('score', ascending=False)
    
    print(test_df.head(40))
    
    merged_path = f'{path}/classics_score.txt'
    
    test_df.to_csv(merged_path, header=None, index=None, sep=' ', mode='a')
    

def flatten_preds(data):
    
    data.columns = data.columns = ['rider', 'year', 'pred_tour','tour_races', 'season_races', 'tour_pred', 'season_pred', 'sum']
    
    def convert_races(x):
        return [str(item) for item in ast.literal_eval(x)]
    
    def convert_preds(x):
        return [str(item) for item in ast.literal_eval(x)]
    
    
    data['tour_pred'] = data.tour_pred.apply(convert_preds)
    data['tour_races'] = data.tour_races.apply(convert_races)
    
    size = 11
    
    data['tour_races'] = data.tour_races.apply(lambda x: x + [0] * max(0, size - len(x)))
    
    data['rider'] = data.rider.apply(lambda x: [x] * 11)    

    df = data.explode(['rider', 'tour_races', 'tour_pred'])[['rider', 'tour_races', 'tour_pred']]
    
    df['tour_pred'] = df.tour_pred.astype('float')
    
    df = pd.pivot_table(data=df,columns='tour_races', index='rider', values='tour_pred')
    
    return df

# def df_to_count(df, path, topn):
    
#     """
#     Function to generate predict artifacts:
#     df: should be individual tour
#     path: local path to save
#     """
#     #import ipdb;ipdb.set_trace()
#     tour = df.race_name.unique()[0]
        
#     ls = []
    
    
#     full_path = merged_path = f'{path}/{tour}_3_full_{datetime.now()}.txt'
#     df.to_csv(full_path, header=None, index=None, sep=' ', mode='a')
#     print(f"Full per day data saved at {merged_path}")

#     for i in range(0,21):
#         ls.append(df[['name',i]].sort_values(by=i, ascending=False).head(topn).reset_index(drop=True).name)
#     merged = pd.concat(ls, axis=0).value_counts().reset_index()
    
#     merged_path = f'{path}/{tour}_3_counts_{datetime.now()}.txt'
    
#     merged.to_csv(merged_path, header=None, index=None, sep=' ', mode='a')
    
#     print(f"Count per day data saved at {merged_path}")
    
#     means = df[['name', 'year', 'race_name', 'mean']].sort_values(by='mean', ascending=False).head(topn)
    
#     means_path = f'{path}/{tour}_means_3_{datetime.now()}.txt'
    
#     means.to_csv(means_path, header=None, index=None, sep=' ', mode='a')
    
#     print(f"Total mean per tour data saved at {means_path}")
    
#     return None


# def get_top_riders(preds, proba, test, y_encoder_img_ls_test, path, topn, pred_mask):
    
#     """
#     Redundant -> to change!!!
    
#     prints top 50 riders per prediction tour:
#     - preds: prediction array
#     - test: df_test
#     - y_encoder_img_ls: images for test
#     - path: path to save txt file of predictions
    
#     """
#     import ipdb;ipdb.set_trace()
    
#     preds_1 = proba

#     pred_df = pd.concat([pd.DataFrame(x).T for x in preds_1])

#     predicition_df = test.reset_index(drop=True).merge(pred_df.reset_index(drop=True), left_index=True, right_index=True)
    
#     mask_cutoff = pred_mask
    
#     mask = np.sum(y_encoder_img_ls_test.numpy()==1.0, axis=1)>=mask_cutoff
    
#     predicition_df = predicition_df[mask]

#     tdf = predicition_df[predicition_df['race_name']=='tour-de-france']

#     tdf['sum'] = tdf.iloc[:,-21:-1].sum(axis=1)

#     tdf_sum = tdf[['name', 'sum']].sort_values(by='sum', ascending=False).head(topn)
    
#     print(tdf_sum)
    
#     tdf['mean'] = tdf.iloc[:,-21:-1].mean(axis=1)

#     tdf_mean = tdf[['name', 'mean']].sort_values(by='mean', ascending=False).head(topn)
    
#     print(tdf_mean)
    
#     giro = predicition_df[predicition_df['race_name']=='giro-d-italia']
    
#     giro['sum'] = giro.iloc[:,-21:-1].sum(axis=1)

#     giro_sum = giro[['name', 'sum']].sort_values(by='sum', ascending=False).head(topn)
    
#     print(giro_sum)
    
#     giro['mean'] = giro.iloc[:,-21:-1].mean(axis=1)

#     giro_mean = giro[['name', 'mean']].sort_values(by='mean', ascending=False).head(topn)
    
#     print(giro_mean)
    
#     vuelta = predicition_df[predicition_df['race_name']=='vuelta-a-espana']
    
#     vuelta['sum'] = vuelta.iloc[:,-21:-1].sum(axis=1)

#     vuelta_sum = vuelta[['name', 'sum']].sort_values(by='sum', ascending=False).head(topn)
    
#     print(vuelta_sum)
    
#     vuelta['mean'] = vuelta.iloc[:,-21:-1].mean(axis=1)
    
#     vuelta_mean = vuelta[['name', 'mean']].sort_values(by='mean', ascending=False).head(topn)
        
#     print(vuelta_mean)
    
#     for df in [giro, tdf, vuelta]:
#         if len(df) > 0:
#             df_to_count(df, path, topn)            
    
#     return None

def df_to_count(df, path, topn):
    """
    Function to generate predict artifacts:
    - full_path: saves full probability data per stage
    - merged_path: saves rider top20 appearance counts
    - means_path: saves mean probability data
    
    Parameters:
    df: DataFrame for individual tour
    path: local path to save files
    topn: number of top riders to include
    """
    import pandas as pd
    from datetime import datetime
    
    tour = df.race_name.unique()[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Save the full probability data
    # Create a copy to avoid modifying the original
    full_df = df.copy()
    
    # Save the full probability data (all columns including predictions)
    full_path = f'{path}/{tour}_3_full_{timestamp}.txt'
    full_df.to_csv(full_path, sep=' ', index=False)
    print(f"Full probability data saved at {full_path}")
    
    # 2. Save the top rider count data (appearance in top positions)
    counts_list = []
    
    # Find prediction columns - assuming they're numeric columns at indices 0-20
    # These are the stage prediction columns
    stage_cols = list(range(21))  # 0 to 20 for 21 stages
    
    for i in stage_cols:
        if i in full_df.columns:
            # Get top N riders for this stage, sorted by probability
            top_riders = full_df[['name', i]].sort_values(by=i, ascending=False).head(topn).name
            counts_list.append(top_riders)
    
    # Count appearances across all stages
    if counts_list:
        merged = pd.concat(counts_list).value_counts().reset_index()
        merged.columns = ['rider', 'count']
        
        # Save the count data
        merged_path = f'{path}/{tour}_3_counts_{timestamp}.txt'
        merged.to_csv(merged_path, sep=' ', index=False)
        print(f"Count per day data saved at {merged_path}")
    else:
        print("Warning: No stage columns found for count calculation")
    
    # 3. Save the mean probability data
    # Calculate mean if not already present
    if 'mean' not in full_df.columns:
        # Find which stage columns actually exist in the DataFrame
        existing_stage_cols = [col for col in stage_cols if col in full_df.columns]
        full_df['mean'] = full_df[existing_stage_cols].mean(axis=1)
    
    # Get top riders by mean probability
    means = full_df[['name', 'year', 'race_name', 'mean']].sort_values(by='mean', ascending=False).head(topn)
    
    # Save the mean data
    means_path = f'{path}/{tour}_means_3_{timestamp}.txt'
    means.to_csv(means_path, sep=' ', index=False)
    print(f"Total mean per tour data saved at {means_path}")
    
    return None

def get_top_riders(preds, proba, test, y_encoder_img_ls_test, path, topn, pred_mask):
    """
    Process predictions and generate reports for each tour.
    Masking functionality has been removed to avoid length mismatches.
    
    Parameters:
    - preds: binary prediction array 
    - proba: probability prediction array
    - test: test DataFrame with columns [name, year, race_name]
    - y_encoder_img_ls_test: tensor of shape (n_samples, n_stages) (not used anymore)
    - path: path to save output files
    - topn: number of top riders to show/save
    - pred_mask: minimum number of valid stages (not used anymore)
    
    Returns: None (files are saved to disk)
    """
    import pandas as pd
    import numpy as np
    
    # Convert probability array to DataFrame
    # Assuming proba is of shape [n_samples, n_stages, 1]
    # We need to reshape it to [n_samples, n_stages]
    if isinstance(proba, list):
        # If it's a list of arrays, concatenate them
        proba_reshaped = np.concatenate([p.squeeze() for p in proba], axis=0)
    else:
        # If it's already an array, just squeeze it
        proba_reshaped = proba.squeeze()
    
    # Create a DataFrame with stage numbers as columns (0-20)
    pred_columns = list(range(21))  # 0 to 20 for 21 stages
    pred_df = pd.DataFrame(proba_reshaped, columns=pred_columns)
    
    # Merge predictions with test data
    prediction_df = pd.concat([test.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
    
    # Process each tour separately
    tours = ['tour-de-france', 'giro-d-italia', 'vuelta-a-espana']
    
    for tour in tours:
        tour_df = prediction_df[prediction_df['race_name'] == tour]
        
        if len(tour_df) > 0:
            # Calculate sum and mean of predictions across existing stage columns
            existing_stage_cols = [col for col in pred_columns if col in tour_df.columns]
            
            if existing_stage_cols:
                tour_df['sum'] = tour_df[existing_stage_cols].sum(axis=1)
                tour_df['mean'] = tour_df[existing_stage_cols].mean(axis=1)
                
                # Print top riders by mean
                print(f"\nTop {min(topn, len(tour_df))} riders for {tour} by mean probability:")
                print(tour_df[['name', 'mean']].sort_values(by='mean', ascending=False).head(topn))
                
                # Generate report files
                df_to_count(tour_df, path, topn)
            else:
                print(f"No valid stage columns found for {tour}")
    
    return None

class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(CustomEncoder, self).default(obj)

def write_to_csv(file_path, data_dict):
    # Check if the file exists
    file_exists = os.path.isfile(file_path)

    # Open the CSV file in append mode
    with open(file_path, 'a', newline='') as csv_file:
        fieldnames = data_dict.keys()
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

        # If the file is newly created, write the header
        if not file_exists:
            writer.writeheader()

        # Write the data to the CSV file
        writer.writerow(data_dict)
        
def create_empty_csv(file_path):
    # Open the CSV file in write mode
    with open(file_path, 'w', newline='') as csv_file:
        pass  # 
    
    
def convert_time(t):
    parts = t.split(':')
    
    if len(parts) == 2:  # MM:SS format
        return f"00:{int(parts[0]):02}:{int(parts[1]):02}"
    elif len(parts) == 3:  # H:MM:SS format
        return f"{int(parts[0]):02}:{int(parts[1]):02}:{int(parts[2]):02}"
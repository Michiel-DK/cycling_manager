from cycling_manager.sequence.sequences_full_season import get_full_sequence_fs
from cycling_manager.preprocessing.preprocess import get_data, preprocess, split
from cycling_manager.models.model_full_season_v5 import *
from cycling_manager.registry_2 import save_model
from cycling_manager.utils import *
from cycling_manager.params import *
import pandas as pd
from datetime import datetime
import random
from tensorflow.keras.initializers import Constant
import tensorflow as tf

import mlflow

from colorama import Fore, Style

import colored
from colored import stylize

import time

def preproc(end:int,
            start:int,
            manual_val:bool = False):
    
    """
    Get data, preprocess and split into train/val/test
    
    - start: start year
    - end: last year to take into acmean
    
    """
    
    df = preprocess(get_data(local=False), filter = 2017)
    train, val, test = split(df, end=end, start=start, flow='only_tours', manual_val=manual_val)
    
    
    return df, train, val, test

def get_seq(df, subset, maxlen_num=20, 
            maxlen_img=20, img=True, binary=True, 
            y_encoder = True, num_cap=999, img_cap=999, 
            resnet=False, moving_average_dict=
            {1.0:20, 2.0:20, 3.0:20, 4.0:20, 5.0:20}):
    
    """
    gets sequences for train/val/test:
    
    - df: full df to extract data from
    - subset: df of rider/year/tour
    - maxlen_num: maximum length numerical features
    - maxlen_num: maximum length image features
    - img: include or exclude images
    - binary: binary/multi/regression
    - y_encoder: True if include result in encoder
    - num_cap: include races based on finishing positition
    - img_cap: include img based on finishing position
    - resnet: to use pretrained resnet as img processor
    """
    if not y_encoder:
        
        X_encoder_profile_tensor, X_encoder_finish_tensor, X_encoder_num_tensor, X_decoder_profile_tensor, X_decoder_finish_tensor, X_decoder_num_tensor, y_decoder_tensor, rider_ls=get_full_sequence_fs(
            df=df, riders=subset, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder_get=y_encoder, num_cap= num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
        
        return X_encoder_profile_tensor, X_encoder_finish_tensor, X_encoder_num_tensor, X_decoder_profile_tensor, X_decoder_finish_tensor, X_decoder_num_tensor, y_decoder_tensor , rider_ls

def get_bias(y_decoder):
    
    """
    extracts bias for imbalanced y -> gets included in model
    """

    unique_values = np.unique(y_decoder, return_counts=True)[-1]
    
    bias = np.array([np.log(unique_values[-1]/unique_values[0])])
    
    print(Fore.RED + f"\n bias {bias} for training set" + Style.RESET_ALL)
    
    bias = Constant(bias)
    
    return bias

def flow(
        end = 2023,
        start = 2020,
        manual_val = True,
        maxlen_num = 10,
        maxlen_img = 10,
        img = True,
        binary = 'points',
        y_encoder = True,
        num_cap = 999,
        img_cap = 999,
        resnet = False,
        tensorboard = True,
        lr_patience = 5,
        lr_monitor = 'val_loss',
        es_patience = 21,
        es_monitor = 'val_loss',
        model_type = 'full_season_cnn_old',
        moving_average_dict={1.0:40, 2.0:40, 3.0:30, 4.0:20, 5.0:10},
        runs=1
        ):


        time_start = datetime.now()
        
        #creates empty csv for test cases to skip for prediction
        #create_empty_csv(f'model_bucket/diction_skip/{os.getenv("MODEL_TYPE")}.csv')
        
        df, train, val, test = preproc(end, start, manual_val)
        
        #train = train.sample(20)
        #val = val.sample(10)
        #test = test.sample(10)
        
        
        X_encoder_profile_train, X_encoder_finish_train, X_encoder_num_train, X_decoder_profile_train, X_decoder_finish_train, X_decoder_num_train, y_decoder_train, train_rider_ls =get_seq(
            df, train, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
        
        #initial_bias = get_bias(X_decoder_num_tensor)

        X_encoder_profile_test, X_encoder_finish_test, X_encoder_num_test, X_decoder_profile_test, X_decoder_finish_test, X_decoder_num_test, y_decoder_test, test_rider_ls=get_seq(
            df, test, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)

        #val_bias = get_bias(y_decoder_val)
        
        X_encoder_profile_val, X_encoder_finish_val, X_encoder_num_val, X_decoder_profile_val, X_decoder_finish_val, X_decoder_num_val, y_decoder_val, val_rider_ls=get_seq(
            df, val, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict) 

        if y_decoder_val.shape[1] < 11:
                y_decoder_val = tf.keras.utils.pad_sequences(y_decoder_val, maxlen=11, padding='post', value=-999.)
                X_decoder_num_val = tf.keras.utils.pad_sequences(X_decoder_num_val, maxlen=11, padding='post', value=-999.)
                X_decoder_finish_val = tf.keras.utils.pad_sequences(X_decoder_finish_val, maxlen=11, padding='post', value=-999.)
                X_decoder_profile_val = tf.keras.utils.pad_sequences(X_decoder_profile_val, maxlen=11, padding='post', value=-999.)       
        
        
        #test_bias = get_bias(y_decoder_test)
        
        flat_train = y_decoder_train.flatten()
        flat_train = flat_train[flat_train!=-999.]
        
        class_weights = generate_class_weights(flat_train)
        #class_weights = 'balanced'
        #class_weights[-999.] = 0.0
        
        end_preproc = datetime.now()
        
        preproc_time_min = int((end_preproc-time_start).total_seconds() / 60) % 60
        
        time_start = datetime.now()
        
        for run in range(0,runs):
            
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            
            #activation = random.choice(['elu'])
            adam_beta_1 = random.uniform(0.94, 0.95)
            #adam_beta_1 = 0.9239
            adam_beta_2 = random.uniform(0.98, 0.995)
            #adam_beta_2 = 0.9785
            
            initial_learning_rate = 0.01
            
            shuffle =  random.choice([False, True])
            #states =  random.choice([False, True])
            batchsize =  random.choice([32])
            
            validation_data = ([X_encoder_profile_val, X_encoder_finish_val, X_encoder_num_val, X_decoder_profile_val, X_decoder_finish_val, X_decoder_num_val],  y_decoder_val)
            
            
            #precision_treshold = random.choice([0.15, 0.2, 0.3])
                        
            #encoder_dropout = random.uniform(0.15, 0.2)
            
            #encoder_regularizer= random.uniform(0.15, 0.2)
            
            #decoder_dropout = random.uniform(0.2, 0.3)
            
            #decoder_regularizer= random.uniform(0.2, 0.3)
            
            #random_choice = random.choice([20, 30])
            
            #AUTOLOG MODEL
            mlflow.tensorflow.autolog()
            
            model, c = combine_model(
                    X_encoder_profile_tensor=X_encoder_profile_train,
                    X_encoder_finish_tensor=X_encoder_finish_train,
                    X_encoder_num_tensor=X_encoder_num_train,
                    X_decoder_profile_tensor=X_decoder_profile_train,
                    X_decoder_finish_tensor=X_decoder_finish_train,
                    X_decoder_num_tensor=X_decoder_num_train,
                    plot = True
                    )
            
            
            ### fix c in save
        
            compile_model(model, initial_learning_rate, adam_beta_1, adam_beta_2)
            
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            
            model, history = train_model(
                    model=model,
                    X_encoder_profile_tensor=X_encoder_profile_train,
                    X_encoder_finish_tensor=X_encoder_finish_train,
                    X_encoder_num_tensor=X_encoder_num_train,
                    X_decoder_profile_tensor=X_decoder_profile_train,
                    X_decoder_finish_tensor=X_decoder_finish_train,
                    X_decoder_num_tensor=X_decoder_num_train,
                    y_decoder_tensor = y_decoder_train,
                    batch_size=batch_size,
                    es_patience=es_patience,
                    es_monitor=es_monitor,
                    lr_monitor=lr_monitor,
                    lr_patience=lr_patience,
                    validation_split=0.2,
                    validation_data=validation_data,
                    tensorboard=tensorboard,
                    shuffle=shuffle,
                    timestamp=timestamp,
                    #class_weights=class_weights
                    )
            
            end_model = datetime.now()
            
            model_time_min = int((end_model-time_start).total_seconds() / 60) % 60

            #set metrics -> TO AUTOMATE
                        
            val_loss = min(history.history['val_loss'])
            
            val_ind = history.history['val_loss'].index(val_loss)
            
            train_loss = history.history['loss'][val_ind]
            train_accuracy = history.history['sparse_categorical_accuracy'][val_ind]
            val_accuracy = history.history['val_sparse_categorical_accuracy'][val_ind]
            
            
            params = dict(
                    context='train',
                    model_type=model_type,
                    seq_set_start=start,
                    seq_set_end=end,
                    seq_val_set_size = val[['year', 'race_name']].drop_duplicates().values,
                    seq_maxlen_num = maxlen_num,
                    seq_maxlen_img = maxlen_img,
                    seq_img = img,
                    seq_binary = binary,
                    seq_y_encoder = y_encoder,
                    seq_num_cap = num_cap,
                    seq_img_cap = img_cap,
                    seq_extra = 'fix for sequence decoder + all performance + removed age',
                    seq_moving_average = moving_average_dict,
                    encoder_resnet = resnet,
                    X_encoder_profile_tensor=X_encoder_profile_train.shape,
                    X_encoder_finish_tensor=X_encoder_finish_train.shape,
                    X_encoder_num_tensor=X_encoder_num_train.shape,
                    X_decoder_profile_tensor=X_decoder_profile_train.shape,
                    X_decoder_finish_tensor=X_decoder_finish_train.shape,
                    X_decoder_num_tensor=X_decoder_num_train.shape,
                    y_decoder_tensor = y_decoder_train.shape,
                    hyper_batch_size=batchsize,
                    hyper_lr_patience=lr_patience,
                    hyper_es_patience=es_patience,
                    hyper_shuffle = shuffle,
                    hyper_adam_beta_1 = adam_beta_1, 
                    hyper_adam_beta_2 = adam_beta_2,
                    time_preproc_min=preproc_time_min,
                    time_model_min=model_time_min
                    )
            
            #save metrics
                
            metrics = dict(
                val_loss=val_loss,
                    train_loss=train_loss,
                    train_accuracy=train_accuracy,
                    val_accuracy=val_accuracy)
            
            try:
                save_model(model, params=params, metrics=metrics)
            except:
                print(stylize(f"cloud saving failed for model  {timestamp}", colored.fg("red")))
                pass
            
            if 'onto' in MODEL_TYPE:
                pad_value = 21
            elif 'fuse' in MODEL_TYPE:
                pad_value = 11
            
            if y_decoder_test.shape[1] < pad_value:
                y_decoder_test = tf.keras.utils.pad_sequences(y_decoder_test, maxlen=pad_value, padding='post')
                X_decoder_num_test = tf.keras.utils.pad_sequences(X_decoder_num_test, maxlen=pad_value, padding='post')
                X_decoder_profile_test = tf.keras.utils.pad_sequences(X_decoder_profile_test, maxlen=pad_value, padding='post')
                X_decoder_finish_test = tf.keras.utils.pad_sequences(X_decoder_finish_test, maxlen=pad_value, padding='post')

                
            eval = model.evaluate([X_encoder_profile_test, X_encoder_finish_test, X_encoder_num_test, X_decoder_profile_test, X_decoder_finish_test, X_decoder_num_test], y_decoder_test.astype('float'))
            
            #set test metrics
            eval_metrics = dict(
                test_loss = eval[0],
                test_cat_acc= eval[1]
            )
            
            #preds
            preds = model.predict([X_encoder_profile_test, X_encoder_finish_test, X_encoder_num_test, X_decoder_profile_test, X_decoder_finish_test, X_decoder_num_test])
            
            
            if 'multi' in MODEL_TYPE:
                preds =  preds[:,:,1]
            elif model_type == 'cycling_classics':
                import ipdb;ipdb.set_trace()
                preds = preds[1]
            elif model_type == 'cycling_full':
                preds = preds
            elif model_type == 'cycling_full_good_profiles':
                preds =  preds[:,:,1]
            
            path = f'model_bucket/full_season/{timestamp}'
            
            #save model?
            model.save(path)
            
            path = f'model_bucket/full_season/{timestamp}'
            
            test = pd.DataFrame(test_rider_ls)
            test.drop(columns='encoder_ls', inplace=True)
            
            ###
            test_df = test
            test_df['len'] = test_df.decoder_ls.apply(lambda x: len(x))
            new_pred_ls = []
            
            preds_dec = preds
            test_df['array_preds_dec'] = preds_dec.tolist()
            
            for x, y in test_df.iterrows():
                new_pred_ls.append((y['array_preds_dec'][0:y['len']]))
                
            test_df['new_pred']=new_pred_ls
            new_test_df = test_df.explode(['new_pred', 'decoder_ls'])
            new_test_df = new_test_df[['rider', 'decoder_ls', 'new_pred']]
            
            new_test_df = new_test_df.pivot(index='rider', values='new_pred', columns='decoder_ls')
            
            new_test_df.dropna(inplace=True)
            merged_path = f'{path}/full_preds.txt'
            
            new_test_df = new_test_df.reset_index()
            
            new_test_df.to_csv(merged_path, header=True, index=None, sep=' ', mode='a')
            
            ranked_df = new_test_df.drop(columns='rider').astype('float').rank(numeric_only = True, ascending=False, method='min', axis=0)
            rider_df = new_test_df[['rider']]
            merged_df = rider_df.merge(ranked_df, left_index=True, right_index=True)
            
            ls=[]
                        
            for i in list(merged_df.columns[1:]):
                ls.append(merged_df[['rider',i]].sort_values(by=i, ascending=True).head(20).reset_index(drop=True).rider)
            
            pred_df = pd.concat(ls).value_counts().reset_index()
            
            #import ipdb;ipdb.set_trace()
            
            merged_path = f'{path}/summary_scores.txt'
            pred_df.to_csv(merged_path, header=True, index=None, sep=' ', mode='a')
            
            print(pred_df)
            
            
            #get top riders and save in path
            #top_classic_riders2(preds, test, path)
                        
            #save image model in path
            open(f'{path}/model.png', 'wb').write(c.data)
            

            predict_params  = dict(
                    context='test/predict'
                )
            
            #predict_params.update(eval_params)
            try:
                save_model(artifacts=path, params=predict_params, metrics = eval_metrics)
            except:
                print(stylize(f"cloud saving failed for model  {timestamp}", colored.fg("red")))
                pass
        

    
if __name__ == '__main__':
        
    maxlen_num = random.choice([25])
    maxlen_img = maxlen_num
    manual_val = True
    end = 2023
    start = 2020
    img = True
    binary = 'multi'
    y_encoder = False
    num_cap = 999
    img_cap = 999
    resnet = False
    tensorboard = True
    batch_size = 32
    lr_patience = 4
    lr_monitor = 'val_loss' ##to check
    es_patience = 25
    es_monitor = 'val_loss' ##to check
    # pred_mask = 3
    # pred_topn = 40
    model_type = os.environ.get('MODEL_TYPE')
    runs=2
    moving_average = 40
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    
    try:
        flow(
                end = end,
                start = start,
                maxlen_num = maxlen_num,
                maxlen_img = maxlen_img,
                manual_val=manual_val,
                img = img,
                binary = binary,
                y_encoder = y_encoder,
                num_cap = num_cap,
                img_cap = img_cap,
                resnet = resnet,
                tensorboard = tensorboard,
                lr_patience = lr_patience,
                lr_monitor = lr_monitor,
                es_patience = es_patience,
                es_monitor = es_monitor,
                # pred_mask = pred_mask,
                # pred_topn = pred_topn,
                model_type = model_type,
                moving_average_dict= {1.0:moving_average,
                                                2.0:moving_average,
                                                3.0:moving_average,
                                                4.0:moving_average,
                                                5.0:moving_average},
                runs=runs)
        
    except Exception as e:
            import ipdb, traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            ipdb.post_mortem(tb)
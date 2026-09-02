from cycling_manager.sequence.sequences_combo import get_full_sequence
from cycling_manager.preprocessing.preprocess import get_data, preprocess, split
from cycling_manager.models.model_combo import *
from cycling_manager.registry_2 import save_model
from cycling_manager.utils import get_top_riders
import random
import os
import numpy as np

import pandas as pd
from datetime import datetime

from cycling_manager.params import *

from tensorflow.keras.initializers import Constant

from colorama import Fore, Style

import colored
from colored import stylize

import time

def preproc(end:int,
            start:int):
    
    """
    Get data, preprocess and split into train/val/test
    
    - start: start year
    - end: last year to take into acmean
    
    """
    
    df = preprocess(get_data(local=False))
    train, val, test = split(df, end, start, flow='only_tours')
    
    
    return df, train, val, test

def get_seq(df, subset, maxlen_num=30, maxlen_img=30, img=True, binary='dense_binary', y_encoder = False, num_cap=999, img_cap=999, resnet=False, moving_average_dict={1.0:20, 2.0:20, 3.0:20, 4.0:20, 5.0:20}):
    
    """
    gets sequences for train/val/test:
    
    - df: full df to extract data from
    - subset: df of rider/year/tour
    - maxlen_num: maximum length numerical features
    - maxlen_num: maximum length image features
    - img: include or exclude images
    - binary: True for binary classification, else regression
    - y_encoder: True if include result in encoder
    - num_cap: include races based on finishing positition
    - img_cap: include img based on finishing position
    - resnet: to use pretrained resnet as img processor
    """
    
    X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls =\
    get_full_sequence(df, subset, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
    
    return X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls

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
        end = 2022,
        start = 2018,
        maxlen_num = 20,
        maxlen_img = 20,
        img = True,
        binary = 'multi',
        y_encoder = False,
        num_cap = 999,
        img_cap = 999,
        resnet = False,
        tensorboard = True,
        lr_patience = 4,
        lr_monitor = 'val_loss',
        es_patience = 9,
        es_monitor = 'val_loss',
        pred_mask = 3,
        pred_topn = 40,
        model_type = 'dense_multi',
        moving_average_dict={1.0:40, 2.0:40, 3.0:30, 4.0:20, 5.0:10},
        runs=1
        ):

        time_start = datetime.now()
        
        df, train, val, test = preproc(end, start)
        
        X_decoder_num_train, y_decoder_train, X_encoder_num_train, X_decoder_img_ls_train, X_encoder_img_ls_train, y_encoder_img_ls_train=\
        get_seq(df, train, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
        
        initial_bias = get_bias(y_decoder_train)

        X_decoder_num_val, y_decoder_val, X_encoder_num_val, X_decoder_img_ls_val, X_encoder_img_ls_val, y_encoder_img_ls_val =\
        get_seq(df, val, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
        
        val_bias = get_bias(y_decoder_val)
        
        X_decoder_num_test, y_decoder_test, X_encoder_num_test, X_decoder_img_ls_test, X_encoder_img_ls_test, y_encoder_img_ls_test =\
        get_seq(df, test, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet, moving_average_dict=moving_average_dict)
        
        test_bias = get_bias(y_decoder_test)
        
        if 'onto' in MODEL_TYPE:
                pad_value = 21
        elif 'fuse' in MODEL_TYPE:
                pad_value = 11
                
        if y_decoder_val.shape[1] < pad_value:
                y_decoder_val = tf.keras.utils.pad_sequences(y_decoder_val, maxlen=pad_value, padding='post')
                X_decoder_num_val = tf.keras.utils.pad_sequences(X_decoder_num_val, maxlen=pad_value, padding='post')
                X_decoder_img_ls_val = tf.keras.utils.pad_sequences(X_decoder_img_ls_val, maxlen=pad_value, padding='post')
            
        if y_decoder_test.shape[1] < pad_value:
                y_decoder_test = tf.keras.utils.pad_sequences(y_decoder_test, maxlen=pad_value, padding='post')
                X_decoder_num_test = tf.keras.utils.pad_sequences(X_decoder_num_test, maxlen=pad_value, padding='post')
                X_decoder_img_ls_test = tf.keras.utils.pad_sequences(X_decoder_img_ls_test, maxlen=pad_value, padding='post')
        
        end_preproc = datetime.now()
        
        preproc_time_min = int((end_preproc-time_start).total_seconds() / 60) % 60
        
        time_start = datetime.now()
        
        for run in range(0,runs):
            
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            
            activation = random.choice(['elu'])
            adam_beta_1 = random.uniform(0.89, 0.93)
            adam_beta_2 = random.uniform(0.95, 0.99)
            
            shuffle =  random.choice([False, True])
            states =  random.choice([False, True])
            batchsize =  random.choice([32])
            
            precision_treshold = random.choice([0.15, 0.2, 0.3])
                        
            encoder_dropout = random.uniform(0.15, 0.2)
            
            encoder_regularizer= random.uniform(0.15, 0.2)
            
            decoder_dropout = random.uniform(0.2, 0.3)
            
            decoder_regularizer= random.uniform(0.2, 0.3)
            
            random_choice = random.choice([20, 30])
            
            model = combine_model(X_encoder_num_train, X_decoder_num_train, X_encoder_img_ls_train, X_decoder_img_ls_train, initial_bias, encoder_dropout, encoder_regularizer, decoder_dropout, decoder_regularizer, states, activation, model_type)
        
            compile_model(model, precision_treshold, adam_beta_1, adam_beta_2,model_type)
            
            timestamp = time.strftime("%Y%m%d-%H%M%S")
                    
            model, history = train_model(model, X_encoder_num_train, X_decoder_num_train, X_encoder_img_ls_train, X_decoder_img_ls_train, y_decoder_train,\
                batch_size=batchsize, lr_patience=lr_patience, es_patience=es_patience, lr_monitor=lr_monitor, es_monitor=es_monitor,\
                        validation_data=([X_encoder_num_val, X_decoder_num_val, X_encoder_img_ls_val, X_decoder_img_ls_val], y_decoder_val),
                        tensorboard=tensorboard, shuffle=shuffle, timestamp=timestamp)
            
            end_model = datetime.now()
            
            model_time_min = int((end_model-time_start).total_seconds() / 60) % 60
                        
            import re
            if model_type == 'dense_multi':
                pattern = re.compile(r'val_custom_precision.*')
            else:
                pattern = re.compile(r'val_custom_precision.*')
            
            for key in history.history:
                if pattern.match(key):
                    val_precision = history.history[key]

            pattern = re.compile(r'val_loss.*')
            
            for key in history.history:
                if pattern.match(key):
                    val_loss = history.history[key]
            
            
            val_loss = np.min(val_loss)
            val_precision = np.max(val_precision)
            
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
                    seq_extra = 'added points',
                    seq_moving_average = moving_average_dict,
                    encoder_resnet = resnet,
                    encoder_num_shape=X_encoder_num_train.shape,
                    encoder_img_shape=X_encoder_img_ls_train.shape,
                    encoder_dropout= encoder_dropout,
                    encoder_regularizer = encoder_regularizer,
                    decoder_dropout = decoder_dropout,
                    decoder_regularizer = decoder_regularizer,
                    decoder_num_shape=X_decoder_num_train.shape,
                    decoder_img_shape = X_decoder_img_ls_train.shape,
                    hyper_batch_size=batchsize,
                    hyper_lr_patience=lr_patience,
                    hyper_es_patience=es_patience,
                    hyper_states=states,
                    hyper_precision_treshold = precision_treshold,
                    hyper_shuffle = shuffle,
                    hyper_activation= activation,
                    hyper_adam_beta_1 = adam_beta_1, 
                    hyper_adam_beta_2 = adam_beta_2,
                    time_preproc_min=preproc_time_min,
                    time_model_min=model_time_min
                    )
                
            metrics = dict(
                    val_loss=val_loss,
                    val_precision=val_precision
                )
            
            try:
                save_model(model, params=params, metrics=metrics)
            except:
                import ipdb;ipdb.set_trace()
                print(stylize(f"cloud saving failed for model  {timestamp}", colored.fg("red")))
                pass

            eval = model.evaluate([X_encoder_num_test, X_decoder_num_test, X_encoder_img_ls_test, X_decoder_img_ls_test], y_decoder_test)
            
            eval_params = dict(
                #context = 'test',
                encoder_num_shape=X_encoder_num_test.shape,
                encoder_img_shape=X_encoder_num_test.shape,
                decoder_num_shape=X_decoder_num_test.shape,
                decoder_img_shape = X_decoder_img_ls_test.shape,
                val_set_size = test[['year', 'race_name']].drop_duplicates().values
            )
            
            eval_metrics = dict(
                val_loss = eval[0],
                val_precision = eval[1] 
            )
            
            #save_model(metrics = eval_metrics, params= eval_params)
            
            preds = model.predict([X_encoder_num_test, X_decoder_num_test, X_encoder_img_ls_test, X_decoder_img_ls_test])
            
            if model_type == 'dense_multi':
                preds =  preds[:,:,1]
            
            path = f'../model_bucket/full_model/{timestamp}'
                    
            model.save(path)
            
            path = f'../model_bucket/full_model/{timestamp}'
            
            get_top_riders(preds, test, y_encoder_img_ls_test, path, pred_topn, pred_mask)

            predict_params  = dict(
                    context='test/predict',
                    pred_mask = pred_mask
                )
            
            predict_params.update(eval_params)
                    
            save_model(artifacts=path, params=predict_params, metrics = eval_metrics)



if __name__ == '__main__':
        
    maxlen_num = random.choice([25])
    maxlen_img = maxlen_num
    end = 2025
    start = 2019
    img = True
    binary = 'multi'
    y_encoder = False
    num_cap = 999
    img_cap = 999
    resnet = False
    tensorboard = True
    batch_size = 32
    lr_patience = 4
    lr_monitor = 'val_loss'
    es_patience = 9
    es_monitor = 'val_loss'
    pred_mask = 3
    pred_topn = 40
    model_type = os.environ.get('MODEL_TYPE')
    runs=3
    moving_average = 20
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    
    try:
        flow(
                end = end,
                start = start,
                maxlen_num = maxlen_num,
                maxlen_img = maxlen_img,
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
                pred_mask = pred_mask,
                pred_topn = pred_topn,
                model_type = model_type,
                moving_average_dict= {1.0:moving_average,
                                                2.0:moving_average,
                                                3.0:moving_average,
                                                4.0:moving_average,
                                                5.0:moving_average},
                runs=runs)
        
    except Exception as e:
            print(e)
            import ipdb, traceback, sys
            extype, value, tb = sys.exc_info()
            traceback.print_exc()
            ipdb.post_mortem(tb)
        
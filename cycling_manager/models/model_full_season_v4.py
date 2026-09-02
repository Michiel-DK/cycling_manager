from tensorflow.keras.layers import Dropout, Input, Layer, Reshape, Concatenate, Dense, BatchNormalization, Flatten, LSTM, RepeatVector, Normalization, Reshape, Masking, ConvLSTM1D, Lambda
from tensorflow.keras import Model
from tensorflow.keras import utils
from tensorflow import Tensor
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import RootMeanSquaredError, Recall, Precision
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras import Model
from tensorflow.keras.losses import SparseCategoricalCrossentropy
import numpy as np
import tensorflow as tf
from cycling_manager.metrics import *

from cycling_manager.models.model_utils import *



def combine_model(
    X_encoder_profile_tensor:Tensor,
    X_encoder_finish_tensor:Tensor,
    X_encoder_num_tensor:Tensor,
    X_decoder_profile_tensor:Tensor,
    X_decoder_finish_tensor:Tensor,
    X_decoder_num_tensor:Tensor,
    plot:bool = True
    ):
    
    """
    Combines encoder and decoder into full model
    
    """
    def profile_network_enc(X_profile):
        
        mask = CustomReduce()(X_profile)
        
        convlstm1, state_h_1, state_c_1 = tf.keras.layers.ConvLSTM1D(filters=10, kernel_size=100,strides=20,
                                    data_format='channels_last',
                                    activation="relu", return_sequences=True, return_state=True)(inputs = X_profile, mask=mask)
        
        convlstm2, state_h_2, state_c_2  = tf.keras.layers.ConvLSTM1D(filters=20, kernel_size=10,strides=10,
                                    data_format='channels_last',
                                    activation="relu", return_sequences=True, return_state=True)(inputs = convlstm1)
        flatten1= Reshape((convlstm2.shape[1], convlstm2.shape[2]*convlstm2.shape[3]))(convlstm2)
        custom_dense = CustomDenseReluLayer(units=80, activation='linear')(flatten1, mask=mask)
        
        return custom_dense, state_h_1, state_c_1, state_h_2, state_c_2

    
    def finish_network_enc(X_finish):
            
            mask = CustomReduce()(X_finish)
            convlstm, state_h, state_c = tf.keras.layers.ConvLSTM1D(filters=10, kernel_size=100,strides=75,
                                    data_format='channels_last',
                                    activation="relu", return_sequences=True, return_state=True)(inputs = X_finish, mask = mask)
            flatten1= Reshape((convlstm.shape[1], convlstm.shape[2]*convlstm.shape[3]))(convlstm)
            custom_dense = CustomDenseReluLayer(units=20, activation='linear')(flatten1, mask=mask)
            
            return custom_dense, state_h,state_c
        
    def concat_profile_enc(output_profile, output_finish, output_numerical, type):
            
            masking = Masking(mask_value=-999)(output_numerical)
            
            layer_norm = LayerNormalization()(masking)
            
            if type == 'encoder':
                numerical_profile = layer_norm[:,:,11:]
                numerical_rider = layer_norm[:,:,0:11]
            elif type == 'decoder':
                numerical_profile = layer_norm[:,:, 0:4]
                numerical_rider = layer_norm[:,:, 4:]
            
            concat = tf.keras.layers.Concatenate(axis=-1)([output_profile, output_finish, numerical_profile])
            dense_linear = tf.keras.layers.Dense(100, activation='linear')(concat)
            
            profile_att, weight = tf.keras.layers.MultiHeadAttention(num_heads=6, key_dim=20)(dense_linear, dense_linear, return_attention_scores=True)

            scaled_down_profiles = attention_ff(profile_att, 30, 'enc_num_profile_first', 'linear')
            
            concat_full = tf.keras.layers.Concatenate(axis=-1)([scaled_down_profiles, numerical_rider])

            return concat_full, weight
        
    def concat_lstm_enc(output_concat):
            output_concat, state_h_1, state_c_1 = tf.keras.layers.LSTM(30, activation='relu', return_sequences=True, return_state=True)(output_concat)
            output_concat, state_h_2, state_c_2 = tf.keras.layers.LSTM(20, activation='relu', return_sequences=True, return_state=True)(output_concat)
            
            output_enc = LSTM(20, activation='relu', return_sequences=True)(output_concat)
            output_enc = Dense(10, activation='tanh')(output_enc)
            output_enc = Dense(4, activation='softmax')(output_enc)
            
            return output_enc, state_h_1, state_c_1, state_h_2, state_c_2
        
    def profile_network_dec(X_profile, states1, states2):
            
            mask = CustomReduce()(X_profile)
            
            h1, c1 = states1
            h2, c2 = states2
            
            convlstm1= tf.keras.layers.ConvLSTM1D(filters=10, kernel_size=100,strides=20,
                                        data_format='channels_last',
                                        activation="relu", return_sequences=True, return_state=False)(inputs = X_profile, mask=mask, initial_state = [h1, c1])
            
            convlstm2  = tf.keras.layers.ConvLSTM1D(filters=20, kernel_size=10,strides=10,
                                        data_format='channels_last',
                                        activation="relu", return_sequences=True, return_state=False)(inputs = convlstm1, mask=mask, initial_state = [h2, c2] )
            flatten1= Reshape((convlstm2.shape[1], convlstm2.shape[2]*convlstm2.shape[3]))(convlstm2)
            custom_dense = CustomDenseReluLayer(units=80, activation='linear')(flatten1, mask=mask)
            
            return custom_dense

        
    def finish_network_dec(X_finish, states1):
            
            mask = CustomReduce()(X_finish)
            
            h1, c1 = states1
            
            convlstm = tf.keras.layers.ConvLSTM1D(filters=10, kernel_size=100,strides=75,
                                    data_format='channels_last',
                                    activation="relu", return_sequences=True, return_state=False)(inputs = X_finish, mask = mask, initial_state=[h1, c1])
            
            flatten1 = Reshape((convlstm.shape[1], convlstm.shape[2]*convlstm.shape[3]))(convlstm)
            custom_dense = CustomDenseReluLayer(units=20, activation='linear')(flatten1, mask=mask)
            
            return custom_dense

    def concat_profile_dec(output_profile, output_finish, output_numerical, type):
            
            masking = Masking(mask_value=-999)(output_numerical)
            
            layer_norm = LayerNormalization()(masking)
            
            if type == 'encoder':
                numerical_profile = layer_norm[:,:,11:]
                numerical_rider = layer_norm[:,:,0:11]
            elif type == 'decoder':
                numerical_profile = layer_norm[:,:, 0:4]
                numerical_rider = layer_norm[:,:, 4:]
                
            
            concat = tf.keras.layers.Concatenate(axis=-1)([output_profile, output_finish, numerical_profile])
            dense_linear = tf.keras.layers.Dense(100, activation='linear')(concat)
            
            profile_att, weight = tf.keras.layers.MultiHeadAttention(num_heads=6, key_dim=20)(dense_linear, dense_linear, return_attention_scores=True)

            scaled_down_profiles = attention_ff(profile_att, 30, 'enc_num_profile_first', 'linear')
            
            concat_full = tf.keras.layers.Concatenate(axis=-1)([scaled_down_profiles, numerical_rider])

            return concat_full, weight

    def concat_lstm_dec(output_concat, lstm_states1, lstm_states2):
            
            h1, c1 = lstm_states1
            h2, c2 = lstm_states2
            
            output_concat= tf.keras.layers.LSTM(30, activation='relu', return_sequences=True, return_state=False)(output_concat, initial_state=[h1,c1])
            input_dec = tf.keras.layers.LSTM(20, activation='relu', return_sequences=True, return_state=False)(output_concat, initial_state=[h2,c2])
            input_dec = Dense(10, activation='tanh')(input_dec)
            output_dec = Dense(4, activation='softmax')(input_dec)
            return output_dec 
    
    ### ENCODER SETUP
    X_profile_enc = Input(X_encoder_profile_tensor.shape[1:])
    X_finish_enc = Input(X_encoder_finish_tensor.shape[1:])
    X_numerical_enc =  Input(X_encoder_num_tensor.shape[1:])

    ### ENCODER MODEL
    profile_enc, profile_enc_states1_h, profile_enc_states1_c, profile_enc_states2_h, profile_enc_states2_c = profile_network_enc(X_profile_enc)
    finish_enc, finish_enc_states1_h, finish_enc_states1_c = finish_network_enc(X_finish_enc)
    concat_enc, attention_enc = concat_profile_enc(profile_enc, finish_enc, X_numerical_enc, type='encoder')
    output_enc, enc_lstm_states1_h, enc_lstm_states1_c, enc_lstm_states_2_h,enc_lstm_states_2_c = concat_lstm_enc(concat_enc)

    #DECODER SETUP
    X_profile_dec = Input(X_decoder_profile_tensor.shape[1:])
    X_finish_dec = Input(X_decoder_finish_tensor.shape[1:])
    X_numerical_dec =  Input(X_decoder_num_tensor.shape[1:])

    ## DECODER MODEL
    profile_dec = profile_network_dec(X_profile_dec, (profile_enc_states1_h, profile_enc_states1_c), (profile_enc_states2_h, profile_enc_states2_c))
    finish_dec = finish_network_dec(X_finish_dec, (finish_enc_states1_h, finish_enc_states1_c))
    concat_dec, attention_dec = concat_profile_dec(profile_dec, finish_dec, X_numerical_dec, type='decoder')
    output_dec = concat_lstm_dec(concat_dec, (enc_lstm_states1_h, enc_lstm_states1_c), (enc_lstm_states_2_h,enc_lstm_states_2_c))

    model = tf.keras.Model(inputs=[X_profile_enc, X_finish_enc, X_numerical_enc,\
        X_profile_dec, X_finish_dec, X_numerical_dec], outputs=[output_enc, output_dec])
    
    if plot:
        import os
        path = "multi_input_model.png"
        c = utils.plot_model(model,path, show_shapes=True)
        os.remove(path)
        
    return model, c

def compile_model(model:Model, 
                  initial_learning_rate:float = 0.01, 
                  adam_beta_1:float = 0.99, 
                  adam_beta_2:float = 0.9):
    
    '''model compiler'''
    
    adam = Adam(learning_rate=initial_learning_rate, beta_1 = adam_beta_1, beta_2 = adam_beta_2)
    
    #model.compile(optimizer=adam, loss='mse', metrics=RootMeanSquaredError(), run_eagerly=True)
    model.compile(optimizer=adam, loss=SparseCategoricalCrossentropy(from_logits=False, ignore_class=-999), metrics=[tf.keras.metrics.SparseCategoricalAccuracy()])#[Precision(class_id=1, thresholds=0.2, name='custom_precision'), Recall(class_id=1, thresholds=0.2,name='recall_0.2') ], run_eagerly=True)
    
    return model
    
def train_model(model: Model,
                X_encoder_profile_tensor:Tensor,
                X_encoder_finish_tensor:Tensor,
                X_encoder_num_tensor:Tensor,
                X_decoder_profile_tensor:Tensor,
                X_decoder_finish_tensor:Tensor,
                X_decoder_num_tensor:Tensor,
                y_decoder_tensor:Tensor,
                y_encoder_num_tensor:Tensor,
                batch_size=32,
                es_patience=13,
                es_monitor='decoder_output_loss',
                lr_monitor='decoder_output_loss',
                lr_patience=4,
                validation_split=0.2,
                validation_data=None,
                tensorboard=True,
                shuffle=True,
                timestamp='na'):
    """
    Fit model and return a the tuple (fitted_model, history)
    """
    
    es = EarlyStopping(monitor=es_monitor,
                       patience=es_patience,
                       restore_best_weights=True,
                       verbose=1)
    
    reduce_lr = ReduceLROnPlateau(monitor=lr_monitor, factor=0.5,
                              patience=lr_patience, min_lr=0.0000001)
    
    filepath = f'../tmp/{timestamp}/'
    
    model_checkpoint = ModelCheckpoint(
        filepath= filepath + 'checkpoint/',
        save_weights_only=False,
        monitor=es_monitor,
        mode='min',
        save_best_only=True)
    
    if tensorboard == True:
        log_dir = filepath + "logs/fit/" 
        tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
        
        callbacks_ls = [es, tensorboard_callback, reduce_lr, model_checkpoint]
    
    else:
        callbacks_ls = [es, reduce_lr, model_checkpoint]

    if validation_data:
        import ipdb;ipdb.set_trace()
        history = model.fit([X_encoder_profile_tensor, X_encoder_finish_tensor,
                            X_encoder_num_tensor, X_decoder_profile_tensor, 
                            X_decoder_finish_tensor, X_decoder_num_tensor],
                            [y_encoder_num_tensor, y_decoder_tensor],
                            validation_data=validation_data,
                            epochs=1000,
                            batch_size=batch_size,
                            callbacks=callbacks_ls,
                            shuffle=shuffle,
                            verbose=2)
    else:
        history = model.fit([X_encoder_profile_tensor, X_encoder_finish_tensor,
                            X_encoder_num_tensor, X_decoder_profile_tensor, 
                            X_decoder_finish_tensor, X_decoder_num_tensor],
                            [y_encoder_num_tensor, y_decoder_tensor],
                            validation_split=validation_split,
                            epochs=1000,
                            batch_size=batch_size,
                            callbacks=callbacks_ls,
                            shuffle=shuffle,
                            verbose=2)

    return model, history
from tensorflow.keras.layers import Conv2D, Conv1D, Dropout, Input, Layer, Reshape, Concatenate, Dense, BatchNormalization, Flatten, LSTM, RepeatVector, Normalization, Reshape, Masking, ConvLSTM1D, Lambda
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
    def profile_network(X_profile):
        mask = TimeDistributed(Masking(mask_value=-999.))(X_profile)
        conv1 = Conv2D(filters = 20, kernel_size= (100,2), strides = (20))(mask)
        conv2 = Conv2D(filters = 30, kernel_size= (10,1), strides = (5))(conv1)
        conv3 = Conv2D(filters = 40, kernel_size= (6,1), strides = (3))(conv2)
        conv4 = Conv2D(filters = 50, kernel_size= (3,1), strides = (3))(conv3)
        flatten = TimeDistributed(Flatten())(conv4)
        norm = TimeDistributed(LayerNormalization())(flatten)
        return norm

    
    def finish_network(X_finish):
        mask = TimeDistributed(Masking(mask_value=-999.))(X_finish)
        conv1 = Conv1D(filters = 5, kernel_size= 100, strides = 20)(mask)
        conv2 = Conv1D(filters = 8, kernel_size= 4, strides = 3)(conv1)
        conv3 = Conv1D(filters = 12, kernel_size= 4, strides = 2)(conv2)
        flatten = TimeDistributed(Flatten())(conv3)
        norm = TimeDistributed(LayerNormalization())(flatten)
    
        return norm
        
    def concat_profile(output_profile, output_finish, output_numerical, type):
            
            output_numerical = LayerNormalization()(output_numerical)
                        
            if type == 'encoder':
                numerical_profile = output_numerical[:,:,10:]
                numerical_rider = output_numerical[:,:,0:10]
            elif type == 'decoder':
                numerical_profile = output_numerical[:,:, 0:6]
                numerical_rider = output_numerical[:,:, 6:]
                
            #concat profile
            concat = Concatenate(axis=-1)([output_profile, output_finish, numerical_profile])
            concat = TimeDistributed(Dense(50, activation='tanh', kernel_initializer='he_normal'))(concat)
            concat = TimeDistributed(Dense(50, activation='tanh', kernel_initializer='he_normal'))(concat)
            concat = BatchNormalization()(concat)
                        
            concat_full = Concatenate(axis=-1)([concat, numerical_rider])
            
            if type == 'encoder':
                last_dense = 60
            elif type == 'decoder':
                last_dense = 40
                
            concat = TimeDistributed(Dense(last_dense, activation='tanh', kernel_initializer='he_normal'))(concat)
            concat = TimeDistributed(Dense(last_dense, activation='tanh', kernel_initializer='he_normal'))(concat)
            concat = BatchNormalization()(concat)
            

            return concat_full
        
    def concat_lstm_enc(output_concat):
        
            output_concat = LSTM(40, activation='tanh', return_sequences=True, dropout=0.1)(output_concat)
            output_concat = LSTM(30, activation='tanh', return_sequences=True, dropout=0.1)(output_concat)
            output_lstm_enc = LSTM(30, activation='tanh', return_sequences=False)(output_concat)
            
            return output_lstm_enc

    def concat_lstm_dec(output_lstm_enc, concat_profile):

            #concat_profile = Dense(30, activation='tanh', kernel_initializer='he_normal')(concat_profile)
            
            output_lstm_enc = RepeatVector(X_decoder_profile_tensor.shape[1])(output_lstm_enc)
            
            concat_full = Concatenate(axis=-1)([concat_profile, output_lstm_enc])
            
            output_concat = LSTM(40, activation='tanh', return_sequences=True, dropout=0.1)(concat_full)
            output_concat = LSTM(40, activation='tanh', return_sequences=True, dropout=0.1)(output_concat)
            
            #concat_full = TimeDistributed(Dense(50, activation='tanh', kernel_initializer='he_normal'))(concat_full)
            #concat_full = TimeDistributed(Dense(50, activation='tanh', kernel_initializer='he_normal'))(concat_full)
            #concat_full = BatchNormalization()(concat_full)
            
            concat_full= TimeDistributed(Dense(30, activation='tanh'))(output_concat)
            concat_full= TimeDistributed(Dense(30, activation='tanh'))(concat_full)
            concat_full = BatchNormalization()(concat_full)
            input_dec = Dense(15, activation='tanh')(concat_full)
            output_dec = Dense(4, activation='softmax')(input_dec)
            return output_dec 
    
    ### ENCODER SETUP
    X_profile_enc = Input(X_encoder_profile_tensor.shape[1:])
    X_finish_enc = Input(X_encoder_finish_tensor.shape[1:])
    X_numerical_enc =  Input(X_encoder_num_tensor.shape[1:])

    ### ENCODER MODEL
    profile_enc = profile_network(X_profile_enc)
    finish_enc = finish_network(X_finish_enc)
    
    concat_enc = concat_profile(profile_enc, finish_enc, X_numerical_enc, type='encoder')
    
    output_enc = concat_lstm_enc(concat_enc)

    #DECODER SETUP
    X_profile_dec = Input(X_decoder_profile_tensor.shape[1:])
    X_finish_dec = Input(X_decoder_finish_tensor.shape[1:])
    X_numerical_dec =  Input(X_decoder_num_tensor.shape[1:])

    ## DECODER MODEL
    profile_dec = profile_network(X_profile_dec)
    finish_dec = finish_network(X_finish_dec)
    
    concat_dec = concat_profile(profile_dec, finish_dec, X_numerical_dec, type='decoder')
    
    output_dec = concat_lstm_dec(output_enc, concat_dec)

    model = tf.keras.Model(inputs=[X_profile_enc, X_finish_enc, X_numerical_enc,\
        X_profile_dec, X_finish_dec, X_numerical_dec], outputs=[output_dec])
    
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
    model.compile(optimizer=adam, loss=SparseCategoricalCrossentropy(from_logits=False, ignore_class=-999.), metrics='sparse_categorical_accuracy', run_eagerly=True)#[Precision(class_id=1, thresholds=0.2, name='custom_precision'), Recall(class_id=1, thresholds=0.2,name='recall_0.2') ], run_eagerly=True)
    #[CustomSparseCategoricalAccuracy(class_index=1.)]
    return model
    
def train_model(model: Model,
                X_encoder_profile_tensor:Tensor,
                X_encoder_finish_tensor:Tensor,
                X_encoder_num_tensor:Tensor,
                X_decoder_profile_tensor:Tensor,
                X_decoder_finish_tensor:Tensor,
                X_decoder_num_tensor:Tensor,
                y_decoder_tensor:Tensor,
                batch_size=32,
                es_patience=13,
                es_monitor='decoder_output_loss',
                lr_monitor='decoder_output_loss',
                lr_patience=4,
                validation_split=0.2,
                validation_data=None,
                tensorboard=True,
                shuffle=True,
                timestamp='na',
                #class_weights={}
                ):
    """
    Fit model and return a the tuple (fitted_model, history)
    """
    
    es = EarlyStopping(monitor=es_monitor,
                       patience=es_patience,
                       restore_best_weights=True,
                       verbose=1)
    
    reduce_lr = ReduceLROnPlateau(monitor=lr_monitor, factor=0.5,
                              patience=lr_patience, min_lr=0.00000001)
    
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
      #  import ipdb;ipdb.set_trace()
        history = model.fit([X_encoder_profile_tensor, X_encoder_finish_tensor,
                            X_encoder_num_tensor, X_decoder_profile_tensor, 
                            X_decoder_finish_tensor, X_decoder_num_tensor],
                            y_decoder_tensor,
                            validation_data=validation_data,
                            epochs=1000,
                            batch_size=batch_size,
                            callbacks=callbacks_ls,
                            shuffle=shuffle,
                            verbose=2,
                            #class_weight=class_weights
                            )
    else:
        history = model.fit([X_encoder_profile_tensor, X_encoder_finish_tensor,
                            X_encoder_num_tensor, X_decoder_profile_tensor, 
                            X_decoder_finish_tensor, X_decoder_num_tensor],
                            y_decoder_tensor,
                            validation_split=validation_split,
                            epochs=1000,
                            batch_size=batch_size,
                            callbacks=callbacks_ls,
                            shuffle=shuffle,
                            verbose=2,
                            #class_weight=class_weights
                            )

    return model, history
from tensorflow.keras.layers import Input, TimeDistributed, Conv1D, Concatenate, Dense, BatchNormalization, Flatten, LSTM, RepeatVector, Normalization, Reshape
from tensorflow.keras import Model
from tensorflow.keras import utils
from tensorflow import Tensor
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import RootMeanSquaredError, Recall, Precision
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras import Model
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
    def fetch_normalizer(X):
        
        '''
        fetch trained normalizer for numerical features:
        
        - X = X_train
        '''

        normalizer = Normalization()
        
        normalizer.adapt(X)
        
        return normalizer

    def encoder_model(encoder_profile, encoder_finish, encoder_numerical, normalizer):
    #def encoder_model(encoder_profile, encoder_finish, encoder_numerical, normalizer, y_encoder_num):
        
        """
        Encoder model:
        - conv1d profile/finish
        - attention profile/finish
        """
        
        ####
        # CONV BLOCK
        ####
                
        profile = TimeDistributed(Conv1D(40, 100, strides=100, padding='same', name='profile_conv1d_enc1'))(encoder_profile)
        profile = TimeDistributed(Conv1D(40, 10, strides=10, padding='same', name='profile_conv1d_enc2'))(profile)
        profile = TimeDistributed(Conv1D(40, 1, strides=5, padding='same', name='profile_conv1d_enc3'))(profile)

        finish = TimeDistributed(Conv1D(40, 50, strides=30, padding='same', name='finish_conv1d_enc1'))(encoder_finish)
        finish = TimeDistributed(Conv1D(20, 10, strides=5, padding='same', name='finish_conv1d_enc2'))(finish)
        finish = TimeDistributed(Conv1D(20, 10, strides=3, padding='same', name='finish_conv1d_enc2'))(finish)


        ####
        # SELF ATTENTION BLOCK
        ####
        profile_attention = attention_time_distributed(target=profile, source=profile, num_heads=4, key_dim=4, attention_axes=(2,3))
        profile_ff = attention_ff(profile_attention, 40, 'profile_ff_enc', 'relu')

        finish_attention = attention_time_distributed(target=finish, source=finish, num_heads=4, key_dim=4, attention_axes=(2,3))
        finish_ff = attention_ff(finish_attention, 20, 'finish_ff_enc', 'relu')

        ####
        # SQUEEZE
        ####
        finish_sq = tf.squeeze(finish_ff, axis=2)
        profile_sq = tf.squeeze(profile_ff, axis=2)

        ###
        # NUMERICAL
        ###
        encoder_numerical = TimeDistributed(normalizer, name='normalizer_num_enc')(encoder_numerical)

        #split numerical tensor into rider/profile
        encoder_num_profile = encoder_numerical[:,:,11:]
        encoder_num_rider = encoder_numerical[:,:,0:11]
        
        #add performance to numerical 
        encoder_num_rider = Concatenate(axis=-1, name='race_enc_concat_rider_y')([encoder_num_rider])
        
        encoder_num_rider = attention_ff(encoder_num_rider, 10, 'enc_num_rider_first', 'relu')
        encoder_num_profile = attention_ff(encoder_num_profile, 5, 'enc_num_profile_first', 'relu')


        ###
        # CONCAT + CROSS
        ###
        concat_profile = Concatenate(axis=-1, name='race_enc_concat')([encoder_num_profile, finish_sq, profile_sq])
        concat_profile = TimeDistributed(Dense(units=60, activation='relu', kernel_initializer='he_normal', name='race_enc_concat_d'))(concat_profile)
        cross = attention_time_distributed(concat_profile, concat_profile, 4, 4, (2))
        cross = attention_ff(cross, 30, 'race_enc_concat_ff', 'relu')

        ###
        # LSTM - 'skip'
        ###
        concat_full = Concatenate(axis=-1, name='all_enc_concat')([cross, encoder_num_rider])
        concat_full = LSTM(units=40, return_sequences=True, activation='relu', dropout=0.1, kernel_initializer='he_normal', name='race_enc_concat_lstm')(concat_full)
        full_lstm = LSTM(units=40, return_sequences=True, activation='relu', dropout=0.1, kernel_initializer='he_normal', name='all_enc_lstm1')(concat_full)
        output_encoder = LSTM(units=10, return_sequences=True, activation='relu', dropout=0.1, kernel_initializer='he_normal', name='encoder_output_lstm')(full_lstm)
        output_encoder = Dense(units=5, activation='relu', name='encoder_output_dense1')(output_encoder)
        output_encoder = Dense(units=4, activation='softmax', name='encoder_output_dense2')(output_encoder)
        
        input_decoder =  LSTM(units=40, return_sequences=False, activation='relu', dropout=0.1, kernel_initializer='he_normal', name='encoder_to_decoder')(full_lstm)
        
        return output_encoder, input_decoder
        #return input_decoder

    def decoder_model(encoder_output, decoder_profile, decoder_finish, decoder_numerical, normalizer):
        
        """create decoder model"""
        
        # decoder_profile = TimeDistributed(Reshape((1567,1)))(decoder_profile)
        # decoder_finish = TimeDistributed(Reshape((372,1)))(decoder_finish)

        ####
        # CONV BLOCK
        ####
        profile = TimeDistributed(Conv1D(40, 100, strides=100, padding='same', name='profile_conv1d_dec1'))(decoder_profile)
        profile = TimeDistributed(Conv1D(40, 10, strides=5, padding='same', name='profile_conv1d_dec2'))(profile)
        profile = TimeDistributed(Conv1D(40, 1, strides=5, padding='same', name='profile_conv1d_enc3'))(profile)


        finish = TimeDistributed(Conv1D(40, 50, strides=30, padding='same', name='finish_conv1d_dec1'))(decoder_finish)
        finish = TimeDistributed(Conv1D(20, 10, strides=5, padding='same', name='finish_conv1d_dec2'))(finish)
        finish = TimeDistributed(Conv1D(20, 10, strides=3, padding='same', name='finish_conv1d_enc2'))(finish)


        ####
        # SELF ATTENTION BLOCK
        ####
        profile_attention = attention_time_distributed(target=profile, source=profile, num_heads=4, key_dim=4, attention_axes=(2,3))
        profile_ff = attention_ff(profile_attention, 40, 'profile_ff_dec', 'relu')

        finish_attention = attention_time_distributed(target=finish, source=finish, num_heads=4, key_dim=4, attention_axes=(2,3))
        finish_ff = attention_ff(finish_attention, 20, 'profile_ff_dec', 'relu')

        ###
        # SQUEEZE
        ###
        #squeeze for cross attention with numerical
        finish_sq = tf.squeeze(finish_ff, axis=2)
        profile_sq = tf.squeeze(profile_ff, axis=2)
        finish_sq, profile_sq

        ####
        # Normalization numerical
        ####

        decoder_numerical = TimeDistributed(normalizer)(decoder_numerical)

        decoder_num_rider = decoder_numerical[:,:, 0:4]
        decoder_num_profile = decoder_numerical[:,:, 4:]


        ###
        # CONCAT + CROSS
        ###
        concat_profile = Concatenate(axis=-1, name='race_dec_concat')([decoder_num_profile, finish_sq, profile_sq])
        concat_full = TimeDistributed(Dense(units=60, activation='relu', kernel_initializer='he_normal', name='race_dec_concat_d'))(concat_profile)
        cross = attention_time_distributed(concat_full, concat_full, 4, 4, (2))
        cross = attention_ff(cross, 30, 'race_dec_concat_ff', 'relu')


        ###
        # REPEAT VECTOR ENCODER
        ###
        encoder_output = RepeatVector(decoder_profile.shape[1])(encoder_output)

        ####
        # CROSS ATTENTION history - tour
        ####
        cross = Concatenate(axis=-1, name='race_dec_concat_pre_att')([encoder_output, cross])
        #cross = TimeDistributed(Dense(units=70, activation='relu', kernel_initializer='he_normal', name='race_dec_concat_pre_att_d1'))(cross)
        cross = attention_time_distributed(cross, cross, 4, 4, (2))
        cross = attention_ff(cross, 40, 'cross_enc_dec', 'relu')

        ###
        # PRED LAYER TOUR
        ###
        concat_full = TimeDistributed(Dense(units=20, activation='relu', kernel_initializer='he_normal', name='all_dec_dense1'))(cross)
        concat_full = TimeDistributed(Dense(units=10, activation='relu', kernel_initializer='he_normal', name='all_dec_dense2'))(concat_full)
        output_decoder = TimeDistributed(Dense(units=4, activation='softmax', kernel_initializer='he_normal', name='decoder_output'))(concat_full)

        return output_decoder
    
    #setup inputs
    encoder_profile = Input(shape=X_encoder_profile_tensor.shape[1:], ragged = True)
    encoder_finish = Input(shape=X_encoder_finish_tensor.shape[1:], ragged = True)
    encoder_numerical = Input(shape=X_encoder_num_tensor.shape[1:], ragged = True)

    decoder_profile = Input(shape=X_decoder_profile_tensor.shape[1:], ragged = True)
    decoder_finish = Input(shape=X_decoder_finish_tensor.shape[1:], ragged = True)
    decoder_numerical = Input(shape=X_decoder_num_tensor.shape[1:], ragged = True)    
    
    normalizer_encoder = fetch_normalizer(X_encoder_num_tensor)
    normalizer_decoder = fetch_normalizer(X_decoder_num_tensor)

    ##output_encoder, input_decoder = encoder_model(encoder_profile, encoder_finish,encoder_numerical, normalizer_encoder)
    output_encoder, input_decoder = encoder_model(encoder_profile, encoder_finish,encoder_numerical, normalizer_encoder)
    output_decoder = decoder_model(input_decoder, decoder_profile, decoder_finish, decoder_numerical, normalizer_decoder )
    
    ##model = Model([encoder_profile, encoder_finish, encoder_numerical, decoder_profile, decoder_finish, decoder_numerical], [output_encoder, output_decoder])
    model = Model([encoder_profile, encoder_finish, encoder_numerical, decoder_profile, decoder_finish, decoder_numerical], [output_encoder, output_decoder])
    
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
    model.compile(optimizer=adam, loss='sparse_categorical_crossentropy', metrics=[Precision(class_id=1, thresholds=0.2, name='custom_precision'), Recall(class_id=1, thresholds=0.2,name='recall_0.2') ], run_eagerly=True)
    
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
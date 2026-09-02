from tensorflow.keras.layers import Input, TimeDistributed, Conv1D, Concatenate, Dense, BatchNormalization, Flatten, LSTM, RepeatVector, Normalization, Reshape
from tensorflow.keras import Model
from tensorflow.keras import utils
from tensorflow import Tensor
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import RootMeanSquaredError
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras import Model
import numpy as np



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
        
        """create encoder model"""
        
        # encoder_profile = TimeDistributed(Reshape((1567,1)))(encoder_profile)
        # encoder_finish = TimeDistributed(Reshape((372,1)))(encoder_finish)
        
        #profile_architecture
        profile = TimeDistributed(Conv1D(40, 100, strides=100, padding='same', name='profile_conv1d_enc1'))(encoder_profile)
        profile = TimeDistributed(Conv1D(40, 10, strides=5, padding='same', name='profile_conv1d_enc1'))(profile)
        
        
        #finish architecture
        finish = TimeDistributed(Conv1D(40, 50, strides=5, padding='same', name='finish_conv1d_enc1'))(encoder_finish)
        finish = TimeDistributed(Conv1D(20, 10, strides=5, padding='same', name='finish_conv1d_enc1'))(finish)
        
        #concat
        concat_image = Concatenate(axis=-1, name='concat_imgs_enc1')([profile, finish])
        concat_image = TimeDistributed(Dense(40, activation='relu', name='concat_imgs_enc2'))(concat_image)
        concat_image = TimeDistributed(BatchNormalization())(concat_image)
        concat_image = TimeDistributed(Dense(20, activation='relu', name='concat_imgs_enc3'))(concat_image)
        concat_image = TimeDistributed(BatchNormalization())(concat_image)
        concat_image = TimeDistributed(Flatten(), name='concat_imgs_enc_flatten')(concat_image)

        
        #normalize numerical features
        encoder_numerical = TimeDistributed(normalizer, name='normalizer_num_enc')(encoder_numerical)

        #lstm architecture
        concat_full = Concatenate(axis=-1, name='all_enc_concat')([concat_image, encoder_numerical])
        concat_full = LSTM(units=40, return_sequences=True, activation='tanh', dropout=0.1, kernel_initializer='he_normal', name='all_enc_lstm1')(concat_full)
        output_encoder = LSTM(units=10, return_sequences=True, activation='tanh', dropout=0.1, kernel_initializer='he_normal', name='all_enc_lstm2')(concat_full)
        output_encoder = Dense(units=1, activation='linear', name='encoder_output')(output_encoder)
        input_decoder =  LSTM(units=20, return_sequences=False, activation='tanh', dropout=0.1, kernel_initializer='he_normal', name='encoder_to_decoder')(concat_full)
        
        return output_encoder, input_decoder

    def decoder_model(encoder_output, decoder_profile, decoder_finish, decoder_numerical, normalizer):
        
        """create decoder model"""
        
        # decoder_profile = TimeDistributed(Reshape((1567,1)))(decoder_profile)
        # decoder_finish = TimeDistributed(Reshape((372,1)))(decoder_finish)
        
        #profile_architecture
        profile = TimeDistributed(Conv1D(40, 100, strides=100, padding='same', name='profile_conv1d_dec1'))(decoder_profile)
        profile = TimeDistributed(Conv1D(40, 10, strides=5, padding='same', name='profile_conv1d_dec2'))(profile)
        
        
        #finish architecture
        finish = TimeDistributed(Conv1D(40, 50, strides=5, padding='same', name='finish_conv1d_dec1'))(decoder_finish)
        finish = TimeDistributed(Conv1D(20, 10, strides=5, padding='same', name='finish_conv1d_dec2'))(finish)
        
        #concat
        concat_image = Concatenate(axis=-1, name='concat_imgs_dec1')([profile, finish])
        concat_image = TimeDistributed(Dense(40, activation='relu', name='concat_imgs_dec2'))(concat_image)
        concat_image = TimeDistributed(BatchNormalization())(concat_image)
        concat_image = TimeDistributed(Dense(20, activation='relu', name='concat_imgs_dec3'))(concat_image)
        concat_image = TimeDistributed(BatchNormalization())(concat_image)
        concat_image = TimeDistributed(Flatten(), name='concat_imgs_dec_flatten')(concat_image)
        
        #repeat vector for encoder_output
        
        encoder_output = RepeatVector(decoder_profile.shape[1])(encoder_output)
        
        #normalize numerical features
        decoder_numerical = TimeDistributed(normalizer)(decoder_numerical)
        
        #lstm architecture
        concat_full = TimeDistributed(Concatenate(axis=-1, name='all_dec_concat'))([concat_image, decoder_numerical, encoder_output])
        concat_full = TimeDistributed(Dense(units=40, activation='tanh', kernel_initializer='he_normal', name='all_dec_dense1'))(concat_full)
        concat_full = TimeDistributed(Dense(units=20, activation='tanh', kernel_initializer='he_normal', name='all_dec_dense2'))(concat_full)
        #concat_full = Flatten(name='flatten_for_regression')(concat_full)
        #concat_full = Dense(units=20, activation='tanh', kernel_initializer='he_normal')(concat_full)
        #concat_full = Dense(units=10, activation='tanh', kernel_initializer='he_normal')(concat_full)
        output_decoder = TimeDistributed(Dense(units=1, activation='linear', kernel_initializer='he_normal', name='decoder_output'))(concat_full)
        
        return output_decoder
    
    #setup inputs
    encoder_profile = Input(shape=X_encoder_profile_tensor.shape[1:], ragged = True)
    encoder_finish = Input(shape=X_encoder_finish_tensor.shape[1:], ragged = True)
    encoder_numerical = Input(shape=X_encoder_num_tensor.shape[1:], ragged = True)

    decoder_profile = Input(shape=X_decoder_profile_tensor.shape[1:], ragged = True)
    decoder_finish = Input(shape=X_decoder_finish_tensor.shape[1:], ragged = True)
    decoder_numerical = Input(shape=X_decoder_num_tensor.shape[1:], ragged = True)
    # import ipdb;ipdb.set_trace()
    # encoder_profile = Input(shape=(None, 1, 1567), ragged = True)
    # encoder_finish = Input(shape=(None, 1, 372), ragged = True)
    # encoder_numerical = Input(shape=(None, 16), ragged = True)

    # decoder_profile = Input(shape=(None, 1, 1567), ragged = True)
    # decoder_finish = Input(shape=(None, 1, 372), ragged = True)
    # decoder_numerical = Input(shape=(None, 16), ragged = True)
    
    
    normalizer_encoder = fetch_normalizer(X_encoder_num_tensor)
    normalizer_decoder = fetch_normalizer(X_decoder_num_tensor)

    output_encoder, input_decoder = encoder_model(encoder_profile, encoder_finish,encoder_numerical, normalizer_encoder )
    output_decoder = decoder_model(input_decoder, decoder_profile, decoder_finish, decoder_numerical, normalizer_decoder )
    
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
    
    model.compile(optimizer=adam, loss='mse', metrics=RootMeanSquaredError(), run_eagerly=True)
    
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
                       verbose=0)
    
    reduce_lr = ReduceLROnPlateau(monitor=lr_monitor, factor=0.2,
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
                            verbose=1)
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
                            verbose=1)

    return model, history
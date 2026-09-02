from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, Input, Masking, LayerNormalization, RepeatVector, Concatenate, Normalization, BatchNormalization, LeakyReLU, Dropout, Flatten, Conv1D, MaxPooling1D, Conv2D,MaxPooling2D
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from tensorflow.keras.optimizers import RMSprop, Adam
from tensorflow.keras.activations import elu, gelu, relu
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras.metrics import TopKCategoricalAccuracy, Precision, AUC, RootMeanSquaredError, Recall
from tensorflow.keras import Model
from tensorflow.keras.losses import CategoricalCrossentropy, BinaryCrossentropy, SparseCategoricalCrossentropy
from tensorflow.keras.models import load_model
from tensorflow.keras.initializers import GlorotNormal, VarianceScaling

from cycling_manager.metrics import CustomPrecision

import tensorflow as tf
from keras.regularizers import l2, l1
from datetime import datetime
import numpy as np

from cycling_manager.utils import abs_KL_div

def combine_model(X_encoder, X_decoder, img_encoder, img_decoder,initial_bias, encoder_dropout, encoder_regularizer,\
    decoder_dropout, decoder_regularizer, states, activation, model_type):
    
    '''main function to create architecture'''
    
    def fetch_pretrained_model(train=False, path=None):
        
        '''
        fetch pretrained encoder model:
        
        - train = True/False to specify trainable encoder
        - path = path to pretrained model
        '''
        
        if path is None:
            path = '../models/auto_encoder/full_img2023-02-15 16:46:45.637334'
        
        autoencoder_model = load_model(path)
        
        #extract only encoder part from autoencoder
        encoder = Model(autoencoder_model.input, autoencoder_model.layers[1].output)
        
        encoder.trainable=train
        
        return encoder

    def fetch_normalizer(X):
        
        '''
        fetch trained normalizer for numerical features:
        
        - X = X_train
        '''
        
        normalizer = Normalization()
        
        normalizer.adapt(X)
        
        return normalizer


    def encoder(encoder_features, encoder_img_features, activation, model_type):
        
        '''create encoder for images and numerical features'''
        
        #encoder = fetch_pretrained_model(train=False)
        
        #img = TimeDistributed(encoder)(encoder_img_features)
        #import ipdb; ipdb.set_trace()
        # 
        if model_type == 'cnn_binary':
            img = TimeDistributed(Conv1D(40, 100, strides=25, padding='same'))(encoder_img_features)
            img = TimeDistributed(Conv1D(20, 10, strides=5, padding='same'))(img)
            img = TimeDistributed(Flatten())((img))
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = TimeDistributed(Dense(30, activation = activation, kernel_initializer=GlorotNormal()))(img)
            
        elif model_type == 'dense_binary' or model_type == 'dense_multi':
            img = TimeDistributed(Flatten())((encoder_img_features))
            img = TimeDistributed(Masking(mask_value = -1000.))(img)
            img = TimeDistributed(Dense(1000, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(1000, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(30, activation = activation, kernel_initializer=GlorotNormal()))(img)
        
        elif model_type=='1d_cnn_multi':
            
            img = TimeDistributed(Conv2D(20, kernel_size=(2,8), strides=4, padding='valid'))(encoder_img_features)
            img = TimeDistributed(MaxPooling2D(pool_size=(1,2), strides=2))(img)
            img = TimeDistributed(Conv1D(40, kernel_size=4, strides=2, padding='valid'))(img)
            img = TimeDistributed(MaxPooling2D(pool_size=(1,2), strides=2))(img)
            img = TimeDistributed(Conv1D(60, kernel_size=4, strides=2, padding='valid'))(img)
            img = TimeDistributed(MaxPooling2D(pool_size=(1,8), strides=4))(img)
            img = TimeDistributed(Flatten())(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(60, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(20, activation = activation, kernel_initializer=GlorotNormal()))(img)
            
            
       # elif model_type == model_type=='dense_multi'

        
        normalizer_encoder = fetch_normalizer(X_encoder)
        
        initializer = GlorotNormal()
                    
        normalized_features = TimeDistributed(normalizer_encoder)(encoder_features)
        normalized_features = TimeDistributed(Dense(50, activation = activation, kernel_initializer=GlorotNormal()))(normalized_features)
        
        concat = Concatenate(axis=-1)([img, normalized_features])
        
        #el = elu(alpha=1.0)
        
        x = Masking(mask_value = -1000.)(concat)
        
        x = LSTM(units=40, return_sequences=True, activation='tanh', dropout=encoder_dropout, kernel_initializer='he_normal')(x)
        
        x = LSTM(units=30, return_sequences=True, activation='tanh', dropout=encoder_dropout, kernel_initializer='he_normal')(x)
        
        if states == False:
       # x = BatchNormalization()(x)
            x = LSTM(units=15, return_sequences=False, activation='tanh', dropout=encoder_dropout, kernel_initializer='he_normal')(x)
        else:
            lstm1, state_h, state_c = LSTM(units=15, return_sequences=False, return_state=True, activation='tanh', dropout=encoder_dropout, kernel_initializer='he_normal')(x)
            x = Concatenate(axis=-1)([lstm1, state_c])
        #x = BatchNormalization()(x)
        x = BatchNormalization()(x)
        x = Dense(30, activation = activation, kernel_initializer='he_normal', use_bias=True, kernel_regularizer=l1(encoder_regularizer))(x)
        x = BatchNormalization()(x)
        x = Dense(30, activation = activation, kernel_initializer='he_normal', use_bias=True, kernel_regularizer=l1(encoder_regularizer))(x)
        y = RepeatVector(21)(x)
        return y
    
    def decoder(decoder_features, encoder_outputs, decoder_image_features, initial_bias, activation, model_type):
    
        if model_type == 'cnn_binary':
            img = TimeDistributed(Conv1D(40, 100, strides=25, padding='same'))(decoder_image_features)
            img = TimeDistributed(Conv1D(20, 10, strides=5, padding='same'))(img)
            img = TimeDistributed(Flatten())((img))
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = TimeDistributed(Dense(30, activation = activation, kernel_initializer=GlorotNormal()))(img)
            
        elif model_type == 'dense_binary' or model_type == 'dense_multi':
            img = TimeDistributed(Flatten())((decoder_image_features))
            img = TimeDistributed(Masking(mask_value = -1000.))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(1000, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(1000, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(100, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(30, activation = activation, kernel_initializer=GlorotNormal()))(img)

        elif model_type=='1d_cnn_multi':
            
            img = TimeDistributed(Conv2D(20, kernel_size=(2,8), strides=4, padding='valid'))(decoder_image_features)
            img = TimeDistributed(MaxPooling2D(pool_size=(1,2), strides=2))(img)
            img = TimeDistributed(Conv1D(40, kernel_size=4, strides=2, padding='valid'))(img)
            img = TimeDistributed(MaxPooling2D(pool_size=(1,2), strides=2))(img)
            img = TimeDistributed(Conv1D(60, kernel_size=4, strides=2, padding='valid'))(img)
            img = TimeDistributed(MaxPooling2D(pool_size=(1,8), strides=4))(img)
            img =TimeDistributed(Flatten())(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(60, activation = activation, kernel_initializer=GlorotNormal()))(img)
            img = BatchNormalization()(img)
            img = TimeDistributed(Dense(20, activation = activation, kernel_initializer=GlorotNormal()))(img)
        
        normalizer_decoder = fetch_normalizer(X_decoder)
                    
        normalized_features = TimeDistributed(normalizer_decoder)(decoder_features)
        normalized_features = TimeDistributed(Dense(30, activation = activation, kernel_initializer=GlorotNormal()))(normalized_features)
        
        x = Concatenate(axis=-1)([normalized_features, encoder_outputs, img])
        x = BatchNormalization()(x)
        x = TimeDistributed(Dense(units=40, activation=activation, kernel_initializer='he_normal', use_bias=True, kernel_regularizer=l1(decoder_regularizer)))(x)
        x = BatchNormalization()(x)
        x = TimeDistributed(Dropout(decoder_dropout))(x)
        x = TimeDistributed(Dense(units=20, activation=activation, kernel_initializer='he_normal', use_bias=True, kernel_regularizer=l1(decoder_regularizer)))(x)
        x = BatchNormalization()(x)
        x = TimeDistributed(Dropout(decoder_dropout))(x)
        x = TimeDistributed(Dense(10, activation='tanh', kernel_initializer=VarianceScaling()))(x)
        if model_type == 'dense_binary' or model_type == 'cnn_binary':
            y = TimeDistributed(Dense(units=1, activation='sigmoid', bias_initializer=initial_bias))(x)
        elif model_type == '1d_cnn_multi' or model_type == 'dense_multi':
            y = TimeDistributed(Dense(units=4, activation='softmax', bias_initializer=initial_bias))(x)
            
        return y
    

    encoder_features = Input(shape=X_encoder.shape[1:])
    decoder_features = Input(shape=X_decoder.shape[1:])
    
    encoder_img_features = Input(shape=img_encoder.shape[1:])
    decoder_img_features = Input(shape=img_decoder.shape[1:])
        
    #set encoder
    encoder_outputs = encoder(encoder_features, encoder_img_features, activation, model_type)
    
    #set dedocer
    decoder_outputs = decoder(decoder_features, encoder_outputs, decoder_img_features, initial_bias, activation, model_type)
        
    #set model
    model = Model([encoder_features, decoder_features, encoder_img_features, decoder_img_features], decoder_outputs)
    
    return model


def compile_model(model, precision_treshold, adam_beta_1, adam_beta_2, model_type):
    
    '''model compiler'''
    
    initial_learning_rate = 0.001
    
    steps_per_epoch = 30

    #lr_schedule = ExponentialDecay(initial_learning_rate, decay_steps=3*steps_per_epoch, decay_rate=0.5)#, staircase=True)

    adam = Adam(learning_rate=initial_learning_rate, beta_1 = adam_beta_1, beta_2 = adam_beta_2)
    
    class_index = 1
    
    #model.compile(optimizer=adam, loss='mse', metrics=RootMeanSquaredError(), run_eagerly=True)
    if model_type == 'cnn_binary' or model_type == 'dense_binary':
        model.compile(optimizer=adam, loss='binary_crossentropy', metrics=Precision(thresholds=precision_treshold), run_eagerly=True)
    elif model_type == model_type == '1d_cnn_multi' or model_type == 'dense_multi':
        # BENCHMARK corrected variant: ignore_class -9999 matches the -9999 padding (was -1000 = the mask bug)
        model.compile(optimizer=adam, loss=SparseCategoricalCrossentropy(from_logits=False, ignore_class=-9999), metrics=[CustomPrecision(class_index), 'categorical_accuracy'], run_eagerly=True)
    
    
    print(model.summary)
    
    #print(Fore.YELLOW + f"\Compile model..." + Style.RESET_ALL)

    return model

def train_model(model: Model,
                x_encoder: np.ndarray,
                x_decoder: np.ndarray,
                x_encoder_img,
                x_decoder_img,
                y: np.ndarray,
                batch_size=32,
                es_patience=6,
                es_monitor='val_loss',
                lr_monitor='val_precision',
                lr_patience=3,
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
    
    reduce_lr = ReduceLROnPlateau(monitor=lr_monitor, factor=0.5,
                              patience=lr_patience, min_lr=0.0000001)
    
    filepath = f'../tmp/{timestamp}/'
    
    model_checkpoint = ModelCheckpoint(
        filepath= filepath + 'checkpoint/',
        save_weights_only=False,
        monitor='val_loss',
        mode='min',
        save_best_only=True)
    
    if tensorboard == True:
        log_dir = filepath + "logs/fit/" 
        tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
        
        callbacks_ls = [es, tensorboard_callback, reduce_lr, model_checkpoint]
    
    else:
        callbacks_ls = [es, reduce_lr, model_checkpoint]


    history = model.fit([x_encoder, x_decoder, x_encoder_img, x_decoder_img],
                        y,
                        #validation_split=validation_split,
                        validation_data=validation_data,
                        epochs=150,
                        batch_size=batch_size,
                        callbacks=callbacks_ls,
                        shuffle=shuffle,
                        verbose=2)


    return model, history
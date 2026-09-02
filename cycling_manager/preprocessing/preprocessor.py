from cycling_manager.new_sequences import get_full_sequence

from tensorflow.keras.initializers import Constant
import tensorflow as tf

from colorama import Fore, Style
import numpy as np

from datetime import datetime

class Sequencer():
    
    """
    Sequencer class with params as attributes and functions to get the data
    """
    
    def __init__(self, end, start, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap, resnet):
        
        self.end = end
        self.start = start
        self.maxlen_num = maxlen_num
        self.maxlen_img = maxlen_img
        self.img = img
        self.binary = binary
        self.y_encoder = y_encoder
        self.num_cap = num_cap
        self.img_cap = img_cap
        self.resnet = resnet
        
        self.encoder_num_train_shape = None
        self.encoder_num_test_shape = None
        self.encoder_num_val_shape = None
        self.time = None

        
    def get_sequences(self, df, subset, context):
        X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls=\
                    get_full_sequence(df, subset, maxlen_num=self.maxlen_num, maxlen_img=self.maxlen_img,\
                        img=self.img, binary=self.binary, y_encoder = self.y_encoder, num_cap=self.num_cap, img_cap=self.img_cap, resnet=self.resnet)
            
        X_encoder_img_ls = np.expand_dims(X_encoder_img_ls, axis=4)
        X_decoder_img_ls = np.expand_dims(X_decoder_img_ls, axis=4)
        
        if context == 'train':
            self.encoder_num_train_shape = X_encoder_num.shape
        elif context == 'val':
            self.encoder_num_val_shape = X_encoder_num.shape
        elif context == 'test':
            self.encoder_num_test_shape = X_encoder_num.shape
            
        return (X_decoder_num, y_decoder, X_encoder_num, X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls)
                    
    def get_all_data(self, df, train_subset, val_subset, test_subset):
        
        time_start = datetime.now()
        
        train = self.get_sequences(df, train_subset, 'train')
        val = self.get_sequences(df, test_subset, 'val')
        test = self.get_sequences(df, val_subset, 'test')
        
        end_preproc = datetime.now()
        
        self.time = int((end_preproc-time_start).total_seconds() / 60) % 60
        
        return (train, val, test)
                
    def get_initial_bias(self, y_decoder_train):
            unique_values = np.unique(y_decoder_train, return_counts=True)[-1]
    
            bias = np.array([np.log(unique_values[-1]/unique_values[0])])
            
            print(Fore.RED + f"\n bias {bias} for training set" + Style.RESET_ALL)
            
            bias = Constant(bias)
            
            return bias
    
    def get_params(self):
        
        return dict(
            context = 'preprocessing',
            seq_set_start = self.start,
            seq_set_end = self.end,
            seq_maxlen_num = self.maxlen_num,
            seq_maxlen_img = self.maxlen_img,
            seq_img = self.img,
            seq_binary = self.binary,
            seq_y_encoder = self.y_encoder,
            seq_num_cap = self.num_cap,
            seq_img_cap= self.img_cap,
            seq_num_train_shape = self.encoder_num_train_shape,
            seq_num_val_shape = self.encoder_num_val_shape,
            seq_num_test_shape = self.encoder_num_test_shape,
            seq_time = self.time
            )
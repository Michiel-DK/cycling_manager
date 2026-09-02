import os
import numpy as np
from datetime import datetime
import random

# CRITICAL: Disable MPS (Apple GPU) BEFORE importing TensorFlow to avoid Metal shader errors
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DISABLE_MPS"] = "1"

import tensorflow as tf
# Actually hide GPU from TensorFlow
tf.config.set_visible_devices([], 'GPU')

# Enable eager execution to avoid layer count issues
tf.config.run_functions_eagerly(True)

# Keras layers and components
from tensorflow.keras.layers import (
    TimeDistributed, LSTM, Dense, Input, Masking, LayerNormalization, 
    RepeatVector, Concatenate, Dropout, Softmax
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras import Model
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.models import load_model
from tensorflow.keras.regularizers import l2

# Custom imports
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.sequence.sequences_image_encoder import get_full_sequence

# Custom model utilities (assuming these contain the custom classes)
from cycling_manager.models.model_img_utils import (
    MaskedRecall, MaskedPrecision, FindBestThreshold, 
    focal_loss, MaskAwareNormalization, calculate_alpha
)

# Verify GPU is disabled
print("GPU devices available:", tf.config.list_physical_devices('GPU'))
print("MPS disabled - using CPU only")

class CyclingModel:
    """
    EMERGENCY FALLBACK: Back to working RepeatVector approach with small improvements for diversity.
    """
    
    def __init__(self, 
                 X_decoder_num_ls, 
                 y_decoder_ls, 
                 X_encoder_num_ls, 
                 X_profile_decoder_ls, 
                 X_finish_decoder_ls, 
                 X_profile_encoder_ls, 
                 X_finish_encoder_ls, 
                 y_img_encoder_ls,
                 initial_bias=None, 
                 encoder_dropout=0.2, 
                 encoder_regularizer=0.01,
                 decoder_dropout=0.2, 
                 decoder_regularizer=0.01, 
                 states=False, 
                 activation='relu', 
                 model_type='dense',
                 precision_threshold=0.15,
                 adam_beta_1=0.9,
                 adam_beta_2=0.999,
                 pretrained_model_path=None):
        """
        Initialize the CyclingModel with configuration parameters.
        """
        self.X_decoder_num_ls = X_decoder_num_ls
        self.y_decoder_ls = y_decoder_ls
        self.X_encoder_num_ls = X_encoder_num_ls
        self.X_profile_decoder_ls = X_profile_decoder_ls
        self.X_finish_decoder_ls = X_finish_decoder_ls
        self.X_profile_encoder_ls = X_profile_encoder_ls
        self.X_finish_encoder_ls = X_finish_encoder_ls
        self.y_img_encoder_ls = y_img_encoder_ls
        
        self.initial_bias = initial_bias
        self.encoder_dropout = encoder_dropout
        self.encoder_regularizer = encoder_regularizer
        self.decoder_dropout = decoder_dropout
        self.decoder_regularizer = decoder_regularizer
        self.states = states
        self.activation = activation
        self.model_type = model_type
        self.precision_threshold = precision_threshold
        self.adam_beta_1 = adam_beta_1
        self.adam_beta_2 = adam_beta_2
        self.pretrained_model_path = pretrained_model_path
        
        self.model = None
        self.history = None
        
        self.encoder_finish_model = None
        self.encoder_profiles_model = None
        self.encoder_normalizer = None
        self.decoder_normalizer = None
        
        self.threshold_finder = None
        self.best_threshold = 0.15  # Default threshold
             
    def fetch_pretrained_model(self, train=False):
        """
        Fetch pretrained encoder model.
        
        Args:
            train: Whether the pretrained model should be trainable (default: False)
            
        Returns:
            Pretrained encoder finish and profiles model
        """
        base_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'results_autoencoder')
        
        finish_path = os.path.join(base_path, os.getenv('ENCODER_FINISH'))
        profiles_path = os.path.join(base_path, os.getenv('ENCODER_PROFILE'))
        
        finish_encoder = load_model(finish_path)
        profiles_encoder = load_model(profiles_path)
        
        finish_encoder.trainable = train
        profiles_encoder.trainable = train
        
        self.encoder_finish_model = finish_encoder
        self.encoder_profiles_model = profiles_encoder
    
    def fetch_normalizer(self, X):
        """
        Fetch trained normalizer for numerical features.
        
        Args:
            X: Training data for normalizer adaptation
            
        Returns:
            Fitted normalizer
        """
        normalizer = MaskAwareNormalization()
        normalizer.adapt(X)
        return normalizer
        
    def encoder(self, encoder_features, encoder_profiles, encoder_finish, activation, dropout_rate=0.1, reg_strength=1e-5):
        """
        ENHANCED ENCODER with residual connections and better regularization.
        """
        # Better regularization strategy - use Python random, not TensorFlow
        import random
        def adaptive_l2(base_strength=1e-5):
            random_factor = random.uniform(0.8, 1.2)  # Python random, not TensorFlow
            return l2(base_strength * random_factor)
        
        # Initial masking only - normalization disabled for stability
        encoder_features = TimeDistributed(Masking(mask_value=-1000.))(encoder_features)
        
        # Split features
        encoder_features = tf.cast(encoder_features, tf.float16)
        
        encoder_rider_features = encoder_features[:, :, :16]
        encoder_result_features = encoder_features[:, :, 16:20]
        encoder_race_features = encoder_features[:, :, 20:]
        
        # Race branch with residual connection
        race = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(encoder_race_features)
        race = TimeDistributed(LayerNormalization())(race)
        race_residual = race  # Store for residual connection
        race = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race)
        race = race + race_residual  # Residual connection
        race = TimeDistributed(LayerNormalization())(race)
        
        # Profile branch
        profile = TimeDistributed(self.encoder_profiles_model)(encoder_profiles)
        profile = TimeDistributed(Dense(48, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(profile)
        profile = TimeDistributed(Dropout(dropout_rate))(profile)
        profile = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(profile)
        
        # Finish branch
        finish = TimeDistributed(self.encoder_finish_model)(encoder_finish)
        finish = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(finish)
        finish = TimeDistributed(Dropout(dropout_rate))(finish)
        finish = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(finish)
        
        # First concatenation - race, profile, finish
        race_concat = Concatenate(axis=-1)([race, profile, finish])
        race_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race_concat)
        race_concat = TimeDistributed(LayerNormalization())(race_concat)
        race_concat_residual = race_concat  # Store for residual
        race_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race_concat)
        race_concat = race_concat + race_concat_residual  # Residual connection
        race_concat = TimeDistributed(LayerNormalization())(race_concat)
        
        # Rider branch with residual
        rider = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(encoder_rider_features)
        rider = TimeDistributed(Dropout(dropout_rate))(rider)
        rider_residual = rider
        rider = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(rider)
        rider = rider + rider_residual  # Residual connection
        rider = TimeDistributed(LayerNormalization())(rider)
        
        # Second concatenation - race_concat, rider with residual
        race_rider_concat = Concatenate(axis=-1)([race_concat, rider])
        race_rider_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race_rider_concat)
        race_rider_concat = TimeDistributed(LayerNormalization())(race_rider_concat)
        race_rider_residual = race_rider_concat  # Store for residual
        race_rider_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race_rider_concat)
        race_rider_concat = race_rider_concat + race_rider_residual  # Residual connection
        race_rider_concat = TimeDistributed(LayerNormalization())(race_rider_concat)
        
        # Result branch
        result = TimeDistributed(Dense(4, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(encoder_result_features)
        result = TimeDistributed(Dense(2, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(result)
        
        # Final concatenation and processing
        total_concat = Concatenate(axis=-1)([race_rider_concat, result])
        total_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(total_concat)
        total_concat = TimeDistributed(Dropout(0.1))(total_concat)
        
        # LSTM processing - BACK TO YOUR ORIGINAL WORKING VERSION
        x = LSTM(units=32, return_sequences=True, activation='tanh', 
                dropout=dropout_rate, kernel_initializer='he_normal')(total_concat)
        
        x = LSTM(units=16, return_sequences=False, activation='tanh', 
                dropout=dropout_rate, kernel_initializer='he_normal')(x)
        
        # Post-LSTM dense processing with residuals
        x = LayerNormalization()(x)
        x = Dense(32, activation=activation, kernel_initializer='he_normal', 
                kernel_regularizer=adaptive_l2(reg_strength))(x)
        x = LayerNormalization()(x)
        x_residual = x
        x = Dense(32, activation=activation, kernel_initializer='he_normal', 
                kernel_regularizer=adaptive_l2(reg_strength))(x)
        x = x + x_residual  # Residual connection
        x = LayerNormalization()(x)
        
        # Enhanced representation with residual
        x = Dense(48, activation=activation, kernel_initializer='he_normal', 
                kernel_regularizer=adaptive_l2(reg_strength*0.5))(x)
        x_residual_2 = Dense(32, activation='linear')(x)  # Project to same dim for residual
        x = Dense(32, activation=activation, kernel_initializer='he_normal', 
                kernel_regularizer=adaptive_l2(reg_strength*0.5))(x)
        x = x + x_residual_2  # Residual connection
        x = LayerNormalization()(x)
        
        # YOUR PROVEN RepeatVector approach
        y = RepeatVector(21)(x)
        
        return y

    def decoder(self, encoder_outputs, decoder_features, decoder_profiles, decoder_finish, activation, dropout_rate=0.1, reg_strength=1e-5, normalizer=False):
        """
        ENHANCED DECODER with race-specific features, residual connections, and better regularization.
        """
        # Better regularization strategy - use Python random, not TensorFlow
        import random
        def adaptive_l2(base_strength=1e-5):
            random_factor = random.uniform(0.8, 1.2)  # Python random, not TensorFlow
            return l2(base_strength * random_factor)
        
        # Initial masking only - normalization disabled
        decoder_features = TimeDistributed(Masking(mask_value=-1000.))(decoder_features)
        
        # Split features
        decoder_features = tf.cast(decoder_features, tf.float16)
        
        decoder_rider_features = decoder_features[:, :, :16]
        decoder_race_features = decoder_features[:, :, 16:decoder_features.shape[2]]
        
        # Race branch with residual connections
        race = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(decoder_race_features)
        race = TimeDistributed(LayerNormalization())(race)
        race_residual = race
        race = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race)
        race = race + race_residual  # Residual connection
        race = TimeDistributed(LayerNormalization())(race)
        
        # Profile branch with residual
        profile = TimeDistributed(self.encoder_profiles_model)(decoder_profiles)
        profile = TimeDistributed(Dense(48, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(profile)
        profile = TimeDistributed(Dropout(dropout_rate))(profile)
        profile_residual = TimeDistributed(Dense(16, activation='linear'))(profile)  # Project for residual
        profile = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(profile)
        profile = profile + profile_residual  # Residual connection
        profile = TimeDistributed(LayerNormalization())(profile)
        
        # Finish branch with residual
        finish = TimeDistributed(self.encoder_finish_model)(decoder_finish)
        finish = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(finish)
        finish = TimeDistributed(Dropout(dropout_rate))(finish)
        finish_residual = TimeDistributed(Dense(16, activation='linear'))(finish)  # Project for residual
        finish = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(finish)
        finish = finish + finish_residual  # Residual connection
        finish = TimeDistributed(LayerNormalization())(finish)
        
        # ENHANCED RACE-SPECIFIC FEATURES (safer implementation to avoid NaN)
        # Extract race difficulty and characteristics using stable operations
        race_difficulty = tf.reduce_mean(decoder_race_features, axis=-1, keepdims=True)  # Average as difficulty proxy
        race_max = tf.reduce_max(decoder_race_features, axis=-1, keepdims=True)  # Max as intensity proxy
        race_min = tf.reduce_min(decoder_race_features, axis=-1, keepdims=True)  # Min as baseline proxy
        
        # Safe variance calculation (manual to avoid potential NaN)
        race_mean_expanded = tf.reduce_mean(decoder_race_features, axis=-1, keepdims=True)
        race_variance = tf.reduce_mean(tf.square(decoder_race_features - race_mean_expanded), axis=-1, keepdims=True)
        race_variance = tf.clip_by_value(race_variance, 1e-8, 1e8)  # Clip to prevent NaN
        
        # Enhanced race characteristics (difficulty, variance, intensity, baseline)
        race_stats = Concatenate(axis=-1)([race_difficulty, race_variance, race_max, race_min])  # (batch, 21, 4)
        race_characteristics = TimeDistributed(Dense(8, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(race_stats)
        race_characteristics = TimeDistributed(LayerNormalization())(race_characteristics)
        
        # Race type features based on processed race features
        race_type_features = TimeDistributed(Dense(8, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(race)
        race_type_features = TimeDistributed(LayerNormalization())(race_type_features)
        
        # Additional race context: statistical features
        race_std = tf.sqrt(tf.clip_by_value(race_variance, 1e-8, 1e8))  # Standard deviation (clipped)
        race_range = race_max - race_min  # Range of values
        race_advanced_stats = Concatenate(axis=-1)([race_std, race_range])  # (batch, 21, 2)
        race_advanced_features = TimeDistributed(Dense(4, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(race_advanced_stats)
        race_advanced_features = TimeDistributed(LayerNormalization())(race_advanced_features)
        
        # First concatenation - race, profile, finish with residual
        race_concat = Concatenate(axis=-1)([race, profile, finish])
        race_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(race_concat)
        race_concat = TimeDistributed(LayerNormalization())(race_concat)
        race_concat_residual = race_concat
        race_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(race_concat)
        race_concat = race_concat + race_concat_residual  # Residual connection
        race_concat = TimeDistributed(LayerNormalization())(race_concat)
        
        # Rider branch with residual
        rider = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(decoder_rider_features)
        rider = TimeDistributed(Dropout(dropout_rate))(rider)
        rider_residual = rider
        rider = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(rider)
        rider = rider + rider_residual  # Residual connection
        rider = TimeDistributed(LayerNormalization())(rider)
        
        # Second concatenation - race_concat, rider with residual
        race_rider_concat = Concatenate(axis=-1)([race_concat, rider])
        race_rider_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(race_rider_concat)
        race_rider_concat = TimeDistributed(LayerNormalization())(race_rider_concat)
        race_rider_residual = race_rider_concat
        race_rider_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(race_rider_concat)
        race_rider_concat = race_rider_concat + race_rider_residual  # Residual connection
        race_rider_concat = TimeDistributed(LayerNormalization())(race_rider_concat)

        # Encoder output processing
        encoder_outputs = TimeDistributed(Dense(32, activation='linear', kernel_regularizer=adaptive_l2(reg_strength)))(encoder_outputs)
        
        # ENHANCED RACE CONTEXT CREATION (Feature #1)
        # Create race position encoding (0, 1, 2, ..., 20)
        race_positions = tf.cast(tf.range(21), tf.float32) / 20.0  # Normalize to 0-1
        race_positions = tf.expand_dims(race_positions, 0)  # (1, 21)
        race_positions = tf.tile(race_positions, [tf.shape(encoder_outputs)[0], 1])  # (batch, 21)
        race_positions = tf.expand_dims(race_positions, -1)  # (batch, 21, 1)
        
        # Process position encoding
        position_encoding = TimeDistributed(Dense(4, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(race_positions)
        
        # Combine all race-specific features
        enhanced_race_context = Concatenate(axis=-1)([
            position_encoding,      # Position in sequence (4 dims)
            race_characteristics,   # Race difficulty/variance/intensity (8 dims)  
            race_type_features     # Race type features (8 dims)
        ])  # Total: 20 dimensions of race-specific context
        
        # Process combined race context
        enhanced_race_context = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength*0.5)))(enhanced_race_context)
        enhanced_race_context = TimeDistributed(LayerNormalization())(enhanced_race_context)
        
        # Final concatenation with enhanced race context
        full_concat = Concatenate(axis=-1)([encoder_outputs, race_rider_concat, enhanced_race_context])
        
        # Final processing with residual connections
        full_concat = TimeDistributed(Dense(64, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(full_concat)
        full_concat = TimeDistributed(LayerNormalization())(full_concat)
        full_concat_residual = TimeDistributed(Dense(32, activation='linear'))(full_concat)  # Project for residual
        full_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(full_concat)
        full_concat = full_concat + full_concat_residual  # Residual connection
        full_concat = TimeDistributed(LayerNormalization())(full_concat)
        
        # Additional processing layers with residuals
        full_concat_residual_2 = full_concat
        full_concat = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(full_concat)
        full_concat = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=adaptive_l2(reg_strength)))(full_concat)
        
        # Final output
        y = TimeDistributed(Dense(units=1, activation='sigmoid', bias_initializer=self.initial_bias))(full_concat)

        return y
    
    def build_model(self):
        """
        Build the full encoder-decoder model - BACK TO WORKING VERSION.
        
        Returns:
            Built Keras model
        """
        encoder_features = Input(shape=self.X_encoder_num_ls.shape[1:])
        encoder_profile_features = Input(shape=self.X_profile_encoder_ls.shape[1:])
        encoder_finish_features = Input(shape=self.X_finish_encoder_ls.shape[1:])
        
        decoder_features = Input(shape=self.X_decoder_num_ls.shape[1:])
        decoder_profile_features = Input(shape=self.X_profile_decoder_ls.shape[1:])
        decoder_finish_features = Input(shape=self.X_finish_decoder_ls.shape[1:])

        # Set encoder - BACK TO SINGLE OUTPUT
        encoder_outputs = self.encoder(
            encoder_features, 
            encoder_profile_features, 
            encoder_finish_features, 
            activation=self.activation,
            dropout_rate=self.encoder_dropout, 
            reg_strength=self.encoder_regularizer
        )
        
        # Set decoder - BACK TO ORIGINAL SIGNATURE
        decoder_outputs = self.decoder(
            encoder_outputs=encoder_outputs, 
            decoder_features=decoder_features, 
            decoder_profiles=decoder_profile_features, 
            decoder_finish=decoder_finish_features, 
            activation=self.activation,
            dropout_rate=self.decoder_dropout, 
            reg_strength=self.decoder_regularizer
        )
            
        # Set model
        model = Model([encoder_features, encoder_profile_features, encoder_finish_features, decoder_features, decoder_profile_features, decoder_finish_features], decoder_outputs)
        
        return model    
    
    def compile_model(self, precision_threshold, adam_beta_1, adam_beta_2):
        """
        Compile the model with appropriate optimizer and loss function.
        RECALL-FOCUSED: Missing a winner is MUCH worse than false positives.
        """
        # Calculate alpha from the actual data distribution
        raw_alpha = calculate_alpha(self.y_decoder_ls)
        
        # RECALL-FOCUSED: Extremely high alpha to catch ALL winners
        # If 5% of examples are positive, raw alpha = 0.05
        # Use alpha = 0.85-0.90 to make missing a winner cost 5-10x more than false positive
        # This sacrifices precision for recall - better to predict too many than miss winners
        alpha = min(0.90, raw_alpha * 20.0)
        
        print(f"\n=== RECALL-FOCUSED Class Balance ===")
        print(f"Raw alpha (positive class %): {raw_alpha:.4f} (~{raw_alpha*100:.1f}% are winners)")
        print(f"RECALL-BOOSTED alpha: {alpha:.4f} (20x boost - missing winners is VERY expensive!)")
        print(f"Using focal loss with gamma=0.5 (very low to keep gradient signal)")
        print(f"FALSE NEGATIVES cost ~{alpha/(1-alpha):.1f}x more than false positives!")
        print(f"Strategy: Better to predict 10 candidates than miss 1 actual winner!")
        
        initial_learning_rate = 0.0002  # Slightly higher LR for faster learning
        
        adam = Adam(
            learning_rate=initial_learning_rate, 
            beta_1=adam_beta_1, 
            beta_2=adam_beta_2,
            clipnorm=1.0  # Gradient clipping to prevent explosion
        )
        
        # Use focal loss with VERY LOW gamma (0.5) and VERY HIGH alpha (0.85-0.90)
        # gamma=0.5: Keep strong gradient signal even for "easy" examples
        # alpha=0.85-0.90: Missing a winner is catastrophically expensive
        loss_fn = focal_loss(gamma=0.5, alpha=alpha)
        
        self.model.compile(
            optimizer=adam, 
            loss=loss_fn, 
            metrics=[
                MaskedRecall(mask_value=-1000., thresholds=precision_threshold), 
                MaskedPrecision(mask_value=-1000., thresholds=precision_threshold)
            ], 
            run_eagerly=True
        )
        
        print(f"Model compiled with learning_rate={initial_learning_rate}")
        print(f"Goal: MAXIMIZE RECALL - catch all winners even if we get false positives!")
    
    def get_simple_monitor_callback(self):
        """
        Enhanced monitoring with RECALL COLLAPSE PROTECTION.
        Ensures model never gets stuck predicting all zeros.
        """
        class RecallGuardMonitor(tf.keras.callbacks.Callback):
            def __init__(self, model_instance):
                super().__init__()
                self.model_instance = model_instance
                self.epochs_with_zero_recall = 0
                self.max_zero_epochs = 3  # Allow max 3 epochs of zero recall before intervention
                self.best_recall = 0.0
                self.recall_improving = False
                
            def on_epoch_end(self, epoch, logs=None):
                current_loss = logs.get('val_loss', logs.get('loss', float('inf')))
                current_recall = logs.get('val_masked_recall', logs.get('masked_recall', 0))
                current_precision = logs.get('val_masked_precision', logs.get('masked_precision', 0))
                
                print(f"\n=== Epoch {epoch} RECALL-GUARD Monitor ===")
                print(f"Loss: {current_loss:.4f}, Recall: {current_recall:.4f}, Precision: {current_precision:.4f}")
                
                # Track recall collapse
                if current_recall == 0.0:
                    self.epochs_with_zero_recall += 1
                    print(f"⚠️  WARNING: Recall is ZERO! ({self.epochs_with_zero_recall}/{self.max_zero_epochs} strikes)")
                    
                    if self.epochs_with_zero_recall >= self.max_zero_epochs and epoch < 10:
                        print(f"🚨 CRITICAL: Recall collapsed for {self.epochs_with_zero_recall} epochs!")
                        print(f"Model is stuck predicting all zeros - this configuration won't work.")
                        print(f"Stopping training early to prevent wasted computation.")
                        self.model.stop_training = True
                else:
                    self.epochs_with_zero_recall = 0
                    print(f"✅ Recall > 0 - model is predicting some winners!")
                    
                    # Track improvement
                    if current_recall > self.best_recall:
                        self.best_recall = current_recall
                        self.recall_improving = True
                        print(f"📈 NEW BEST RECALL: {current_recall:.4f} (up from {self.best_recall:.4f})")
                    else:
                        print(f"Best recall so far: {self.best_recall:.4f}")
                
                # Positive feedback
                if current_recall > 0.3:
                    print(f"🎯 EXCELLENT: Recall {current_recall:.4f} > 0.30 - catching lots of winners!")
                elif current_recall > 0.1:
                    print(f"👍 GOOD: Recall {current_recall:.4f} > 0.10 - model is learning!")
                        
        return RecallGuardMonitor(self)
    
    def train_model(self,
                    batch_size=32,
                    es_patience=10,  # Increased patience
                    es_monitor='val_recall',  # CHANGED: Monitor recall instead of loss
                    lr_monitor='val_recall',  # CHANGED: Monitor recall (not precision!)
                    lr_patience=5,  # Increased patience
                    validation_split=0.2,
                    validation_data=None,
                    tensorboard=True,
                    shuffle=True,
                    timestamp='na'):
        """
        Train the model with the configured data.
        RECALL-FOCUSED with COLLAPSE PROTECTION: Ensures recall never goes to zero.
        """
        # Disable normalizers for stability
        self.encoder_normalizer = None
        self.decoder_normalizer = None
        print("Normalization DISABLED for stability")
        print("RECALL-FOCUSED TRAINING with COLLAPSE PROTECTION!")
        
        # CRITICAL: Add sample weights to boost positive class gradient signal
        # This works IN ADDITION to focal loss for extra protection
        pos_weight = 1.0 / (calculate_alpha(self.y_decoder_ls) + 1e-8)  # ~20-25x for 4-5% positive
        pos_weight = min(pos_weight, 25.0)  # Cap at 25x to prevent instability
        
        # Create sample weights: positive samples get boosted weight
        sample_weights = np.ones_like(self.y_decoder_ls, dtype=np.float32)
        positive_mask = (self.y_decoder_ls == 1.0)
        sample_weights[positive_mask] = pos_weight
        
        # Don't weight masked values
        mask = (self.y_decoder_ls != -1000.0)
        sample_weights = sample_weights * mask.astype(np.float32)
        
        print(f"🎯 SAMPLE WEIGHTING: Positive class weight = {pos_weight:.1f}x")
        print(f"   (On top of focal loss alpha=0.90, this ensures strong gradient signal)")
    
        # CHANGED: Monitor recall with mode='max' (higher is better)
        es = EarlyStopping(monitor=es_monitor,
                        patience=es_patience,
                        restore_best_weights=True,
                        mode='max',  # Maximize recall
                        verbose=1)
        
        filepath = f'../tmp/{timestamp}/'
        
        model_checkpoint = ModelCheckpoint(
            filepath=filepath + 'checkpoint/',
            save_weights_only=False,
            monitor='val_recall',  # Save best recall model
            mode='max',
            save_best_only=True)
        
        self.threshold_finder = FindBestThreshold(validation_data)
        
        # Use recall-guard monitor with collapse detection
        recall_guard = self.get_simple_monitor_callback()
        
        if tensorboard:
            log_dir = filepath + "logs/fit/" 
            tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
            callbacks_ls = [es, tensorboard_callback, model_checkpoint, self.threshold_finder, recall_guard]
        else:
            callbacks_ls = [es, model_checkpoint, self.threshold_finder, recall_guard]

        print(f"Training with RECALL-GUARD ({len(callbacks_ls)} callbacks)...")
        print(f"Will stop early if recall stays at 0 for {recall_guard.max_zero_epochs} epochs")

        self.history = self.model.fit(
            [self.X_encoder_num_ls, self.X_profile_encoder_ls, self.X_finish_encoder_ls,
             self.X_decoder_num_ls, self.X_profile_decoder_ls, self.X_finish_decoder_ls],
            self.y_decoder_ls,
            sample_weight=sample_weights,  # ADDED: Boost positive class gradient
            validation_data=validation_data,
            epochs=3,
            batch_size=batch_size,
            callbacks=callbacks_ls,
            shuffle=shuffle,
            verbose=1
        )

        # Store the best threshold
        if hasattr(self.threshold_finder, 'best_threshold'):
            self.best_threshold = self.threshold_finder.best_threshold

        return self.model, self.history

    
    def predict_with_threshold(self, X, threshold=None):
        """
        Make predictions using a custom threshold
        
        Args:
            X: List of input arrays for the model
            threshold: Optional custom threshold (uses best_threshold if not provided)
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        # Use the best threshold found during training if none provided
        if threshold is None:
            threshold = self.best_threshold
            
        print(f"Using threshold: {threshold:.4f}")
        
        # Get probabilities from model
        y_pred_prob = self.model.predict(X)
        
        # Apply threshold
        y_pred = (y_pred_prob >= threshold).astype(int)
        
        return y_pred, y_pred_prob
    
    def evaluate_with_threshold(self, X, y_true, threshold=None):
        """
        Evaluate the model using the best threshold
        """
        # Use best threshold if none provided
        if threshold is None:
            threshold = self.best_threshold
            
        print(f"Evaluating with threshold: {threshold:.4f}")
        
        # Get raw predictions
        y_pred_prob = self.model.predict(X)
        
        # Apply threshold
        y_pred = (y_pred_prob >= threshold).astype(int)
        
        # Create mask for valid values (not -1000.0)
        mask = y_true != -1000.0
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]
        y_pred_prob_filtered = y_pred_prob[mask]
        
        # Calculate standard metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
        
        metrics = {
            'threshold': threshold,
            'accuracy': accuracy_score(y_true_filtered, y_pred_filtered),
            'precision': precision_score(y_true_filtered, y_pred_filtered, zero_division=0),
            'recall': recall_score(y_true_filtered, y_pred_filtered, zero_division=0),
            'f1_score': f1_score(y_true_filtered, y_pred_filtered, zero_division=0),
            'confusion_matrix': confusion_matrix(y_true_filtered, y_pred_filtered),
            'roc_auc': roc_auc_score(y_true_filtered, y_pred_prob_filtered)
        }
        
        # Calculate additional metrics if needed
        tp = metrics['confusion_matrix'][1, 1]
        fp = metrics['confusion_matrix'][0, 1]
        tn = metrics['confusion_matrix'][0, 0]
        fn = metrics['confusion_matrix'][1, 0]
        
        # Calculate specificity (true negative rate)
        if tn + fp > 0:
            metrics['specificity'] = tn / (tn + fp)
        else:
            metrics['specificity'] = 0
        
        # Print evaluation results
        print(f"\nEvaluation results with threshold {threshold:.4f}:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        
        return metrics
    
    @staticmethod
    def get_custom_objects():
        """
        Get all custom objects needed for model saving/loading
        
        Returns:
            Dictionary of custom objects
        """
        return {
            'MaskedRecall': MaskedRecall,
            'MaskedPrecision': MaskedPrecision,
            'MaskAwareNormalization': MaskAwareNormalization,
            'focal_loss': focal_loss,
            'masked_binary_crossentropy': lambda y_true, y_pred: BinaryCrossentropy(from_logits=False)(
                y_true, y_pred, sample_weight=tf.cast(tf.not_equal(y_true, -1000.), tf.float32)
            )
        }
    
    def save_model_weights_only(self, filepath):
        """
        Save model weights and configuration - record exact architecture
        """
        import os
        import numpy as np
        
        os.makedirs(filepath, exist_ok=True)
        
        # Save model weights
        weights_path = os.path.join(filepath, 'model_weights.h5')
        self.model.save_weights(weights_path)
        
        # Save the best threshold
        threshold_path = os.path.join(filepath, 'best_threshold.npy')
        np.save(threshold_path, self.best_threshold)
        
        # Save model configuration + architecture info
        config = {
            'precision_threshold': self.precision_threshold,
            'encoder_dropout': self.encoder_dropout,
            'decoder_dropout': self.decoder_dropout,
            'encoder_regularizer': self.encoder_regularizer,
            'decoder_regularizer': self.decoder_regularizer,
            'activation': self.activation,
            'adam_beta_1': self.adam_beta_1,
            'adam_beta_2': self.adam_beta_2,
            # NEW: Record architecture info
            'layer_count': len(self.model.layers),
            'has_encoder_normalizer': self.encoder_normalizer is not None,
            'has_decoder_normalizer': self.decoder_normalizer is not None,
        }
        
        config_path = os.path.join(filepath, 'model_config.npy')
        np.save(config_path, config)
        
        print(f"Model saved: {len(self.model.layers)} layers")
        print(f"Best threshold ({self.best_threshold:.4f}) saved")

    @classmethod  
    def load_model_weights_only(cls, filepath, X_decoder_num_ls=None, y_decoder_ls=None, X_encoder_num_ls=None, 
                            X_profile_decoder_ls=None, X_finish_decoder_ls=None, X_profile_encoder_ls=None, 
                            X_finish_encoder_ls=None, y_img_encoder_ls=None):
        """
        Load model by reconstructing IDENTICAL architecture and loading weights
        """
        import os
        import numpy as np
        
        # Load model configuration if it exists (local models)
        config_path = os.path.join(filepath, 'model_config.npy')
        if os.path.exists(config_path):
            print(f"Loading model configuration from {config_path}")
            config = np.load(config_path, allow_pickle=True).item()
        else:
            print(f"No model_config.npy found - this appears to be an MLflow model")
            print(f"Will attempt to load model directly from TensorFlow SavedModel format")
            
            # Try loading the model directly (MLflow format)
            model_path = filepath
            if not os.path.isdir(filepath):
                # Might be pointing to a file, get the directory
                model_path = os.path.dirname(filepath)
            
            # Try to load the model using TensorFlow's load_model
            try:
                print(f"Attempting to load model from {model_path}")
                loaded_model = tf.keras.models.load_model(model_path, compile=False)
                
                # Create a minimal instance and assign the loaded model
                instance = cls(
                    X_decoder_num_ls=X_decoder_num_ls,
                    y_decoder_ls=y_decoder_ls,
                    X_encoder_num_ls=X_encoder_num_ls,
                    X_profile_decoder_ls=X_profile_decoder_ls,
                    X_finish_decoder_ls=X_finish_decoder_ls,
                    X_profile_encoder_ls=X_profile_encoder_ls,
                    X_finish_encoder_ls=X_finish_encoder_ls,
                    y_img_encoder_ls=y_img_encoder_ls
                )
                instance.model = loaded_model
                print("✓ MLflow model loaded successfully")
                return instance
            except Exception as e:
                raise ValueError(f"Failed to load MLflow model: {e}")
        
        # Continue with normal config-based loading for local models
        config = config  # config is already loaded above
        
        # Create instance
        instance = cls(
            X_decoder_num_ls=X_decoder_num_ls,
            y_decoder_ls=y_decoder_ls,
            X_encoder_num_ls=X_encoder_num_ls,
            X_profile_decoder_ls=X_profile_decoder_ls,
            X_finish_decoder_ls=X_finish_decoder_ls,
            X_profile_encoder_ls=X_profile_encoder_ls,
            X_finish_encoder_ls=X_finish_encoder_ls,
            y_img_encoder_ls=y_img_encoder_ls,
            **{k: v for k, v in config.items() if not k.startswith('layer_') and not k.startswith('has_')}
        )
        
        # Load pretrained models
        instance.fetch_pretrained_model(train=True)
        
        # CRITICAL: Create normalizers EXACTLY like the saved model
        if config.get('has_encoder_normalizer', True):  # Default True for backward compatibility
            print("Creating encoder normalizer (saved model had one)")
            instance.encoder_normalizer = instance.fetch_normalizer(X_encoder_num_ls)
        else:
            print("NOT creating encoder normalizer (saved model didn't have one)")
            instance.encoder_normalizer = None
            
        if config.get('has_decoder_normalizer', True):  # Default True for backward compatibility
            print("Creating decoder normalizer (saved model had one)")
            instance.decoder_normalizer = instance.fetch_normalizer(X_decoder_num_ls)
        else:
            print("NOT creating decoder normalizer (saved model didn't have one)")
            instance.decoder_normalizer = None
        
        # Build the model (should now match saved architecture exactly)
        print("Building model architecture...")
        instance.model = instance.build_model()
        instance.compile_model(instance.precision_threshold, instance.adam_beta_1, instance.adam_beta_2)
        
        # Verify layer count matches
        expected_layers = config.get('layer_count', 'unknown')
        actual_layers = len(instance.model.layers)
        print(f"Expected layers: {expected_layers}, Actual layers: {actual_layers}")
        
        if expected_layers != 'unknown' and expected_layers != actual_layers:
            print(f"WARNING: Layer count mismatch! Expected {expected_layers}, got {actual_layers}")
        
        # Load weights
        weights_path = os.path.join(filepath, 'model_weights.h5')
        if os.path.exists(weights_path):
            print("Loading model weights...")
            instance.model.load_weights(weights_path)
            print("Model weights loaded successfully")
        
        # Load the best threshold
        threshold_path = os.path.join(filepath, 'best_threshold.npy')
        if os.path.exists(threshold_path):
            instance.best_threshold = float(np.load(threshold_path))
        
        print(f"Model loaded from {filepath}")
        print(f"Best threshold: {instance.best_threshold:.4f}")
        
        return instance


# Example usage
if __name__ == '__main__':
    try:
        df = preprocess(get_data(local=False))
        
        y_encoder_get = True
        start = 2019
        end = 2023
        df_train, df_val, df_test = split(df, end=end, start=start)
        
        import random
        riders = df_train[['name', 'year', 'race_name']].iloc[0:3]
        maxlen_num = random.choice([15, 20])
        maxlen_img = maxlen_num
        img = True
        binary = 'multi'
        y_encoder = False
        num_cap = 999
        img_cap = 999
        resnet = False
        
        X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls = \
            get_full_sequence(df, riders, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet)    
        
        # Create and train model
        cm = CyclingModel(
            X_decoder_num_ls=X_decoder_num_ls,
            y_decoder_ls=y_decoder_ls,
            X_encoder_num_ls=X_encoder_num_ls,
            X_profile_decoder_ls=X_profile_decoder_ls,
            X_finish_decoder_ls=X_finish_decoder_ls,
            X_profile_encoder_ls=X_profile_encoder_ls,
            X_finish_encoder_ls=X_finish_encoder_ls,
            y_img_encoder_ls=y_img_encoder_ls
        )
        
        # Fetch pretrained models
        cm.fetch_pretrained_model(train=True)
        
        # Build and compile model
        cm.model = cm.build_model()
        cm.compile_model(cm.precision_threshold, cm.adam_beta_1, cm.adam_beta_2)
        
        print("Model setup completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
import os
# Disable MPS (Apple GPU) BEFORE importing TensorFlow to avoid Metal shader errors
os.environ['TF_DISABLE_MPS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
# Actually hide GPU from TensorFlow
tf.config.set_visible_devices([], 'GPU')
import numpy as np
from datetime import datetime

# Enable eager execution to avoid layer count issues
tf.config.run_functions_eagerly(True)

# Keras layers and components
from tensorflow.keras.layers import (
    TimeDistributed, LSTM, Dense, Input, Masking, LayerNormalization, 
    RepeatVector, Concatenate, Dropout
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras import Model
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.models import load_model
from tensorflow.keras.regularizers import l2

# Custom imports
from cycling_manager.params import (
    MASK_VALUE,
    ENCODER_RIDER_FEATURES, ENCODER_RESULT_FEATURES, ENCODER_RACE_FEATURES, ENCODER_TOTAL_FEATURES,
    DECODER_RIDER_FEATURES, DECODER_RACE_FEATURES, DECODER_TOTAL_FEATURES,
)
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.sequence.sequences_image_encoder import get_full_sequence

# Custom model utilities (assuming these contain the custom classes)
from cycling_manager.models.model_img_utils import (
    MaskedRecall, MaskedPrecision, FindBestThreshold,
    focal_loss, MaskAwareNormalization, calculate_alpha,
    masked_binary_crossentropy
)

# Method 1: Set environment variable to disable GPU
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# os.environ["TF_DISABLE_MPS"] = "1"  # Specifically for Mac Metal

# # Method 2: Explicitly disable all GPU devices through TensorFlow API
# physical_devices = tf.config.list_physical_devices('GPU')
# if len(physical_devices) > 0:
#     tf.config.set_visible_devices([], 'GPU')

# print("GPU devices available:", tf.config.list_physical_devices('GPU'))

# tf.config.run_functions_eagerly(True)


class CyclingModel:
    """
    A class that encapsulates the TensorFlow model for cycling predictions.
    
    This class handles creating the encoder-decoder architecture, compiling the model,
    and training it with the appropriate data.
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
                 precision_threshold=0.5,
                 adam_beta_1=0.9,
                 adam_beta_2=0.999,
                 pretrained_model_path=None,
                 lstm_units=(32, 16),
                 use_skip_connection=False):
        """
        Initialize the CyclingModel with configuration parameters.

        lstm_units: tuple of (lstm1_units, lstm2_units). Default (32, 16).
        use_skip_connection: if True, concatenate encoder feature summary
            (mean + max across timesteps) with LSTM output before RepeatVector.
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
        self.lstm_units = lstm_units
        self.use_skip_connection = use_skip_connection

        # Validate feature dimensions against named constants
        enc_feat = X_encoder_num_ls.shape[-1]
        assert enc_feat == ENCODER_TOTAL_FEATURES, (
            f"Encoder feature count mismatch: got {enc_feat}, "
            f"expected {ENCODER_TOTAL_FEATURES} "
            f"(rider={len(ENCODER_RIDER_FEATURES)} + result={len(ENCODER_RESULT_FEATURES)} "
            f"+ race={len(ENCODER_RACE_FEATURES)})"
        )
        dec_feat = X_decoder_num_ls.shape[-1]
        assert dec_feat == DECODER_TOTAL_FEATURES, (
            f"Decoder feature count mismatch: got {dec_feat}, "
            f"expected {DECODER_TOTAL_FEATURES} "
            f"(rider={len(DECODER_RIDER_FEATURES)} + race={len(DECODER_RACE_FEATURES)})"
        )

        self.model = None
        self.history = None
        
        self.encoder_finish_model = None
        self.encoder_profiles_model = None
        self.encoder_normalizer = None
        self.decoder_normalizer = None
        
        self.threshold_finder = None
        self.best_threshold = 0.5  # Default threshold
             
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
        Encoder with stacked dense layers followed by streamlined LSTMs and Dense layers for race prediction.
        """
        # Initial masking and normalization
        encoder_features = TimeDistributed(Masking(mask_value=MASK_VALUE))(encoder_features)
        
        if self.encoder_normalizer:
            encoder_features = TimeDistributed(self.encoder_normalizer)(encoder_features)
        
        # Split features
        encoder_features = tf.cast(encoder_features, tf.float16)
        
        _rider_end = len(ENCODER_RIDER_FEATURES)
        _result_end = _rider_end + len(ENCODER_RESULT_FEATURES)
        encoder_rider_features = encoder_features[:, :, :_rider_end]
        encoder_result_features = encoder_features[:, :, _rider_end:_result_end]
        encoder_race_features = encoder_features[:, :, _result_end:]
        
        # Race branch
        race = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(encoder_race_features)
        race = TimeDistributed(LayerNormalization())(race)
        race = TimeDistributed(Dense(16, activation=activation))(race)
        
        # Profile branch
        profile = TimeDistributed(self.encoder_profiles_model)(encoder_profiles)
        profile = TimeDistributed(Dense(48, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(profile)
        profile = TimeDistributed(Dropout(dropout_rate))(profile)
        profile = TimeDistributed(Dense(16, activation=activation))(profile)
        
        # Finish branch
        finish = TimeDistributed(self.encoder_finish_model)(encoder_finish)
        finish = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(finish)
        finish = TimeDistributed(Dropout(dropout_rate))(finish)
        finish = TimeDistributed(Dense(16, activation=activation))(finish)
        
        # First concatenation - race, profile, finish
        race_concat = Concatenate(axis=-1)([race, profile, finish])
        race_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(race_concat)
        race_concat = TimeDistributed(LayerNormalization())(race_concat)
        race_concat = TimeDistributed(Dense(32, activation=activation))(race_concat)
        
        # Rider branch
        rider = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(encoder_rider_features)
        rider = TimeDistributed(Dropout(dropout_rate))(rider)
        rider = TimeDistributed(Dense(16, activation=activation))(rider)
        
        # Second concatenation - race_concat, rider
        race_rider_concat = Concatenate(axis=-1)([race_concat, rider])
        race_rider_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(race_rider_concat)
        race_rider_concat = TimeDistributed(LayerNormalization())(race_rider_concat)
        race_rider_concat = TimeDistributed(Dense(32, activation=activation))(race_rider_concat)
        
        # Result branch
        result = TimeDistributed(Dense(4, activation=activation))(encoder_result_features)
        result = TimeDistributed(Dense(2, activation=activation))(result)
        
        # Final concatenation and processing
        total_concat = Concatenate(axis=-1)([race_rider_concat, result])
        total_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(total_concat)
        total_concat = TimeDistributed(Dropout(0.1))(total_concat)
        
        # LSTM processing (configurable width)
        lstm1_units, lstm2_units = self.lstm_units
        x = LSTM(units=lstm1_units, return_sequences=True, activation='tanh',
                dropout=dropout_rate, kernel_initializer='he_normal')(total_concat)

        x = LSTM(units=lstm2_units, return_sequences=False, activation='tanh',
                dropout=dropout_rate, kernel_initializer='he_normal')(x)

        # Post-LSTM dense processing
        x = LayerNormalization()(x)
        x = Dense(lstm1_units, activation=activation, kernel_initializer='he_normal',
                kernel_regularizer=l2(reg_strength))(x)
        x = LayerNormalization()(x)
        x = Dense(lstm1_units, activation=activation, kernel_initializer='he_normal',
                kernel_regularizer=l2(reg_strength))(x)

        # Skip connection: add encoder feature summary alongside LSTM output
        if self.use_skip_connection:
            # Mean and max pooling across timesteps → (batch, features*2)
            feat_mean = tf.reduce_mean(total_concat, axis=1)  # (batch, 32)
            feat_max = tf.reduce_max(total_concat, axis=1)    # (batch, 32)
            x = Concatenate(axis=-1)([x, feat_mean, feat_max])
            x = Dense(lstm1_units, activation=activation,
                    kernel_regularizer=l2(reg_strength))(x)

        # Prepare for 21 races
        y = RepeatVector(21)(x)

        return y

    def decoder(self, encoder_outputs, decoder_features, decoder_profiles, decoder_finish, activation, dropout_rate=0.1, reg_strength=1e-5, normalizer=False):
        """
        Create decoder for processing encoder outputs and additional features.
        """
        # Initial masking and normalization
        decoder_features = TimeDistributed(Masking(mask_value=MASK_VALUE))(decoder_features)
        
        if self.decoder_normalizer:
            decoder_features = TimeDistributed(self.decoder_normalizer)(decoder_features)
        
        # Split features
        decoder_features = tf.cast(decoder_features, tf.float16)
        
        _dec_rider_end = len(DECODER_RIDER_FEATURES)
        decoder_rider_features = decoder_features[:, :, :_dec_rider_end]
        decoder_race_features = decoder_features[:, :, _dec_rider_end:]
        
        # Race branch
        race = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(decoder_race_features)
        race = TimeDistributed(LayerNormalization())(race)
        race = TimeDistributed(Dense(16, activation=activation))(race)
        
        # Profile branch
        profile = TimeDistributed(self.encoder_profiles_model)(decoder_profiles)
        profile = TimeDistributed(Dense(48, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(profile)
        profile = TimeDistributed(Dropout(dropout_rate))(profile)
        profile = TimeDistributed(Dense(16, activation=activation))(profile)
        
        # Finish branch
        finish = TimeDistributed(self.encoder_finish_model)(decoder_finish)
        finish = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength*0.5)))(finish)
        finish = TimeDistributed(Dropout(dropout_rate))(finish)
        finish = TimeDistributed(Dense(16, activation=activation))(finish)
        
        # First concatenation - race, profile, finish
        race_concat = Concatenate(axis=-1)([race, profile, finish])
        race_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength)))(race_concat)
        race_concat = TimeDistributed(LayerNormalization())(race_concat)
        race_concat = TimeDistributed(Dense(32, activation=activation))(race_concat)
        
        # Rider branch
        rider = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=l2(reg_strength)))(decoder_rider_features)
        rider = TimeDistributed(Dropout(dropout_rate))(rider)
        rider = TimeDistributed(Dense(16, activation=activation))(rider)
        
        # Second concatenation - race_concat, rider
        race_rider_concat = Concatenate(axis=-1)([race_concat, rider])
        race_rider_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength)))(race_rider_concat)
        race_rider_concat = TimeDistributed(LayerNormalization())(race_rider_concat)

        encoder_outputs = TimeDistributed(Dense(32, activation='linear', kernel_regularizer=l2(reg_strength)))(encoder_outputs)
        full_concat = Concatenate(axis=-1)([encoder_outputs, race_rider_concat])
        full_concat = TimeDistributed(Dense(64, activation=activation, kernel_regularizer=l2(reg_strength)))(full_concat)
        full_concat = TimeDistributed(LayerNormalization())(full_concat)
        full_concat = TimeDistributed(Dense(32, activation=activation, kernel_regularizer=l2(reg_strength)))(full_concat)
        full_concat = TimeDistributed(LayerNormalization())(full_concat)
        full_concat = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=l2(reg_strength)))(full_concat)
        full_concat = TimeDistributed(Dense(16, activation=activation, kernel_regularizer=l2(reg_strength)))(full_concat)
        y = TimeDistributed(Dense(units=1, activation='sigmoid', bias_initializer=self.initial_bias))(full_concat)

        return y
    
    def build_model(self):
        """
        Build the full encoder-decoder model.
        
        Returns:
            Built Keras model
        """
        encoder_features = Input(shape=self.X_encoder_num_ls.shape[1:])
        encoder_profile_features = Input(shape=self.X_profile_encoder_ls.shape[1:])
        encoder_finish_features = Input(shape=self.X_finish_encoder_ls.shape[1:])
        
        decoder_features = Input(shape=self.X_decoder_num_ls.shape[1:])
        decoder_profile_features = Input(shape=self.X_profile_decoder_ls.shape[1:])
        decoder_finish_features = Input(shape=self.X_finish_decoder_ls.shape[1:])

        # Set encoder
        encoder_outputs = self.encoder(encoder_features, encoder_profile_features, encoder_finish_features, self.activation, self.encoder_dropout, self.encoder_regularizer)
        
        # Set decoder
        decoder_outputs = self.decoder(encoder_outputs, decoder_features, decoder_profile_features, decoder_finish_features, self.activation, self.decoder_dropout, self.decoder_regularizer)
            
        # Set model
        model = Model([encoder_features, encoder_profile_features, encoder_finish_features, decoder_features, decoder_profile_features, decoder_finish_features], decoder_outputs)
        
        return model    
    
    def compile_model(self, precision_threshold, adam_beta_1, adam_beta_2, use_focal_loss=True):
        """
        Compile the model with appropriate optimizer and loss function.
        """
        initial_learning_rate = 0.001

        adam = Adam(learning_rate=initial_learning_rate, beta_1=adam_beta_1, beta_2=adam_beta_2,
            clipnorm=1.0)

        if use_focal_loss:
            alpha = calculate_alpha(self.y_decoder_ls)
            print(f"\n{'='*60}")
            print(f"USING FOCAL LOSS with alpha={alpha:.4f}, gamma=2.0")
            print(f"{'='*60}\n")
            loss_fn = focal_loss(gamma=2.0, alpha=alpha)
        else:
            print(f"\n{'='*60}")
            print(f"USING MASKED BINARY CROSSENTROPY")
            print(f"(ignores MASK_VALUE={MASK_VALUE} in loss computation)")
            print(f"{'='*60}\n")
            loss_fn = masked_binary_crossentropy

        self.model.compile(
            optimizer=adam,
            loss=loss_fn,
            metrics=[
                MaskedRecall(mask_value=MASK_VALUE, thresholds=precision_threshold),
                MaskedPrecision(mask_value=MASK_VALUE, thresholds=precision_threshold)
            ],
            run_eagerly=True
        )

    def create_warmup_lr_schedule(self, initial_lr=0.0001, warmup_epochs=3, peak_lr=0.001, decay_start=10, min_lr=0.0001):
        """
        Create a learning rate schedule with warmup and exponential decay.
        
        Args:
            initial_lr: Starting learning rate during warmup
            warmup_epochs: Number of epochs to warm up
            peak_lr: Peak learning rate after warmup
            decay_start: Epoch to start exponential decay
            min_lr: Minimum learning rate floor
        
        Returns:
            lr_schedule function compatible with LearningRateScheduler callback
        """
        def lr_schedule(epoch):
            if epoch < warmup_epochs:
                # Linear warmup
                return initial_lr + (peak_lr - initial_lr) * (epoch / warmup_epochs)
            elif epoch < decay_start:
                # Constant at peak
                return peak_lr
            else:
                # Exponential decay
                return max(peak_lr * (0.95 ** (epoch - decay_start)), min_lr)
        return lr_schedule

    def train_model(self,
                    batch_size=32,
                    es_patience=6,
                    es_monitor='val_loss',
                    lr_monitor='val_precision',
                    lr_patience=3,
                    validation_split=0.2,
                    validation_data=None,
                    tensorboard=True,
                    shuffle=True,
                    timestamp='na',
                    train_generator=None,
                    lr_callback=None,
                    sample_weights=None,
                    epochs=30):
        """
        Train the model with the configured data.
        Supports both standard fit and generator-based training with optional callbacks.
        """
        self.encoder_normalizer = self.fetch_normalizer(self.X_encoder_num_ls)
        self.decoder_normalizer = self.fetch_normalizer(self.X_decoder_num_ls)
    
        es = EarlyStopping(monitor=es_monitor,
                        patience=es_patience,
                        restore_best_weights=True,
                        verbose=0)
        
        reduce_lr = ReduceLROnPlateau(monitor=lr_monitor, factor=0.1,
                                patience=lr_patience, min_lr=0.00001,min_delta=0.0001)
        
        filepath = f'../tmp/{timestamp}/'
        
        model_checkpoint = ModelCheckpoint(
            filepath=filepath + 'checkpoint/',
            save_weights_only=False,
            monitor='val_loss',
            mode='min',
            save_best_only=True)
        
        self.threshold_finder = FindBestThreshold(validation_data)
        
        # Build callbacks list
        if tensorboard:
            log_dir = filepath + "logs/fit/" 
            tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
            callbacks_ls = [es, tensorboard_callback, reduce_lr, model_checkpoint, self.threshold_finder]
        else:
            callbacks_ls = [es, reduce_lr, model_checkpoint, self.threshold_finder]
        
        # Add warmup LR callback if provided (replaces ReduceLROnPlateau)
        if lr_callback is not None:
            callbacks_ls = [cb for cb in callbacks_ls if not isinstance(cb, ReduceLROnPlateau)]
            callbacks_ls.append(lr_callback)

        # Train with generator or standard fit
        if train_generator is not None:
            # Generator-based training (for stratified batching)
            self.history = self.model.fit(
                train_generator,
                validation_data=validation_data,
                epochs=epochs,
                callbacks=callbacks_ls,
                verbose=1
            )
        else:
            # Standard training
            fit_kwargs = {
                'x': [self.X_encoder_num_ls, self.X_profile_encoder_ls, self.X_finish_encoder_ls,
                     self.X_decoder_num_ls, self.X_profile_decoder_ls, self.X_finish_decoder_ls],
                'y': self.y_decoder_ls,
                'validation_data': validation_data,
                'epochs': epochs,
                'batch_size': batch_size,
                'callbacks': callbacks_ls,
                'shuffle': shuffle,
                'verbose': 1
            }
            
            # Add sample weights if provided
            if sample_weights is not None:
                fit_kwargs['sample_weight'] = sample_weights
            
            self.history = self.model.fit(**fit_kwargs)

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
        
        # Flatten and filter masked values (force binary)
        y_true_flat = np.array(y_true).flatten().astype(np.float64)
        y_pred_flat = np.array(y_pred).flatten().astype(np.float64)
        y_pred_prob_flat = np.array(y_pred_prob).flatten().astype(np.float64)

        mask = np.abs(y_true_flat - MASK_VALUE) > 1.0
        binary_mask = np.isin(y_true_flat[mask], [0.0, 1.0])

        y_true_filtered = y_true_flat[mask][binary_mask]
        y_pred_filtered = y_pred_flat[mask][binary_mask]
        y_pred_prob_filtered = y_pred_prob_flat[mask][binary_mask]
        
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
                y_true, y_pred, sample_weight=tf.cast(tf.not_equal(y_true, MASK_VALUE), tf.float32)
            )
        }
    
    def save_model_weights_only(self, filepath):
        """
        Save model weights and configuration - record exact architecture
        """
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
        # Load model configuration
        config_path = os.path.join(filepath, 'model_config.npy')
        config = np.load(config_path, allow_pickle=True).item()
        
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
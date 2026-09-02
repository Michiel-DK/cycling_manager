"""
Complete Modern Cycling Model Implementation
===========================================

Transformer-based architecture specifically designed for cycling race prediction
with diversity enhancement and proper handling of masked sequences.
"""

import tensorflow as tf
import numpy as np
from typing import List, Dict, Any, Optional

import logging
import warnings
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
logging.getLogger('tensorflow').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')

class ModernCyclingModel(tf.keras.Model):
    """
    Modern transformer-based cycling prediction model with diversity enhancement
    """
    
    def __init__(self, 
                 d_model: int = 128,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 dff: int = 512,
                 dropout_rate: float = 0.1,
                 initial_bias: Optional[tf.keras.initializers.Initializer] = None,
                 use_diversity_loss: bool = True,
                 diversity_weight: float = 0.01,
                 mask_value: float = -1000.0,
                 **kwargs):
        """
        Initialize the modern cycling model
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dff: Feed-forward network dimension
            dropout_rate: Dropout rate
            initial_bias: Initial bias for output layer
            use_diversity_loss: Whether to use diversity regularization
            diversity_weight: Weight for diversity loss
            mask_value: Value used for masking
        """
        super().__init__(**kwargs)
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dff = dff
        self.dropout_rate = dropout_rate
        self.initial_bias = initial_bias
        self.use_diversity_loss = use_diversity_loss
        self.diversity_weight = diversity_weight
        self.mask_value = mask_value
        
        # Build model components
        self._build_components()
        
        # Initialize pretrained model attributes (ADD THESE LINES)
        self.encoder_profiles_model = None
        self.encoder_finish_model = None
        self.profile_processor = None

    
    def _build_components(self):
        """Build all model components"""
        
        # Masking layers
        self.encoder_masking = tf.keras.layers.Masking(mask_value=self.mask_value)
        self.decoder_masking = tf.keras.layers.Masking(mask_value=self.mask_value)
        
        # Feature processing layers
        self.rider_processor = tf.keras.Sequential([
            tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(self.dropout_rate),
            tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
        ], name='rider_processor')
        
        # Create separate processors for encoder and decoder
        self.encoder_race_processor = tf.keras.Sequential([
            tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(self.dropout_rate),
            tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
        ], name='encoder_race_processor')

        self.decoder_race_processor = tf.keras.Sequential([
            tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(self.dropout_rate),
            tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
        ], name='decoder_race_processor')
        
        self.result_processor = tf.keras.Sequential([
            tf.keras.layers.Dense(self.d_model // 8, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dense(self.d_model // 8, activation='relu'),
        ], name='result_processor')
        
        # No profile processor - using pretrained models
        self.profile_processor = None
        
        # Calculate exact concatenated dimensions
        rider_dim = self.d_model // 4        # 64 (for d_model=256)
        result_dim = self.d_model // 8        # 32 
        race_dim = self.d_model // 4          # 64
        profile_dim = 100                     # ALWAYS 100 from pretrained model
        finish_dim = 100                      # ALWAYS 100 from pretrained model

        encoder_input_dim = rider_dim + result_dim + race_dim + profile_dim + finish_dim  # 360
        decoder_input_dim = rider_dim + race_dim + profile_dim + finish_dim              # 328

        # Create projection layers with correct input dimensions
        self.encoder_projection = tf.keras.layers.Dense(
            self.d_model, activation='relu', name='encoder_projection'
        )
        self.decoder_projection = tf.keras.layers.Dense(
            self.d_model, activation='relu', name='decoder_projection'
        )

        # Build them with the exact dimensions
        self.encoder_projection.build((None, None, encoder_input_dim))
        self.decoder_projection.build((None, None, decoder_input_dim))
        
        # Transformer layers for sequence encoding
        self.transformer_blocks = []
        for i in range(self.num_layers):
            transformer_block = TransformerBlock(
                d_model=self.d_model,
                num_heads=self.num_heads,
                dff=self.dff,
                dropout_rate=self.dropout_rate,
                name=f'transformer_block_{i}'
            )
            self.transformer_blocks.append(transformer_block)
        
        # Cross-attention for encoder-decoder interaction
        self.cross_attention = tf.keras.layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            name='cross_attention'
        )
        
        # Race-specific prediction layers (key for diversity)
        self.race_specific_layers = []
        for race_idx in range(21):  # 21 races
            race_layer = tf.keras.Sequential([
                tf.keras.layers.Dense(self.d_model // 2, activation='relu'),
                tf.keras.layers.LayerNormalization(),
                tf.keras.layers.Dropout(self.dropout_rate),
                tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
                tf.keras.layers.Dropout(self.dropout_rate),
                tf.keras.layers.Dense(1, activation='sigmoid', 
                                    bias_initializer=self.initial_bias or 'zeros')
            ], name=f'race_predictor_{race_idx}')
            self.race_specific_layers.append(race_layer)
        
        # Global context layer
        self.global_context = tf.keras.layers.GlobalAveragePooling1D()
        
        # Final combination layer
        self.final_combiner = tf.keras.Sequential([
            tf.keras.layers.Dense(self.d_model, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dropout(self.dropout_rate),
            tf.keras.layers.Dense(self.d_model // 2, activation='relu'),
        ], name='final_combiner')
        
        # Output reshaping
        self.output_reshaper = tf.keras.layers.Reshape((21, 1))
    
    def call(self, inputs, training=None):
        """
        Forward pass of the model
        
        Args:
            inputs: List of [encoder_num, encoder_profiles, encoder_finish, 
                           decoder_num, decoder_profiles, decoder_finish]
            training: Whether in training mode
        
        Returns:
            Predictions with shape (batch_size, 21, 1)
        """
        # Unpack inputs
        (encoder_numerical, encoder_profiles, encoder_finish,
         decoder_numerical, decoder_profiles, decoder_finish) = inputs
        
        # Process encoder sequence
        encoder_representation = self._process_encoder(
            encoder_numerical, encoder_profiles, encoder_finish, training
        )
        
        # Process decoder sequence
        decoder_representation = self._process_decoder(
            decoder_numerical, decoder_profiles, decoder_finish, training
        )
        
        # Cross-attention between encoder and decoder
        context = self.cross_attention(
            decoder_representation, encoder_representation, training=training
        )
        
        # Combine representations
        combined = tf.keras.layers.Add()([context, decoder_representation])
        
        # Race-specific predictions for diversity
        race_predictions = self._generate_race_predictions(combined, training)
        
        # Add diversity loss during training
        if training and self.use_diversity_loss:
            self._add_diversity_loss(race_predictions)
        
        return race_predictions
    
    def _process_encoder(self, numerical, profiles, finish, training):
        """Process encoder sequence"""
        # Apply masking
        numerical = self.encoder_masking(numerical)
        
        # Split numerical features
        rider_features = numerical[:, :, :16]
        result_features = numerical[:, :, 16:20]
        race_features = numerical[:, :, 20:]
        
        # Process each feature type
        rider_emb = tf.keras.layers.TimeDistributed(self.rider_processor)(rider_features, training=training)
        result_emb = tf.keras.layers.TimeDistributed(self.result_processor)(result_features, training=training)
        race_emb = tf.keras.layers.TimeDistributed(self.encoder_race_processor)(race_features, training=training)
        
        # Process profiles and finish using pretrained models (if available)
        # Process profiles and finish using pretrained models (if available)
        if self.encoder_profiles_model is not None and self.encoder_finish_model is not None:
            profile_emb = tf.keras.layers.TimeDistributed(self.encoder_profiles_model)(profiles, training=training)
            finish_emb = tf.keras.layers.TimeDistributed(self.encoder_finish_model)(finish, training=training)
        else:
            import ipdb;ipdb.set_trace()
            # Fallback: flatten and use basic processor
            if len(profiles.shape) == 4:
                profiles = tf.keras.layers.TimeDistributed(tf.keras.layers.Flatten())(profiles)
            if len(finish.shape) == 4:
                finish = tf.keras.layers.TimeDistributed(tf.keras.layers.Flatten())(finish)
            
            # Create fallback processor if it doesn't exist
            if not hasattr(self, 'fallback_processor') or self.fallback_processor is None:
                self.fallback_processor = tf.keras.Sequential([
                    tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
                    tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
                ], name='fallback_processor')
            
            profile_emb = tf.keras.layers.TimeDistributed(self.fallback_processor)(profiles, training=training)
            finish_emb = tf.keras.layers.TimeDistributed(self.fallback_processor)(finish, training=training)
        
        # Combine all features
        combined = tf.keras.layers.Concatenate(axis=-1)([
            rider_emb, result_emb, race_emb, profile_emb, finish_emb
        ])
        
        combined = self.encoder_projection(combined)  # 360 → 256
        
        # Ensure correct dimensionality
        # if combined.shape[-1] != self.d_model:
        #     combined = self.encoder_projection(combined)
            
        # Apply transformer blocks
        for transformer_block in self.transformer_blocks:
            combined = transformer_block(combined, training=training)
        
        return combined
    
    def _process_decoder(self, numerical, profiles, finish, training):
        """Process decoder sequence"""
        # Apply masking
        numerical = self.decoder_masking(numerical)
        
        # Split numerical features  
        rider_features = numerical[:, :, :16]
        race_features = numerical[:, :, 16:]
        
        # Process features
        rider_emb = tf.keras.layers.TimeDistributed(self.rider_processor)(rider_features, training=training)
        race_emb = tf.keras.layers.TimeDistributed(self.decoder_race_processor)(race_features, training=training)
        
        # Process profiles and finish using pretrained models (if available)
        if self.encoder_profiles_model is not None and self.encoder_finish_model is not None:
            profile_emb = tf.keras.layers.TimeDistributed(self.encoder_profiles_model)(profiles, training=training)
            finish_emb = tf.keras.layers.TimeDistributed(self.encoder_finish_model)(finish, training=training)
        else:
            # Fallback: flatten and use basic processor
            if len(profiles.shape) == 4:
                profiles = tf.keras.layers.TimeDistributed(tf.keras.layers.Flatten())(profiles)
            if len(finish.shape) == 4:
                finish = tf.keras.layers.TimeDistributed(tf.keras.layers.Flatten())(finish)
            
            # Create fallback processor if it doesn't exist
            if not hasattr(self, 'fallback_processor') or self.fallback_processor is None:
                self.fallback_processor = tf.keras.Sequential([
                    tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
                    tf.keras.layers.Dense(self.d_model // 4, activation='relu'),
                ], name='fallback_processor')
            
            profile_emb = tf.keras.layers.TimeDistributed(self.fallback_processor)(profiles, training=training)
            finish_emb = tf.keras.layers.TimeDistributed(self.fallback_processor)(finish, training=training)
        
        # Combine features
        combined = tf.keras.layers.Concatenate(axis=-1)([
            rider_emb, race_emb, profile_emb, finish_emb
        ])
        combined = self.decoder_projection(combined)  # 328 → 256

        # Ensure correct dimensionality
        # if combined.shape[-1] != self.d_model:
        #     combined = self.decoder_projection(combined)
        
        # Apply transformer blocks
        for transformer_block in self.transformer_blocks:
            combined = transformer_block(combined, training=training)
        
        return combined
    
    def _generate_race_predictions(self, combined_features, training):
        """Generate race-specific predictions for diversity"""
        race_predictions = []
        
        # Get global context
        global_context = self.global_context(combined_features)
        
        # Generate predictions for each race
        for race_idx in range(21):
            # Get race-specific features
            if combined_features.shape[1] > race_idx:
                race_features = combined_features[:, race_idx, :]
            else:
                # Pad with global context if sequence is shorter
                race_features = global_context
            
            # Combine with global context
            race_input = tf.keras.layers.Concatenate()([race_features, global_context])
            
            # Process with race-specific layer
            race_input = self.final_combiner(race_input, training=training)
            race_pred = self.race_specific_layers[race_idx](race_input, training=training)
            
            race_predictions.append(race_pred)
        
        # Stack predictions
        predictions = tf.stack(race_predictions, axis=1)
        
        # Ensure correct shape
        return self.output_reshaper(tf.squeeze(predictions, axis=-1))
    
    def _add_diversity_loss(self, predictions):
        """Add diversity regularization loss"""
        # Calculate variance across races for each sample
        pred_variance = tf.reduce_mean(tf.math.reduce_variance(predictions, axis=1))
        
        # Add negative variance as loss (we want to maximize variance)
        diversity_loss = -self.diversity_weight * pred_variance
        
        # Add to model losses
        self.add_loss(diversity_loss)
        
    def fetch_pretrained_model(self, train=True):
        """
        Fetch pretrained encoder model.
        
        Args:
            train: Whether the pretrained model should be trainable (default: False)
        """
        import os
        from tensorflow.keras.models import load_model
        
        base_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'results_autoencoder')
        
        finish_path = os.path.join(base_path, os.getenv('ENCODER_FINISH'))
        profiles_path = os.path.join(base_path, os.getenv('ENCODER_PROFILE'))
        
        finish_encoder = load_model(finish_path)
        profiles_encoder = load_model(profiles_path)
        
        finish_encoder.trainable = train
        profiles_encoder.trainable = train
        
        self.encoder_finish_model = finish_encoder
        self.encoder_profiles_model = profiles_encoder
        
        print(f"✅ Pretrained encoders loaded:")
        print(f"   - Finish encoder: {finish_path}")
        print(f"   - Profiles encoder: {profiles_path}")
        print(f"   - Trainable: {train}")
    
    def get_config(self):
        """Get model configuration"""
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dff': self.dff,
            'dropout_rate': self.dropout_rate,
            'use_diversity_loss': self.use_diversity_loss,
            'diversity_weight': self.diversity_weight,
            'mask_value': self.mask_value,
        })
        return config

class TransformerBlock(tf.keras.layers.Layer):
    """
    Transformer block with multi-head attention and feed-forward network
    """
    
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate
        
        # Multi-head attention
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate
        )
        
        # Feed-forward network
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(dff, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(d_model),
        ])
        
        # Layer normalization
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout layers
        self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout2 = tf.keras.layers.Dropout(dropout_rate)
    
    def call(self, inputs, training=None):
        """Forward pass"""
        # Multi-head attention
        attn_output = self.mha(inputs, inputs, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        # Feed-forward network
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'dff': self.dff,
            'dropout_rate': self.dropout_rate,
        })
        return config

# Factory function to create model with your data
def create_modern_cycling_model(sequences_train, **model_config):
    """
    Factory function to create model with proper input shapes
    
    Args:
        sequences_train: Training sequences to infer shapes
        **model_config: Model configuration parameters
    
    Returns:
        ModernCyclingModel instance
    """
    # Unpack sequences to get shapes
    (X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, 
     X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls) = sequences_train
    
    # Create model
    model = ModernCyclingModel(**model_config)
    
    # Build model by calling it with sample data
    sample_inputs = [
        X_encoder_num_ls[:1],  # Take first sample
        X_profile_encoder_ls[:1],
        X_finish_encoder_ls[:1],
        X_decoder_num_ls[:1],
        X_profile_decoder_ls[:1],
        X_finish_decoder_ls[:1]
    ]
    
    # Call model to build it
    _ = model(sample_inputs, training=False)
    
    return model

# Compile function with modern settings
def compile_modern_model(model, **compile_config):
    """
    Compile model with modern settings
    
    Args:
        model: Model to compile
        **compile_config: Compilation configuration
    
    Returns:
        Compiled model
    """
    from cycling_manager.models.modern_utils import masked_focal_loss, get_modern_metrics
    
    # Default configuration
    config = {
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'adam_beta_1': 0.9,
        'adam_beta_2': 0.999,
        'focal_alpha': 0.75,
        'focal_gamma': 3.0,
        'thresholds': [0.1, 0.2, 0.3, 0.4, 0.5]
    }
    config.update(compile_config)
    
    # Create optimizer
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config['learning_rate'],
        #weight_decay=config['weight_decay'],
        beta_1=config['adam_beta_1'],
        beta_2=config['adam_beta_2']
    )
    
    # Create loss function
    loss_fn = masked_focal_loss(
        alpha=config['focal_alpha'],
        gamma=config['focal_gamma']
    )
    
    # Create metrics
    metrics = get_modern_metrics(config['thresholds'])
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics
    )
    
    return model

# # Integration function for your existing pipeline
# def integrate_with_existing_pipeline(sequences_train, sequences_val, **config):
#     """
#     Integration function to work with your existing training pipeline
    
#     Args:
#         sequences_train: Training sequences
#         sequences_val: Validation sequences
#         **config: Configuration parameters
    
#     Returns:
#         Compiled model ready for training
#     """
#     # Model configuration
#     model_config = {
#         'd_model': config.get('d_model', 128),
#         'num_heads': config.get('num_heads', 8),
#         'num_layers': config.get('num_layers', 4),
#         'dff': config.get('dff', 512),
#         'dropout_rate': config.get('dropout_rate', 0.1),
#         'use_diversity_loss': config.get('use_diversity_loss', True),
#         'diversity_weight': config.get('diversity_weight', 0.01),
#     }
    
#     # Compilation configuration
#     compile_config = {
#         'learning_rate': config.get('learning_rate', 1e-4),
#         'weight_decay': config.get('weight_decay', 1e-4),
#         'adam_beta_1': config.get('adam_beta_1', 0.9),
#         'adam_beta_2': config.get('adam_beta_2', 0.999),
#         'focal_alpha': config.get('focal_alpha', 0.25),
#         'focal_gamma': config.get('focal_gamma', 2.0),
#     }
    
#     # Create and compile model
#     model = create_modern_cycling_model(sequences_train, **model_config)
#     model = compile_modern_model(model, **compile_config)
    
#     # Print model summary
#     print("🏗️  Model Architecture:")
#     print(f"   - Total parameters: {model.count_params():,}")
#     print(f"   - Trainable parameters: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}")
#     print(f"   - Model dimension: {model_config['d_model']}")
#     print(f"   - Attention heads: {model_config['num_heads']}")
#     print(f"   - Transformer layers: {model_config['num_layers']}")
#     print(f"   - Diversity regularization: {model_config['use_diversity_loss']}")
    
#     return model

def integrate_with_existing_pipeline(sequences_train, sequences_val, **config):
    """
    Integration function to work with your existing training pipeline
    """
    # Unpack sequences
    try:
        (X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, 
        X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls) = sequences_train
        
        # Calculate initial bias
        mask = y_decoder_ls != -1000.0
        valid_y = y_decoder_ls[mask]
        unique_values, counts = np.unique(valid_y, return_counts=True)
        
        if len(unique_values) >= 2:
            zero_count = counts[unique_values == 0][0] if 0 in unique_values else 1
            one_count = counts[unique_values == 1][0] if 1 in unique_values else 1
            bias = np.log(one_count / zero_count)
        else:
            bias = 0.0
        
        initial_bias = tf.keras.initializers.Constant(bias)
        
        # Create model
        model = ModernCyclingModel(
            d_model=config.get('d_model', 128),
            num_heads=config.get('num_heads', 8),
            num_layers=config.get('num_layers', 4),
            dff=config.get('dff', 512),
            dropout_rate=config.get('dropout_rate', 0.1),
            initial_bias=initial_bias,
            use_diversity_loss=config.get('use_diversity_loss', True),
            diversity_weight=config.get('diversity_weight', 0.01)
        )
        # Build model with sample data TWICE - once to build basic layers, once with pretrained
        sample_inputs = [
            X_encoder_num_ls[:1],
            X_profile_encoder_ls[:1],
            X_finish_encoder_ls[:1],
            X_decoder_num_ls[:1],
            X_profile_decoder_ls[:1],
            X_finish_decoder_ls[:1]
        ]

        # Load pretrained models
        model.fetch_pretrained_model(train=True)

        # Second call - now uses pretrained models
        _ = model(sample_inputs, training=True)
            
        # Compile model
        from cycling_manager.models.modern_utils import masked_focal_loss, get_modern_metrics
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=config.get('learning_rate', 1e-4),
                #weight_decay=config.get('weight_decay', 1e-4),
                beta_1=config.get('adam_beta_1', 0.9),
                beta_2=config.get('adam_beta_2', 0.999)
            ),
            loss=masked_focal_loss(alpha=0.25, gamma=2.0),
            metrics=get_modern_metrics([0.1, 0.2, 0.3, 0.4, 0.5])
        )
        
        return model
    except Exception as e:
        print(f"❌ Error in integrate_with_existing_pipeline: {e}")
        print(e)
        import ipdb, traceback, sys
        extype, value, tb = sys.exc_info()
        traceback.print_exc()
        ipdb.post_mortem(tb)
        raise

# Usage example for your existing code
def replace_cycling_model_creation():
    """
    Example of how to replace your existing CyclingModel creation
    """
    # Your existing code:
    # cm = CyclingModel(X_decoder_num_ls=X_decoder_num_train, ...)
    # cm.fetch_pretrained_model(train=True)
    # cm.model = cm.build_model()
    # cm.compile_model(precision_treshold, adam_beta_1, adam_beta_2)
    
    # New code:
    # model = integrate_with_existing_pipeline(sequences_train, sequences_val, **config)
    
    print("💡 Integration example:")
    print("Replace:")
    print("   cm = CyclingModel(...)")
    print("   cm.fetch_pretrained_model(train=True)")
    print("   cm.model = cm.build_model()")
    print("   cm.compile_model(...)")
    print("")
    print("With:")
    print("   model = integrate_with_existing_pipeline(sequences_train, sequences_val, **config)")
    print("   # Then use model.fit() directly")

if __name__ == "__main__":
    print("✅ Modern Cycling Model implementation loaded")
    print("🚀 Ready for integration with existing training pipeline")
    replace_cycling_model_creation()
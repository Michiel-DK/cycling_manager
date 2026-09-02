"""
Retrain model with exact MLflow parameters to create a local save that can be loaded properly.
Uses parameters from train_image_encoder v1 (Run ID: 7d0129b740a940bfb28be1dc688cd563)
"""

import os
os.environ['TF_DISABLE_MPS'] = '1'

import time
from cycling_manager.main.train_image_encoder import train

if __name__ == '__main__':
    # Exact parameters from MLflow run
    train(
        end=2025,
        start=2020,
        maxlen_num=15,  # From seq_maxlen_num
        maxlen_img=15,  # From seq_maxlen_img
        img=True,
        binary='binary',  # Matches model_type
        y_encoder=False,
        num_cap=999,
        img_cap=999,
        resnet=False,
        tensorboard=True,
        states=False,  # From hyper_states (not in params, so False)
        precision_treshold=0.122288175,  # From best_treshold
        batchsize=32,  # From hyper_batch_size
        lr_patience=2,
        lr_monitor='val_loss',
        es_patience=5,
        es_monitor='val_loss',
        encoder_dropout=0.3386171308916575,  # From encoder_dropout
        encoder_regularizer=0.3386171308916575,  # Matched to dropout
        decoder_dropout=0.30448634491258464,  # From decoder_dropout
        decoder_regularizer=0.30448634491258464,  # Matched to dropout
        pred_mask=1,
        pred_topn=20,
        shuffle=True,
        activation='elu',  # From hyper_activation
        adam_beta_1=0.9113918453747403,  # From hyper_adam_beta_1
        adam_beta_2=0.9802665037843336,  # From hyper_adam_beta_2
        model_type='dense_multi',  # From model_type
        moving_average_dict={1.0: 30, 2.0: 30, 3.0: 30, 4.0: 30, 5.0: 30}  # Default
    )
    
    print("\n" + "="*60)
    print("✓ Training complete! Model saved locally with config file.")
    print("You can now test it using test_image_encoder.py")
    print("="*60)

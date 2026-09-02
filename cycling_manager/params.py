import os

MASK_VALUE = -9999.

CLASSICS_TRUE=['omloop-het-nieuwsblad', 'kuurne-brussel-kuurne', 'gp-samyn', 'strade-bianche',\
            'nokere-koers', 'bredene-koksijde-classic', 'milano-sanremo', 'oxyclean-classic-brugge-de-panne',\
            'e3-harelbeke', 'gent-wevelgem', 'dwars-door-vlaanderen', 'ronde-van-vlaanderen',\
                'scheldeprijs', 'paris-roubaix', 'brabantse-pijl', 'amstel-gold-race', \
                    'la-fleche-wallone', 'liege-bastogne-liege']


CLASSICS_DEC=['omloop-het-nieuwsblad', 'kuurne-brussel-kuurne', 'gp-samyn', 'strade-bianche',\
            'nokere-koers', 'bredene-koksijde-classic', 'milano-sanremo', 'oxyclean-classic-brugge-de-panne',\
            'e3-harelbeke', 'gent-wevelgem', 'dwars-door-vlaanderen', 'ronde-van-vlaanderen',\
                'scheldeprijs', 'paris-roubaix', 'brabantse-pijl', 'amstel-gold-race', 'volta-a-catalunya', \
                    'la-fleche-wallone', 'liege-bastogne-liege', 'paris-nice', 'tirreno-adriatico']


CLASSICS_PRED=['omloop-het-nieuwsblad', 'strade-bianche',\
         'milano-sanremo', 'gent-wevelgem',\
            'e3-harelbeke', 'dwars-door-vlaanderen', 'ronde-van-vlaanderen',\
                 'paris-roubaix', 'brabantse-pijl', 'amstel-gold-race', \
                   'liege-bastogne-liege']

MODEL_TYPE = os.environ.get('MODEL_TYPE')
PRODUCTION_MONGO = os.environ.get('MONGO_TABULAR_PRODUCTION')
MONGO_PROFILES_PRODUCTION = os.environ.get('MONGO_PROFILES_PRODUCTION')


# ---------------------------------------------------------------------------
# Feature group constants for the image-encoder pipeline
# Order MUST match sequences_image_encoder.py X_encoder4 column order
# (after dropping race_ref, won_how, and the two unused result columns).
# The model in image_encoder_base.py slices encoder_features by these groups.
# ---------------------------------------------------------------------------

ENCODER_RIDER_FEATURES = [
    'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo',
    'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other',
    'gt_score', 'one_day_race', 'stage_race',
    'weight', 'height', 'birth_year',
]  # 16 features -> encoder_features[:, :, :16]

# NOTE: Despite the name "result features", indices 16-19 contain the kept
# result column (result_bin / result_multi / result depending on binary mode)
# plus time_spent, time_to_first, and vert_meters.  The grouping is inherited
# from the original model architecture and kept here for accuracy.
ENCODER_RESULT_FEATURES = [
    'result_target',   # placeholder: actual column is result_bin / result_multi / result
    'time_spent',
    'time_to_first',
    'vert_meters',
]  # 4 features -> encoder_features[:, :, 16:20]

ENCODER_RACE_FEATURES = [
    'distance', 'profile_score', 'startlist_quality', 'parcours_type_num',
    'gt_binary', 'cl_binary', 'sin_date', 'cos_date',
    'won_how_bunch', 'won_how_not', 'won_how_reduced', 'won_how_solo', 'won_how_tt',
]  # 13 features -> encoder_features[:, :, 20:]

ENCODER_TOTAL_FEATURES = len(ENCODER_RIDER_FEATURES) + len(ENCODER_RESULT_FEATURES) + len(ENCODER_RACE_FEATURES)
# Expected: 16 + 4 + 13 = 33

# Decoder numerical features (order matches sequences_image_encoder.py X_decoder_num)
DECODER_RIDER_FEATURES = [
    'fl', 'hi_fl', 'hi_hi', 'mo_fl', 'mo_mo',
    'bunch sprint', 'reduced sprint', 'solo', 'tt', 'other',
    'gt_score', 'one_day_race', 'stage_race',
    'weight', 'height', 'birth_year',
]  # 16 features -> decoder_features[:, :, :16]

DECODER_RACE_FEATURES = [
    'vert_meters', 'distance', 'profile_score', 'startlist_quality',
    'parcours_type_num', 'sin_date', 'cos_date',
]  # 7 features -> decoder_features[:, :, 16:]

DECODER_TOTAL_FEATURES = len(DECODER_RIDER_FEATURES) + len(DECODER_RACE_FEATURES)
# Expected: 16 + 7 = 23
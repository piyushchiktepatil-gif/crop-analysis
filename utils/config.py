"""
Project-wide configuration dictionary.
Import this at the top of every script:
    from utils.config import CONFIG
"""

CONFIG = {
    "RANDOM_STATE": 42,
    "TEST_SIZE": 0.2,
    "TARGET_COLUMN": "label",
    "FEATURE_COLUMNS": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
    "DATA_PATH": "data/crop_recommendation.csv",
    "PROJECT_NAME": "Crop Recommendation System",
    "N_CLASSES": 22,
}

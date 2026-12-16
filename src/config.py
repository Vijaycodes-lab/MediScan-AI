"""Central configuration for the MediscanAI skin lesion pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"

ISIC2016_TRAIN_DIR = (
    DATASET_DIR
    / "ISBI2016_ISIC_Part1_Training_Data"
    / "ISBI2016_ISIC_Part1_Training_Data"
)
ISIC2016_TEST_DIR = (
    DATASET_DIR
    / "ISBI2016_ISIC_Part1_Test_Data"
    / "ISBI2016_ISIC_Part1_Test_Data"
)
ISIC2016_TRAIN_CSV_PATH = DATASET_DIR / "ISBI2016_ISIC_Part3_Training_GroundTruth.csv"
ISIC2016_TEST_CSV_PATH = DATASET_DIR / "ISBI2016_ISIC_Part3_Test_GroundTruth.csv"
ISIC2018_CSV_PATH = DATASET_DIR / "ISIC2018_Task3_Training_GroundTruth.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TARGET_IMAGE_SIZE = (224, 224)
ISIC2018_CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
RANDOM_SEED = 42

from pathlib import Path

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATASET_DIR = ROOT / "datasets"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# -----------------------------------------------------------------------------
# Images
# -----------------------------------------------------------------------------
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_CLASSES = 2
NUM_WAYPOINTS = 3

# -----------------------------------------------------------------------------
# Loss weights  —  L = λ_seg·L_seg + λ_wp·L_wp + λ_bc·L_bc
# -----------------------------------------------------------------------------
LAMBDA_SEG = 1.0   # weight for segmentation loss (L_Dice + L_BCE)
LAMBDA_WP  = 1.0   # weight for waypoint regression loss
LAMBDA_BC  = 0.1   # weight for boundary consistency constraint

# -----------------------------------------------------------------------------
# Hardware
# -----------------------------------------------------------------------------
DEVICE = "cpu"

# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------
WEIGHTS_DIR = ROOT / "weights"
LOG_DIR = ROOT / "logs"
BEST_MODEL = WEIGHTS_DIR / "AgroADAS_best.pth"
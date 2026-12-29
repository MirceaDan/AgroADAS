from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
TRAIN_MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAIN_MODULE_DIR.parent
ROOT = REPO_ROOT

DATASET_DIR = REPO_ROOT / "datasets"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# -----------------------------------------------------------------------------
# Images (16:9 matching 3840x2160 and 4000x2252, divisible by 32)
# -----------------------------------------------------------------------------
IMAGE_WIDTH = 512
IMAGE_HEIGHT = 288

# -----------------------------------------------------------------------------
# Classes & Waypoints
# -----------------------------------------------------------------------------
CLASS_NAMES = ("background", "unplowed", "plowed", "path")
NUM_CLASSES = len(CLASS_NAMES)
NUM_WAYPOINTS = 5

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 4
EPOCHS = 40
NUM_EPOCHS = EPOCHS
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

# -----------------------------------------------------------------------------
# Loss weights  —  L = λ_seg·L_seg + λ_wp·L_wp + λ_bc·L_bc
# All waypoint and boundary-distance terms operate in normalized [0, 1] units.
# -----------------------------------------------------------------------------
LAMBDA_SEG = 1.0   # weight for segmentation loss (L_Dice + L_CE)
LAMBDA_WP = 5.0    # weight for normalized waypoint regression loss
LAMBDA_BC = 0.5    # weight for boundary consistency constraint

# -----------------------------------------------------------------------------
# Hardware
# -----------------------------------------------------------------------------
DEVICE = "auto"

# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------
EXPERIMENTS_DIR = REPO_ROOT / "artifacts" / "sbcwl_experiments"
WEIGHTS_DIR = TRAIN_MODULE_DIR / "weights"
LOG_DIR = TRAIN_MODULE_DIR / "logs"
BEST_MODEL = WEIGHTS_DIR / "AgroADAS_best.pth"
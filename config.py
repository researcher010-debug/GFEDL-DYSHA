
from pathlib import Path


DATA_ROOT = Path("data/dyslexia-handwriting-dataset")   
CACHE_DIR = Path("data/preprocessed")                   
OUTPUT_DIR = Path("outputs")                            

CLASSES = ["Normal", "Reversal", "Corrected"]
SEED = 42


IMG_SIZE = 224

BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 50
BILATERAL_SIGMA_SPACE = 50

SAUVOLA_WINDOW = 15          
SAUVOLA_K = 0.2

MORPH_KERNEL = 2
MAX_SKEW_DEG = 15
MAX_SLANT = 0.5

DEDUPLICATE = False
NUM_PREPROCESS_WORKERS = 4


HOLDOUT_TEST_SIZES = [0.20, 0.30]
VAL_SIZE = 0.10
N_FOLDS = 10


BACKBONE = "efficientnet_b0"
PRETRAINED = True

GFEM_HIDDEN = 128
GFEM_GATE_DIM = 64
GFEM_OUTER_SIGMOID = False
GFEM_DROPOUT = 0.2

ATTN_HEADS = 4
HIDDEN_UNITS = 256
CLS_DROPOUT = 0.2

USE_GFEM = True
USE_ATTN_POOL = True
USE_GLU = True


BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
BETAS = (0.9, 0.999)
BACKBONE_LR_MULT = 1.0

FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25

USE_AMP = True
AUGMENT = False
NUM_WORKERS = 4


RUN_HOLDOUT = True
RUN_ABLATION = True
RUN_KFOLD = True
EVAL_TRAIN_SET = True

ABLATIONS = {
    "no_efficientnet": {"backbone": "resnet18"},
    "no_gfem": {"use_gfem": False},
    "no_attn_pool": {"use_attn_pool": False},
    "no_glu": {"use_glu": False},
}

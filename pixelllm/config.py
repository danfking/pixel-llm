"""PixelLLM — Centralized Configuration

All model constants in one place. Import from here instead of scattering
magic numbers across files.
"""

from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# --- Sprite dimensions ---
SPRITE_SIZE = 32
NUM_PALETTE_COLORS = 64
NUM_ZONES = 6
NUM_CATEGORIES = 6

# --- Derived constants ---
NUM_PIXELS = SPRITE_SIZE * SPRITE_SIZE  # 1024
PREFIX_LEN = 3   # [BOS, ZONE, CAT]
MAX_SEQ_LEN = PREFIX_LEN + NUM_PIXELS + 1  # 1028 (prefix + pixels + EOS)

# --- Token vocabulary ---
VOCAB_SIZE = NUM_PALETTE_COLORS + 16  # 80

TOK_PAD = NUM_PALETTE_COLORS      # 64
TOK_BOS = NUM_PALETTE_COLORS + 1  # 65
TOK_EOS = NUM_PALETTE_COLORS + 2  # 66
TOK_MASK = NUM_PALETTE_COLORS + 3 # 67
TOK_ZONE_0 = NUM_PALETTE_COLORS + 4  # 68 (through 73)
TOK_CAT_0 = TOK_ZONE_0 + NUM_ZONES   # 74 (through 79)

# --- Model architecture ---
D_MODEL = 192
N_HEADS = 6
N_LAYERS = 6
D_FF = 768
DROPOUT = 0.1

# --- Paths ---
DEFAULT_PALETTE_PATH = PROJECT_ROOT / "data" / "palettes" / "default.json"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"

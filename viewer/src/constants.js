/**
 * Shared constants for the Abyssal Oracle viewer.
 * Must match model/train/model.py exactly.
 */

export const SPRITE_SIZE = 32;
export const NUM_PIXELS = SPRITE_SIZE * SPRITE_SIZE; // 1024
export const VOCAB_SIZE = 80;
export const NUM_PALETTE_COLORS = 64; // palette indices 0..63

export const TOK_PAD = 64;
export const TOK_BOS = 65;
export const TOK_EOS = 66;
export const TOK_MASK = 67;
export const TOK_ZONE_0 = 68; // through 73
export const TOK_CAT_0 = 74;  // through 79

export const NUM_ZONES = 6;
export const NUM_CATEGORIES = 6;
export const PREFIX_LEN = 3; // [BOS, ZONE, CAT]
export const MAX_SEQ_LEN = PREFIX_LEN + NUM_PIXELS + 1; // 1028

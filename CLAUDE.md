# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TLSTM_NewsTickers is a Bidirectional LSTM (BLSTM) OCR system for recognizing Urdu text in news ticker images. It uses a CTC (Connectionist Temporal Classification) loss function to handle variable-length sequences without requiring explicit character-level alignment between input images and output text.

**Critical compatibility note**: The entire codebase is Python 2.x and TensorFlow 1.x. It uses `print` without parentheses, `cPickle`, `xrange`, `has_key()`, `iteritems()`, and TF1 APIs (`tf.placeholder`, `rnn_cell` from `tensorflow.python.ops`, `tf.nn.bidirectional_dynamic_rnn`). Do not upgrade these to Python 3 / TF2 syntax unless that is the explicit goal.

## Commands

**Train from scratch:**
```bash
bash run2.sh
```
This clears `tf_logs/` and `models/`, generates `train.txt`/`valid.txt`/`test.txt` from the `data/` subdirectories, then runs `python trainer2.py`. GPU 1 is selected via `CUDA_VISIBLE_DEVICES=1`.

**Resume training** (automatic): `trainer2.py` checks `models/` for a checkpoint via `tf.train.get_checkpoint_state` and restores it if found.

**Run inference:**
```bash
python recognizer.py
```
Reads paths from `test.txt`, loads the model specified in `recognizer.py:model_restore`, and writes per-image `.rnn.txt` output files to `test_outputs3/`.

**Monitor training:**
```bash
tensorboard --logdir=tf_logs/
```

**Pre-process image data** (one-time setup, run before training):
```bash
python normalize_padd.py   # rescales all PNGs in data/ to height=48, creates train_widths.pickle
```

**Build character vocabulary** from transcription files:
```bash
python label_generate.py   # scans train/valid/test transcriptions, populates DIGITS string
python get_characters.py   # validates DIGITS coverage across train+valid sets
```

**Split a single train.txt into train/valid** (alternative to run2.sh approach):
```bash
python get_sets.py         # reads train.txt, shuffles, writes 10000 lines to valid.txt and rest back to train.txt
```

## Architecture

### Data flow

```
data/{train,valid,test}/*.png  +  *.txt (transcriptions)
         ↓
pngfilenames_generating_*.py  →  train.txt / valid.txt / test.txt  (lists of PNG paths)
         ↓
normalize_padd.py  →  train_widths.pickle  (pre-computed scaled widths per image)
         ↓
common.read_data_for_lstm_ctc()  →  utils.get_data_set()  →  model.get_train_model()
```

### Module responsibilities

- **`common.py`** — Global config + data loading. Defines `OUTPUT_SHAPE = (48, 1142)` (image height × max width), `DIGITS` (UTF-8 character vocabulary), and `read_data_for_lstm_ctc()` which yields `(width, name, image_array, label_indices)` per sample. Images are loaded as grayscale float32 normalized to `[0, 1]`. Widths come from `train_widths.pickle`.
- **`label_generate.py`** — Produces the `DIGITS` string (character vocabulary). Reads transcriptions from train/valid/test, reverses each line (Urdu is RTL), and collects unique characters. `DIGITS` is imported into `common.py`.
- **`model.py`** — Defines `get_train_model()`, the shared network graph used by both trainer and recognizer. Architecture: bidirectional LSTM (256 hidden units, peephole connections) → concat forward+backward outputs → linear projection to `num_classes` logits → CTC decode.
- **`utils.py`** — `get_data_set()` (wraps `common.read_data_for_lstm_ctc`, builds sparse CTC targets), `sparse_tuple_from()` (converts label index lists to sparse tensor tuple), `decode_sparse_tensor()` (converts CTC output back to character strings).
- **`trainer2.py`** — Training loop. Hardcoded `test_batches=35`, `test_batch_size=41` for validation. Saves checkpoints to `models/ocr.model-{accuracy}-{step}` every `REPORT_STEPS=1000` steps. Uses Momentum optimizer with exponential LR decay (decay factor=1, so effectively constant at `1e-4`). Allocates 80% of GPU memory.
- **`recognizer.py`** — Inference. Model path and test file are hardcoded at the top of `detect()`. Outputs decoded text to `test_outputs3/{basename}.rnn.txt`.

### Key hyperparameters (all in `common.py`)

| Parameter | Value | Notes |
|---|---|---|
| `BATCH_SIZE` | 117 | Training batch size |
| `BATCHES` | 100 | Batches per epoch → `TRAIN_SIZE = 11700` |
| `num_hidden` | 256 | LSTM units (each direction) |
| `REPORT_STEPS` | 1000 | Steps between validation + checkpoint save |
| `num_epochs` | 1000000 | Effectively "train forever" |

`test_batches` and `test_batch_size` in `trainer2.py` must be set so that `test_batches × test_batch_size` does not exceed the number of entries in `valid.txt`.

### Expected directory layout at runtime

```
TLSTM/
├── data/
│   ├── train/   # PNG images + .txt transcriptions
│   ├── valid/
│   └── test/
├── models/      # Created by run2.sh; checkpoints land here
├── tf_logs/     # TensorBoard event files
├── train_widths.pickle
├── train.txt
├── valid.txt
└── test.txt
```

Each PNG must have a paired transcription file at the same path with the `.png` extension replaced by `.txt` (e.g., `data/train/foo.png` → `data/train/foo.txt`). The transcription is read as UTF-8 and reversed before encoding (RTL handling for Urdu).

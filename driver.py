import os

import torch
from generate import generate


from trainer import train
from dataset import FineWebStream
from tokenizer import PretrainedTokenizer
from llm import miniLLM

# Tokenizer
TOKENIZER_NAME = 'gpt2'  # any Hugging Face Hub model id with a tokenizer.json

# Dataset: streamed from the Hugging Face Hub, never downloaded in full
DATASET_REPO = 'HuggingFaceFW/fineweb'
DATASET_DIR = 'sample/10BT'   # folder of parquet files inside the repo (~14.9M rows)
VAL_ROWS = 2000               # held out for validation, never trained on

# LLM Parameters
CONTEXT_WINDOW = 256
EMBEDDING_LENGTH = 64

# Training parameters
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
NUM_EPOCHS = 1                # one epoch = every training row once

# Project directory on Google Drive (mount Drive first). Holds:
#   progress.json           epoch / row / step to resume from
#   epoch-<N>/latest.pt     overwritten every CHECKPOINT_EVERY steps
#   epoch-<N>/batch-<K>.pt  kept every MILESTONE_EVERY steps
#   epoch-<N>/final.pt      end of each epoch
PROJECT = "llm_pre_pt1"
PROJECT_DIR = '/content/drive/MyDrive/llm-checkpoints/' + PROJECT
CHECKPOINT_EVERY = 500
MILESTONE_EVERY = 50_000


tokenizer = PretrainedTokenizer(name=TOKENIZER_NAME)
data = FineWebStream(tokenizer, CONTEXT_WINDOW, repo=DATASET_REPO, data_dir=DATASET_DIR,
                     val_rows=VAL_ROWS,
                     index_cache=os.path.join(PROJECT_DIR, 'dataset_index.json'))
llm = miniLLM(CONTEXT_WINDOW, EMBEDDING_LENGTH, 4, len(tokenizer.stoi), 6)
train(llm, data, NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE, PROJECT_DIR,
      checkpoint_every=CHECKPOINT_EVERY, milestone_every=MILESTONE_EVERY)

torch.save(llm.state_dict(), PROJECT_DIR + '/model_state.pt')

generate(llm, tokenizer, " ", 200)



# Use below code to generate text after training is complete. Make sure to change the PROJECT_DIR to the correct path where the model checkpoints are saved.

import os, torch
from tokenizer import PretrainedTokenizer
from llm import miniLLM
from generate import generate
from trainer import load_progress, epoch_dir

PROJECT_DIR = '/content/drive/MyDrive/llm-checkpoints/llm_pre_pt1'
CONTEXT_WINDOW, EMBEDDING_LENGTH = 256, 64   # must match the training run

# Find the newest weights: this epoch's latest.pt, or the previous epoch's final.pt
progress = load_progress(os.path.join(PROJECT_DIR, 'progress.json'))
path = os.path.join(epoch_dir(PROJECT_DIR, progress['epoch']), 'latest.pt')
if not os.path.isfile(path):
    path = os.path.join(epoch_dir(PROJECT_DIR, progress['epoch'] - 1), 'final.pt')

tokenizer = PretrainedTokenizer(name='gpt2')
llm = miniLLM(CONTEXT_WINDOW, EMBEDDING_LENGTH, 4, len(tokenizer.stoi), 6)
state = torch.load(path, map_location='cpu')
llm.load_state_dict(state.get('model', state))   # works for new and old checkpoint formats
print(f"Loaded {path} (epoch {progress['epoch']}, row {progress['row']:,})")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(generate(llm, tokenizer, "The meaning of life is", max_new_tokens=200,
               temperature=0.8, device=device))
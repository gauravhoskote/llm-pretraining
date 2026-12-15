import json
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem
from torch.utils.data import Dataset


class LLMDataset(Dataset):
    """In-memory dataset over one token list (used for small files like input.txt)."""

    def __init__(self, tokens, context_window):
        # convert the WHOLE token list to one tensor ONCE, not one at a time
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.context_window = context_window

    def __len__(self):
        return len(self.tokens) - self.context_window - 1

    def __getitem__(self, idx):
        # slice directly from the single stored tensor -- no per-item torch.tensor() calls
        x = self.tokens[idx: idx + self.context_window]
        y = self.tokens[idx + 1: idx + self.context_window + 1]
        return x, y


class FineWebStream:
    """Streams a parquet dataset (e.g. FineWeb) from the Hugging Face Hub.

    Data is read one parquet row group (~1,000 rows) at a time, straight from the Hub.
    Each epoch visits every training row exactly once, in a shuffled order that is
    fully determined by (seed, epoch): the row groups are shuffled, and so are the rows
    inside each group. A row number is a position in that order, so training can resume
    at any row by jumping straight to the row group that contains it.

    A few row groups (picked with a fixed seed) are held out for validation and are
    never trained on.
    """

    def __init__(self, tokenizer, context_window, repo="HuggingFaceFW/fineweb",
                 data_dir="sample/10BT", val_rows=2000, index_cache=None, seed=0):
        self.tokenizer = tokenizer
        self.context_window = context_window
        self.seed = seed
        self.fs = HfFileSystem()
        self._files = {}

        # index[i] = [parquet path, row group number, rows in that group]
        self.index = self._load_index(repo, data_dir, index_cache)

        # Hold out enough randomly chosen row groups to cover val_rows rows.
        order = list(range(len(self.index)))
        random.Random(f"{seed}-validation").shuffle(order)
        self.val_groups, covered = [], 0
        while covered < val_rows:
            group = order[len(self.val_groups)]
            self.val_groups.append(group)
            covered += self.index[group][2]
        self.val_rows = val_rows

        held_out = set(self.val_groups)
        self.train_groups = [g for g in range(len(self.index)) if g not in held_out]
        self.train_rows = sum(self.index[g][2] for g in self.train_groups)
        self._val_batches = None

    # ------------------------------------------------------------------ reading

    def _load_index(self, repo, data_dir, cache_path):
        if cache_path and os.path.isfile(cache_path):
            with open(cache_path) as f:
                return json.load(f)

        print("Building row-group index from parquet metadata (one-time)...")
        index = []
        for path in sorted(self.fs.glob(f"datasets/{repo}/{data_dir}/*.parquet")):
            metadata = self._file(path).metadata
            index += [[path, g, metadata.row_group(g).num_rows]
                      for g in range(metadata.num_row_groups)]
        if not index:
            raise FileNotFoundError(f"No parquet files under datasets/{repo}/{data_dir}")

        if cache_path:
            if os.path.dirname(cache_path):
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(index, f)
        return index

    def _file(self, path):
        if path not in self._files:
            self._files[path] = pq.ParquetFile(self.fs.open(path, "rb"))
        return self._files[path]

    def _read_group(self, group, shuffle_seed=None):
        path, row_group, _ = self.index[group]
        attempts = 5
        for attempt in range(attempts):
            try:
                table = self._file(path).read_row_group(row_group, columns=["text"])
                break
            except Exception as error:  # network hiccups over a long run
                if attempt == attempts - 1:
                    raise
                wait = 5 * 2 ** attempt
                print(f"Reading {path} group {row_group} failed ({error}); retrying in {wait}s")
                self._files.pop(path, None)
                time.sleep(wait)
        texts = table.column("text").to_pylist()
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(texts)
        return texts

    def _epoch_order(self, epoch):
        order = list(self.train_groups)
        random.Random(f"{self.seed}-epoch-{epoch}").shuffle(order)
        return order

    def _train_text_groups(self, epoch, start_row):
        """Yields lists of texts in this epoch's order, beginning at start_row."""
        order = self._epoch_order(epoch)

        # Jump to the row group that contains start_row.
        i, position = 0, 0
        while i < len(order) and position + self.index[order[i]][2] <= start_row:
            position += self.index[order[i]][2]
            i += 1
        skip = start_row - position

        # Read the next row group in a background thread while this one is trained on.
        with ThreadPoolExecutor(max_workers=1) as pool:
            def fetch(j):
                if j >= len(order):
                    return None
                return pool.submit(self._read_group, order[j], f"{self.seed}-{epoch}-{order[j]}")

            future = fetch(i)
            while future is not None:
                texts = future.result()
                i += 1
                future = fetch(i)
                yield texts[skip:]
                skip = 0

    # ----------------------------------------------------------------- batching

    def _chunks(self, text_groups):
        """Packs documents into (x, y) chunks of context_window tokens.

        Documents are joined with the end-of-text token. Also yields how many rows have
        been fully used so far; a row that is only partly used counts as not done, so
        resuming repeats a few of its tokens rather than skipping any.
        """
        T = self.context_window
        eos = [] if self.tokenizer.eos_id is None else [self.tokenizer.eos_id]
        tokens, offset = [], 0       # offset = absolute position of tokens[0]
        row_ends = deque()           # absolute end position of each pending row
        total = emitted = rows_done = 0

        for texts in text_groups:
            for ids in self.tokenizer.encode_batch(texts):
                tokens.extend(ids)
                tokens.extend(eos)
                total += len(ids) + len(eos)
                row_ends.append(total)

            i = emitted - offset
            while len(tokens) - i >= T + 1:
                chunk = torch.tensor(tokens[i:i + T + 1], dtype=torch.long)
                i += T
                emitted += T
                while row_ends and row_ends[0] <= emitted:
                    row_ends.popleft()
                    rows_done += 1
                yield chunk[:-1], chunk[1:], rows_done
            tokens, offset = tokens[i:], emitted

    def train_batches(self, epoch, start_row, batch_size):
        """Yields (x, y, row): `row` is where to resume this epoch after training on the batch."""
        xs, ys = [], []
        for x, y, rows_done in self._chunks(self._train_text_groups(epoch, start_row)):
            xs.append(x)
            ys.append(y)
            if len(xs) == batch_size:
                yield torch.stack(xs), torch.stack(ys), start_row + rows_done
                xs, ys = [], []

    def val_batches(self, batch_size):
        """Batches of the held-out rows. Loaded on first use, then kept in memory."""
        if self._val_batches is None:
            texts = []
            for group in self.val_groups:
                texts += self._read_group(group)
            chunks = [(x, y) for x, y, _ in self._chunks([texts[:self.val_rows]])]
            self._val_batches = [
                (torch.stack([x for x, _ in chunks[i:i + batch_size]]),
                 torch.stack([y for _, y in chunks[i:i + batch_size]]))
                for i in range(0, len(chunks), batch_size)
            ]
        return self._val_batches

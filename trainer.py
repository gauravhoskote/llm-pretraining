import json
import os
import shutil
import time

import torch
import torch.nn as nn


def compute_loss(llm, features, labels, loss_fn, device):
    """Forward pass on one batch; returns the loss tensor. Shared by training and validation."""
    features = features.to(device)
    labels = labels.to(device)

    # --- forward pass: predict next token at every position at once ---
    logits = llm(features)   # (B, T, vocab_size)

    # --- reshape for cross-entropy: (N, vocab_size) vs (N,) ---
    return loss_fn(
        logits.reshape(-1, logits.size(-1)),   # (B*T, vocab_size)
        labels.reshape(-1),                     # (B*T,)
    )


def train_batch(llm, features, labels, optimizer, loss_fn, device):
    """Runs one optimisation step on a single batch and returns its loss."""
    loss = compute_loss(llm, features, labels, loss_fn, device)

    # --- backward pass: one backward call, update all weights ---
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def evaluate(llm, data, batch_size, loss_fn, device):
    """Average loss over the held-out validation rows."""
    llm.eval()
    total, batches = 0.0, 0
    with torch.no_grad():
        for features, labels in data.val_batches(batch_size):
            total += compute_loss(llm, features, labels, loss_fn, device).item()
            batches += 1
    llm.train()
    return total / batches if batches else float("nan")


# ---------------------------------------------------------------- progress + checkpoints

def new_progress(epoch=1):
    return {"epoch": epoch, "row": 0, "step": 0}


def load_progress(path):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return new_progress()


def _write_atomically(path, write):
    # Write to a temp file, then rename over the real one, so a crash mid-write
    # never leaves a half-written file behind.
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


def save_progress(path, progress):
    def write(tmp):
        with open(tmp, "w") as f:
            json.dump(progress, f, indent=2)
    _write_atomically(path, write)


def save_checkpoint(path, llm, optimizer, progress):
    state = {"model": llm.state_dict(), "optimizer": optimizer.state_dict(), **progress}
    _write_atomically(path, lambda tmp: torch.save(state, tmp))


def epoch_dir(project_dir, epoch):
    return os.path.join(project_dir, f"epoch-{epoch}")


def load_checkpoint(project_dir, progress, llm, optimizer, device):
    """Loads the checkpoint matching progress.json; returns its path, or None if there is none.

    Mid-epoch the weights are in epoch-<N>/latest.pt. At the very start of an epoch
    (row 0) that file doesn't exist yet, so the previous epoch's final.pt is used.
    """
    epoch = progress["epoch"]
    candidates = [os.path.join(epoch_dir(project_dir, epoch), "latest.pt")]
    if progress["step"] == 0:
        candidates.append(os.path.join(epoch_dir(project_dir, epoch - 1), "final.pt"))

    for path in candidates:
        if os.path.isfile(path):
            state = torch.load(path, map_location=device)
            if "model" in state:
                llm.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
            else:
                # Older checkpoints held only the model weights; the optimizer starts fresh.
                llm.load_state_dict(state)
                print(f"{path} is an older weights-only checkpoint; optimizer state starts fresh")
            return path
    return None


# --------------------------------------------------------------------------- training

def train(llm, data, num_epochs, lr, batch_size, project_dir,
          checkpoint_every=500, milestone_every=50_000):
    """Trains on `data` (a FineWebStream) and can resume after being stopped at any point.

    <project_dir>/progress.json holds the epoch, row and step to continue from.
    Every `checkpoint_every` steps: epoch-<N>/latest.pt (model + optimizer) is overwritten,
    then progress.json is updated.
    Every `milestone_every` steps: a copy is kept as epoch-<N>/batch-<step>.pt and the
    validation loss is printed.
    End of each epoch: epoch-<N>/final.pt is saved, validation loss printed, and
    progress.json moves to the next epoch.
    """
    os.makedirs(project_dir, exist_ok=True)
    progress_path = os.path.join(project_dir, "progress.json")
    progress = load_progress(progress_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    llm.to(device)
    optimizer = torch.optim.AdamW(llm.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    loaded = load_checkpoint(project_dir, progress, llm, optimizer, device)
    if loaded:
        print(f"Resumed from {loaded}")
    elif progress != new_progress():
        raise FileNotFoundError(
            f"{progress_path} says epoch {progress['epoch']}, row {progress['row']}, "
            f"but no matching checkpoint was found in {project_dir}"
        )
    else:
        print("No progress found, starting from scratch")

    print(f"Rows per epoch: {data.train_rows:,} (plus {data.val_rows:,} held out for validation)")
    print(f"Batch size: {batch_size}, device: {device}")

    while progress["epoch"] <= num_epochs:
        epoch = progress["epoch"]
        folder = epoch_dir(project_dir, epoch)
        os.makedirs(folder, exist_ok=True)
        latest_path = os.path.join(folder, "latest.pt")
        print(f"Epoch {epoch}/{num_epochs}: starting at row {progress['row']:,} (step {progress['step']:,})")

        llm.train()
        window_loss, window_steps, window_tokens, window_start = 0.0, 0, 0, time.time()

        for features, labels, row in data.train_batches(epoch, progress["row"], batch_size):
            loss = train_batch(llm, features, labels, optimizer, loss_fn, device)
            progress["step"] += 1
            progress["row"] = row

            window_loss += loss
            window_steps += 1
            window_tokens += features.numel()
            step = progress["step"]
            is_checkpoint = step % checkpoint_every == 0
            is_milestone = step % milestone_every == 0

            if is_checkpoint or is_milestone:
                tokens_per_sec = window_tokens / (time.time() - window_start)
                print(f"  epoch {epoch}, step {step:,}, row {row:,}/{data.train_rows:,} "
                      f"({100 * row / data.train_rows:.2f}%), train loss {window_loss / window_steps:.4f}, "
                      f"{tokens_per_sec:,.0f} tokens/s")

                # Weights first, then progress: if we crash in between, progress.json still
                # points at an older row, so we repeat a little data rather than skip any.
                save_checkpoint(latest_path, llm, optimizer, progress)
                save_progress(progress_path, progress)

                if is_milestone:
                    shutil.copyfile(latest_path, os.path.join(folder, f"batch-{step}.pt"))
                    val_loss = evaluate(llm, data, batch_size, loss_fn, device)
                    print(f"  milestone saved: batch-{step}.pt, val loss {val_loss:.4f}")

                window_loss, window_steps, window_tokens, window_start = 0.0, 0, 0, time.time()

        # ------------------- END OF EPOCH -------------------
        save_checkpoint(os.path.join(folder, "final.pt"), llm, optimizer, progress)
        val_loss = evaluate(llm, data, batch_size, loss_fn, device)
        print(f"Epoch {epoch}/{num_epochs} complete ({progress['step']:,} steps), val loss {val_loss:.4f}")

        progress = new_progress(epoch + 1)
        save_progress(progress_path, progress)

    print("Training complete")

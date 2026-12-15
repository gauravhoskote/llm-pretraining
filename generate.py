from torch.utils.data import Dataset, DataLoader, random_split
import torch
import torch.nn as nn
import torch.optim as optim

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100, temperature=1.0, device="cpu"):
    model.to(device)
    model.eval()

    token_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)  # (1, prompt_len)

    for _ in range(max_new_tokens):
        # crop to context_window -- position_embedding_table only has that many rows
        input_cropped = input_ids[:, -model.context_window:]

        # forward pass on the sequence so far
        logits = model(input_cropped)              # (1, T, vocab_size)

        # only care about the prediction at the LAST position
        next_token_logits = logits[0, -1, :] / temperature

        probs = torch.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)   # (1,)

        # append the new token, feed the longer sequence back in next loop
        input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

    generated_ids = input_ids[0].tolist()
    return tokenizer.decode(generated_ids)
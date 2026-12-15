from torch.utils.data import Dataset, DataLoader, random_split
import torch
import torch.nn as nn
import torch.optim as optim




class MultiHeadAttention(nn.Module):
    def __init__(self, context_window, num_heads, embedd_dim):
        super(MultiHeadAttention, self).__init__()
        self.context_window = context_window
        self.num_heads = num_heads
        self.embedd_dim = embedd_dim
        self.dk = embedd_dim // num_heads
        assert num_heads * self.dk == embedd_dim, "embedd_dim must be divisible by num_heads"

        # causal mask, precomputed once and reused every forward pass
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context_window, context_window)).view(1, 1, context_window, context_window)
        )

    def forward(self, Q, K, V, use_causal_mask = True):
        B,T,embedd_dim = Q.shape
        assert embedd_dim == self.embedd_dim, "embedd_dim must be equal to embedd_dim in MultiHeadAttention"

        # --- split into heads: (B, T, embedd_dim) -> (B, num_heads, T, dk) ---
        Q = Q.view(B, T, self.num_heads, self.dk).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.dk).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.dk).transpose(1, 2)

        # --- scaled dot-product attention scores ---
        # (B, num_heads, T, dk) @ (B, num_heads, dk, T) -> (B, num_heads, T, T)
        attn_scores = (Q @ K.transpose(-2, -1)) / (self.dk ** 0.5)

        # --- apply causal mask: block attention to future positions ---
        if use_causal_mask:
          attn_scores = attn_scores.masked_fill(
              self.causal_mask[:, :, :T, :T] == 0, float('-inf')
          )

        attn_weights = torch.softmax(attn_scores, dim=-1)   # (B, num_heads, T, T)

        # --- weighted sum of values ---
        attn_output = attn_weights @ V   # (B, num_heads, T, dk)

        # --- concatenate heads back together: (B, num_heads, T, dk) -> (B, T, embedd_dim) ---
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.embedd_dim)
        return attn_output, attn_weights

class LLMDecoder(nn.Module):
    """One decoder block: attention + FFN only. No embeddings, no output_head."""
    def __init__(self, context_window, embedd_dim, num_heads):
        super().__init__()
        self.multihead_attention = MultiHeadAttention(context_window, num_heads, embedd_dim)
        self.query = nn.Linear(embedd_dim, embedd_dim)
        self.key = nn.Linear(embedd_dim, embedd_dim)
        self.value = nn.Linear(embedd_dim, embedd_dim)
        self.proj = nn.Linear(embedd_dim, embedd_dim)

        d_ff = 4 * embedd_dim
        self.feed_forward = nn.Sequential(
            nn.Linear(embedd_dim, d_ff), nn.GELU(), nn.Linear(d_ff, embedd_dim)
        )
        self.norm1 = nn.LayerNorm(embedd_dim)
        self.norm2 = nn.LayerNorm(embedd_dim)

    def forward(self, x):
        normed = self.norm1(x) # B, T, emb
        Q, K, V = self.query(normed), self.key(normed), self.value(normed) # B, T, emb
        attn_out, _ = self.multihead_attention(Q, K, V, use_causal_mask=True)
        x = x + self.proj(attn_out)
        x = x + self.feed_forward(self.norm2(x))
        return x


class miniLLM(nn.Module):
    """Owns embeddings + stacks multiple LLMDecoder blocks + final output_head."""
    def __init__(self, context_window, embedd_dim, num_heads, vocab_size, num_layers=4):
        super().__init__()
        self.context_window = context_window
        self.token_embedding_table = nn.Embedding(vocab_size, embedd_dim)
        self.position_embedding_table = nn.Embedding(context_window, embedd_dim)

        self.decoders = nn.ModuleList([
            LLMDecoder(context_window, embedd_dim, num_heads) for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedd_dim)
        self.output_head = nn.Linear(embedd_dim, vocab_size)

    def forward(self, x, y=None):
        B, T = x.shape
        tok_emb = self.token_embedding_table(x) # B, T , embedd_dim
        pos_emb = self.position_embedding_table(torch.arange(T, device=x.device)) #  T , embedd_dim
        x = tok_emb + pos_emb

        for decoder in self.decoders:
            x = decoder(x)

        x = self.final_norm(x)
        logits = self.output_head(x)
        return logits
"""
The model, a small transformer in the style of Llama, written by hand.

Architecturally identical to the smolchess blog series ("Learning to pretrain
with chess", when you're GPU poor), so that checkpoints saved by its training
code ({"model": state_dict, ...}) load here as they are.

Each layer has an attention block and an MLP block, each preceded by an RMSNorm
and added back to its input (a residual connection). Positions are given by
rotary embeddings (RoPE), and the MLP is a SwiGLU. No biases. The base model
(width 128, 4 layers, 4 heads of 32) has 0.80M parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import VOCAB_SIZE

HEAD_SIZE = 32  # fixed: wider models have more heads


def rope(x):
    """
    Rotary position embedding, applied to the queries and keys of shape (batch, heads, length, HEAD_SIZE).
    The coordinates of each head are grouped in pairs (x1, x2), and each pair is rotated by an angle
    position * frequency. The score q.k then depends only on the distance between the two positions.
    """
    length = x.shape[2]
    frequencies = 10000 ** (-torch.arange(0, HEAD_SIZE, 2, device=x.device) / HEAD_SIZE)  # from 1 to 1/10000
    angles = torch.arange(length, device=x.device)[:, None] * frequencies                # (length, HEAD_SIZE / 2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Layer(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.heads = width // HEAD_SIZE
        self.attention_norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)  # queries, keys and values in one matrix multiplication
        self.attention_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width)
        hidden = 8 * width // 3  # so that the MLP has 8 width² parameters, like a GPT-2 MLP of hidden size 4 * width
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape

        # Attention. q, k, v: (batch, length, width) -> (batch, heads, length, HEAD_SIZE)
        q, k, v = self.qkv(self.attention_norm(x)).split(width, dim=-1)
        q, k, v = [t.view(batch, length, self.heads, HEAD_SIZE).transpose(1, 2) for t in (q, k, v)]
        q, k = rope(q), rope(k)
        # softmax(q k^T / sqrt(HEAD_SIZE)) v, where each token only sees itself and the tokens before it.
        # No other mask is needed: the padding is at the end of the games, so a real token never sees it.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(batch, length, width)
        x = x + self.attention_out(y)

        # MLP (SwiGLU)
        h = self.mlp_norm(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x


class Model(nn.Module):

    def __init__(self, width=128, layers=4, init_std=0.02):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        self.layers = nn.ModuleList([Layer(width) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(width)
        self.unembedding = nn.Linear(width, VOCAB_SIZE, bias=False)
        self.initialize(init_std)

    def initialize(self, std):
        """
        - Every matrix, the input embedding and the output layer included, is drawn from a normal distribution of
          standard deviation std, truncated at 3 standard deviations. By default std is 0.02, the usual value for
          language models.
        - The gains of the RMSNorms start at 1 (PyTorch's default).
        """
        for parameter in self.parameters():
            if parameter.dim() == 2:
                # a and b are the bounds of the values, not a number of standard deviations: PyTorch's default bounds,
                # -2 and 2, would truncate nothing at this scale
                nn.init.trunc_normal_(parameter, std=std, a=-3 * std, b=3 * std)

    def num_parameters(self):
        """The parameters counted in the FLOPs: all but the input embedding, which is a lookup in a table."""
        return sum(p.numel() for p in self.parameters()) - self.embedding.weight.numel()

    def forward(self, tokens):
        """tokens: (batch, length) -> logits of the next token: (batch, length, VOCAB_SIZE)"""
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.unembedding(self.final_norm(x))


def load_checkpoint(path, device="cpu"):
    """
    A model with the weights of a checkpoint.

    The smolchess checkpoints are {"model": state_dict, "step": ...} (with the optimizer state during training);
    a bare state_dict is accepted too. The width and the number of layers are read from the state_dict, so the
    sizes need not be passed around.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = data["model"] if isinstance(data, dict) and "model" in data else data
    width = state["embedding.weight"].shape[1]
    layers = len({key.split(".")[1] for key in state if key.startswith("layers.")})
    model = Model(width=width, layers=layers)
    model.load_state_dict(state)
    return model.to(device).eval()

"""
Attention building blocks used by freqait_modules.py.

    HarmonicSelfAttention    pre-norm transformer block (MHA + FFN, residual)   [N, L, D] -> [N, L, D]
                             (also used as the TransformerBlock of the part / temporal transformers)
    HarmonicAttentionPooling attention pooling over the token axis              [N, L, D] -> [N, D]
    PartAttentionPooling     attention pooling with confidence bias             [N, K, D] -> [N, D]
                             (PartGCNEncoder uses only its `attention` scorer)

Class and attribute names are kept so that existing checkpoints load unchanged.
"""
import torch
import torch.nn as nn


class HarmonicSelfAttention(nn.Module):
    """
    Input:  [N, H, D]
    Output: [N, H, D]
    """
    def __init__(self, dim=128, num_heads=4, dropout=0.1):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x):
        # x: [N, H, D]

        residual = x
        x_norm = self.norm(x)

        attn_out, _ = self.attention(
            x_norm,
            x_norm,
            x_norm
        )

        x = residual + self.dropout(attn_out)

        x = x + self.dropout(self.ffn(x))

        return x


class HarmonicAttentionPooling(nn.Module):
    """
    Input:  [N, H, D]
    Output: [N, D]
    """
    def __init__(self, dim=128):
        super().__init__()

        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, x):
        # x: [N, H, D]

        weights = self.score(x)
        weights = torch.softmax(weights, dim=1)

        # Weighted sum over harmonic dimension
        out = torch.sum(x * weights, dim=1)

        return out


class PartAttentionPooling(nn.Module):

    def __init__(self, dim=128):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, x, confidence):
        """
        x:
            [N, num_part_joints, D]
        confidence:
            [N, num_part_joints]
        output:
            [N, D]
        """

        scores = self.attention(x).squeeze(-1)
        scores = scores + torch.log(confidence.clamp(min=1e-6))
        weights = torch.softmax(scores, dim=1)
        out = torch.sum(x * weights.unsqueeze(-1), dim=1)

        return out

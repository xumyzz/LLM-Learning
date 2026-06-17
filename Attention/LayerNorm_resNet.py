import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from FeedForward import FeedForward


class LayerNorm(nn.Module):

    def __init__(self,d_model,eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta  = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):

        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True,unbiased=False)
        return self.gamma*(x-mean)/(std+self.eps) + self.beta

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model=512, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            # mask 需要广播到 (batch, 1, 1, seq_len) 或 (batch, 1, seq_len, seq_len)
            # 常见情况：mask shape 为 (batch, seq_len)，其中 0=padding, 1=有效
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)               # (batch, 1, seq_len, seq_len)
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.W_O(out)

class EncoderBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048,dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x,mask=None):
        attn_output = self.attn(x,mask)
        x = self.norm1(x+self.dropout(attn_output))

        ff_output = self.feed_forward(x)
        x = self.norm2(x+self.dropout(ff_output))

        return x


def main():
    # print("=" * 65)
    # print("第三步：验证 Layer Normalization + 残差连接")
    # print("=" * 65)
    #
    # x_norm = torch.randn(2,5,512)
    # ln = LayerNorm(512, eps=1e-6)
    # out_norm = ln(x_norm)
    # print(f"输入 均值范围: [{x_norm.mean(dim=-1).min():.3f}, {x_norm.mean(dim=-1).max():.3f}]")
    # print(f"LayerNorm 后均值: [{out_norm.mean(dim=-1).min():.6f}, {out_norm.mean(dim=-1).max():.6f}] (≈ 0)")
    # print(f"LayerNorm 后方差: [{out_norm.std(dim=-1).min():.4f}, {out_norm.std(dim=-1).max():.4f}] (≈ 1)")
    # print()
    #
    # sublayer_output = F.relu(x_norm)
    # print(sublayer_output)
    # output_with_residual = x_norm + sublayer_output
    # print("=" * 65)
    print("第四步：验证 Encoder Block")
    print("=" * 65)

    encoder_block = EncoderBlock(d_model=512, num_heads=8, d_ff=2048)
    x_block = torch.randn(2, 10, 512)  # batch=2, seq=10, d_model=512
    out_block = encoder_block(x_block)
    print(f"输入 shape:  {x_block.shape}")
    print(f"输出 shape:  {out_block.shape}")
    print(f"参数量:      {sum(p.numel() for p in encoder_block.parameters()):,}")
    print()
    attn_params = sum(p.numel() for p in encoder_block.attn.parameters())
    ffn_params = sum(p.numel() for p in encoder_block.feed_forward.parameters())
    print(f"  Attention 参数: {attn_params:,}  (4 × {512}² = {4 * 512 * 512:,})")
    print(f"  FFN 参数:       {ffn_params:,}  ({512}×{2048}×2 = {2 * 512 * 2048:,})")
    print(f"  LayerNorm 参数: 2 × {512} × 2 = {4 * 512:,}")
    print()
if __name__ == '__main__':
    main()
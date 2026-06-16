import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import SingleHeadAttention as SA

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model=512,num_heads=8,dropout=0.1):
        super().__init__()
        assert d_model%num_heads==0

        self.d_model=d_model
        self.num_heads=num_heads
        self.d_k=d_model//num_heads

        self.W_Q = nn.Linear(d_model,d_model)
        self.W_K = nn.Linear(d_model,d_model)
        self.W_V = nn.Linear(d_model,d_model)

        self.W_O = nn.Linear(d_model,d_model)

        self.dropout = nn.Dropout(dropout)


    def forward(self,x,mask=None):
        batch_size,seq_len,d_model=x.shape
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)


        Q=Q.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        K=K.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        V=V.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)

        attention_output,attention_weights =SA.scaled_dot_product_attention(Q,K,V,mask)

        attention_output =(
            attention_output
            .transpose(1,2)
            .contiguous()
            .view(batch_size,seq_len,d_model)
        )

        output = self.W_O(attention_output)

        return output,attention_weights

def main():
    print("=" * 60)
    print("第二步：验证 Multi-Head Attention")
    print("=" * 60)

    # 创建多头注意力模块
    mha = MultiHeadAttention(d_model=512, num_heads=8)

    # 模拟输入：1 个 batch，10 个 token，d_model=512
    x = torch.randn(1, 10, 512)

    output, attn_weights = mha(x)
    print(f"输入 x  shape: {x.shape}")
    print(f"输出 output shape: {output.shape}")
    print(f"注意力权重 shape: {attn_weights.shape}")
    print(f"每个 head: d_k = 512/8 = {mha.d_k}")
    print(f"参数量: {sum(p.numel() for p in mha.parameters()):,}")
    print()

if __name__ == "__main__":
    main()




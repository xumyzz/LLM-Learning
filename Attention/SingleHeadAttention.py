import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k =Q.size(-1)
    scores = torch.matmul(Q,K.transpose(-2,-1))
    scores = scores /math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask,float("-inf"))


    attention_weights=F.softmax(scores,dim=-1)

    output =torch.matmul(attention_weights,V)

    return output, attention_weights
def main():

    # 验证单头 Attention
    print("=" * 60)
    print("第一步：验证 Scaled Dot-Product Attention")
    print("=" * 60)

    Q=torch.randn(1,3,4)
    K=torch.randn(1,3,4)
    V=torch.randn(1,3,4)

    output,atten = scaled_dot_product_attention(Q,K,V)

    print(f"输入 Q shape: {Q.shape}")
    print(f"输入 K shape: {K.shape}")
    print(f"输入 V shape: {V.shape}")
    print(f"输出 output shape: {output.shape}")
    print(f"注意力权重 shape: {atten.shape}")
    print(f"\n注意力权重 (每行和为1):\n{atten}")
    print(f"\n验证第一行权重和: {atten[0, 0, :].sum().item():.4f}")
    print(f"验证第二行权重和: {atten[0, 1, :].sum().item():.4f}")
    print(f"验证第三行权重和: {atten[0, 2, :].sum().item():.4f}")

if __name__ == '__main__':
    main()
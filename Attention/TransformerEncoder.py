from FeedForward import FeedForward
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from PositionalEncoding import PositionalEncoding
from LayerNorm_resNet import EncoderBlock
class TransformerEncoder(nn.Module):
    def __init__(self,
                 vocab_size=30000,
                 d_model=512,
                 num_heads=8,
                 d_ff=2048,
                 num_layers=6,
                 max_len=5000,
                 dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size,d_model)
        self.d_model = d_model
        self.pos_encoding =PositionalEncoding(d_model,max_len,dropout)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model,num_heads,d_ff,dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self,token_ids,mask=None):

        x = self.embedding(token_ids)*math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x=layer(x,mask)

        x = self.norm(x)
        return x

def create_padding_mask(token_ids,pad_token_id=0):
    return (token_ids!= pad_token_id).unsqueeze(1).unsqueeze(2)

def main():
    print("=" * 65)
    print("第五步：完整 Transformer Encoder 端到端验证")
    print("=" * 65)
    print()

    encoder = TransformerEncoder(
        vocab_size=10000,
        d_model=512,
        num_heads=8,
        d_ff=2048,
        num_layers=2,
        max_len=512,
        dropout=0.1,
    )

    # 模拟输入：一个 batch 的两句话，每句 10 个 token
    input_ids = torch.randint(0, 10000, (2, 10))  # (batch=2, seq_len=10)
    print(f"输入 token ids shape: {input_ids.shape}")
    print(f"Token ids 示例: {input_ids[0].tolist()}")
    with torch.no_grad():
        output = encoder(input_ids)

    print(f"输出 shape:            {output.shape}")
    # 构造两个包含 token 42 但上下文不同的输入
    context_a = torch.tensor([1, 2, 3, 42, 5, 6, 7, 8, 9, 10]).unsqueeze(0)
    context_b = torch.tensor([100, 200, 300, 42, 500, 600, 700, 800, 900, 1000]).unsqueeze(0)

    with torch.no_grad():
        out_a = encoder(context_a)
        out_b = encoder(context_b)

    # 提取 token 42（位置 3）的表示
    vec_a = out_a[0, 3]  # (512,)
    vec_b = out_b[0, 3]  # (512,)

    cos_sim_context = F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item()
    euclidean_dist = torch.norm(vec_a - vec_b).item()

    print(f"token 42 在上下文 A 中的表示: vec_a[:5] = {vec_a[:5].tolist()}")
    print(f"token 42 在上下文 B 中的表示: vec_b[:5] = {vec_b[:5].tolist()}")
    print(f"余弦相似度: {cos_sim_context:.4f}")
    print(f"欧氏距离:   {euclidean_dist:.4f}")
    print()
    if cos_sim_context < 0.8:
        print(f">>> 验证通过！余弦相似度 {cos_sim_context:.4f}，同一 token 在不同上下文中表示不同 ✓")
    else:
        print(f">>> 相似度异常高 ({cos_sim_context:.4f})，可能是随机初始化巧合，建议重新运行")
    print()
    print("Padding mask 演示：")
    input_ids_padded = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])  # 0 = pad
    pad_mask = create_padding_mask(input_ids_padded)
    print(f"  token ids: {input_ids_padded.tolist()}")
    print(f"  padding mask shape: {pad_mask.shape}  # (batch, 1, 1, seq_len)")
    print(f"  mask 值: {pad_mask.int().tolist()}  # 1=有效, 0=padding")
    with torch.no_grad():
        out_padded = encoder(input_ids_padded, mask=pad_mask)
    print(f"  带 padding mask 的输出 shape: {out_padded.shape}")
    print(f"  padding 位置 (pos 3,4) 的 Attention 已被屏蔽，不影响有效 token")
    print()
if __name__ == "__main__":
    main()

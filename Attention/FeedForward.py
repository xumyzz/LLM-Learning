import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
class FeedForward(nn.Module):

    def __init__(self,d_model=512,d_ff=2048,dropout=0.1):

        super().__init__()
        self.linear1 = nn.Linear(d_model,d_ff)
        self.linear2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self,x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

def main():
    # ── 验证 FFN ──
    print("=" * 65)
    print("第二步：验证 Feed-Forward Network")
    print("=" * 65)

    ffn = FeedForward(d_model=512, d_ff=2048)
    x_test = torch.randn(2, 10, 512)
    out_ffn = ffn(x_test)
    print(f"输入 shape: {x_test.shape}")
    print(f"输出 shape: {out_ffn.shape}")
    print(f"隐藏层维度: 512 → 2048 → 512 (膨胀 4 倍)")
    print(f"FFN 参数量: {sum(p.numel() for p in ffn.parameters()):,}")
    print()

if __name__ == "__main__":
    main()
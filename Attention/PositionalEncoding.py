import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class PositionalEncoding(nn.Module):

    def __init__(self,d_model,max_len=5000,dropout=0.1):

        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position =torch.arange(0,max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len,d_model)

        pe[:,0::2] = torch.sin(position*div_term)
        pe[:,1::2] = torch.cos(position*div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer('pe',pe,persistent=False)

    def forward(self,x):

        x =x + self.pe[:,:x.size(1),:]
        return self.dropout(x)


def main():

     # ── 验证 Positional Encoding ──
    print("=" * 65)
    print("第一步：验证 Positional Encoding")
    print("=" * 65)
    print()

    # 创建位置编码模块
    pe_module = PositionalEncoding(d_model=16, max_len=100, dropout=0.0)
    pe_matrix = pe_module.pe.squeeze(0)[:20]  # 取前 20 个位置的编码 (20, 16)

    print("位置 0~3 的前 8 维编码值（观察 sin/cos 交替）：")
    print("     dim0(sin)  dim1(cos)  dim2(sin)  dim3(cos)  dim4(sin)  dim5(cos)  dim6(sin)  dim7(cos)")
    for pos in range(4):
        vals = [f"{pe_matrix[pos, d].item():+.3f}" for d in range(8)]
        print(f"pos={pos}: " + "  ".join(vals))

    print()
    print("关键观察：")
    print("  ① 偶数维是 sin，奇数维是 cos，严格交替")
    print('  ② 每个位置的值都是唯一的 —— 这就是"位置指纹"')

    # 可视化：用 ASCII 画前 20 个位置 × 前 8 维的热力图
    print()
    print("前 20 个位置 × 前 8 维的位置编码矩阵（ASCII 热力图）：")
    print("        dim0  dim1  dim2  dim3  dim4  dim5  dim6  dim7")
    for pos in range(20):
        row = f"pos{pos:2d}: "
        for d in range(8):
            val = pe_matrix[pos, d].item()
            if val > 0.5:
                row += " ██"
            elif val > 0:
                row += " ▓▓"
            elif val > -0.5:
                row += " ░░"
            else:
                row += "   "
        print(row)
    print("  解读：高频维度（左侧 dim0-1）变化剧烈——区分近邻位置")
    print("        低频维度（右侧 dim6-7）变化平缓——区分离得很远的位置")
    print()

    # 验证：不同类型的位置编码
    print("位置 5 和位置 10 的位置编码向量之间的余弦相似度：")
    cos_sim = F.cosine_similarity(pe_matrix[5:6], pe_matrix[10:11]).item()
    print(f"  cos_sim(pos5, pos10) = {cos_sim:.3f}  (差异较大，位置区分度好)")
    print()

if __name__ == "__main__":
    main()
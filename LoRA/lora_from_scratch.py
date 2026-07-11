# # -*- coding: utf-8 -*-
# """
# 从零手撕 LoRA — 原理 + 手写实现 + 对比实验
# ===========================================
# 基于论文《LoRA: Low-Rank Adaptation of Large Language Models》(Hu et al., 2021)
#
# 学习路线：
#   第一步：理解 LoRA 的核心思想 —— 什么是"低秩适应"
#   第二步：手写 LoRA Linear 层 —— 从公式到代码
#   第三步：手动注入 LoRA 到普通 MLP —— 验证效果
#   第四步：理解为什么 LoRA 能"省参数"——数学推导
#   第五步：常见面试问题 —— 你能答上来了
#
# 运行方式：python lora_from_scratch.py
# 依赖：torch
# """
#
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
#
# # ══════════════════════════════════════════════════════════════════════
# # 第一步：LoRA 的核心思想 —— 为什么"低秩适应"？
# # ══════════════════════════════════════════════════════════════════════
# #
# # 问题：全量微调需要更新整个 W (d×k 个参数)，对大模型（70B+）不可行。
# #
# # LoRA 的洞察（论文核心假设）：
# #   "模型适配下游任务时，权重的更新 ΔW 是低秩的。"
# #
# #   意思是：虽然 W 本身是 d×k 维的大矩阵，但微调时的改动 ΔW
# #   可以用两个小矩阵的乘积来近似：
# #
# #      ΔW = B × A
# #
# #   其中：
# #     B: d × r  (降维矩阵)
# #     A: r × k  (升维矩阵)
# #     r << min(d, k)  (r 通常取 4, 8, 16, 32)
# #
# # 前向传播：
# #   h = W₀x + ΔWx = W₀x + BAx
# #
# #   其中：W₀ 冻结（不更新），只训练 B 和 A。
# #
# # 参数量对比：
# #   全量微调：更新 d×k 个参数
# #   LoRA：    只更新 d×r + r×k = r(d+k) 个参数
# #
# #   当 r=16, d=4096, k=4096 时：
# #     全量：4096×4096 = 16,777,216  (~16.8M)
# #     LoRA：16×(4096+4096) = 131,072  (~0.13M)
# #     节省了 99.2% 的可训练参数！
# #
# # 训练完成后：
# #   W_final = W₀ + BA  ← 可以直接合并，推理零额外开销！
#
# print("=" * 65)
# print("第一步：理解 LoRA 核心思想")
# print("=" * 65)
# print()
#
# # 直观演示：大矩阵 = 两个小矩阵的乘积
# d, k, r = 4096, 4096, 16
#
# print(f"假设原始权重 W₀：{d} × {k} = {d*k:,} 个参数")
# print(f"LoRA 矩阵 B：{d} × {r} = {d*r:,} 个参数")
# print(f"LoRA 矩阵 A：{r} × {k} = {r*k:,} 个参数")
# print(f"LoRA 总参数：{d*r + r*k:,}  ({d*r + r*k} / {d*k} = {(d*r+r*k)/(d*k)*100:.2f}%)")
# print()
# print("关键洞察：ΔW = B(d×r) × A(r×k) 的秩最大为 r")
# print('  → LoRA 的假设：微调的"变化"可以用低秩矩阵近似')
# print('  → 就像一张照片可以用奇异值分解的前几个主成分来近似')
# print()
#
# # ══════════════════════════════════════════════════════════════════════
# # 第二步：手写 LoRA Linear 层
# # ══════════════════════════════════════════════════════════════════════
# #
# # 公式：
# #   h = W₀x + (α/r) · BAx
# #
# #   其中 α 是缩放因子（通常 α = r 或 α = 2r）
# #   α/r 的作用：当 r 增大时，自动调整 LoRA 贡献的幅度
# #   避免大 r 时 ΔW 过大导致的训练不稳定

class LoRALinear(nn.Module):
    """
    手写 LoRA 线性层 —— 替代普通的 nn.Linear

    用法：完全等价于 nn.Linear 的接口，但只在 LoRA 矩阵上训练
    """

    def __init__(self, in_features, out_features, r=8, alpha=16, dropout=0.0):
        """
        参数：
            in_features:  输入维度
            out_features: 输出维度
            r:            LoRA 秩（越小越省参数，越大越接近全量微调）
            alpha:        缩放因子（通常 = 2r，控制 LoRA 的贡献幅度）
            dropout:      LoRA dropout（论文建议在 A 之前加 dropout）
        """
        super().__init__()

        # ── 原始权重 W₀：冻结，不训练 ──
        self.linear = nn.Linear(in_features, out_features, bias=False)

        # ── LoRA 参数 ──
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r  # 缩放系数

        # ── 低秩矩阵 B 和 A ──
        # B: (out_features, r)，初始化全零
        # A: (r, in_features)，用 Kaiming 均匀初始化
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))

        # ── 初始化 A ──
        # 论文：A 用随机高斯初始化，B 用零初始化
        # 这样训练开始时 ΔW = BA = 0，输出 = W₀x（等于原始模型）
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # ── Dropout ──
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # ── 冻结原始权重 ──
        self.linear.weight.requires_grad = False

    def forward(self, x):
        # W₀x：原始模型输出（冻结）
        base_output = self.linear(x)

        # BAx：LoRA 修正
        # x: (batch, ..., in_features)
        # A: (r, in_features)  →  Ax: (batch, ..., r)
        # B: (out_features, r) →  BAx: (batch, ..., out_features)
        lora_output = (
            self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        ) * self.scaling

        return base_output + lora_output

    def merge(self):
        """
        将 LoRA 权重合并到原始权重中：W = W₀ + (α/r)·BA
        合并后可以删除 LoRA 参数，推理零额外开销
        """
        delta_W = (self.lora_B @ self.lora_A) * self.scaling
        self.linear.weight.data += delta_W
        # 合并后可以删除 LoRA 参数
        # del self.lora_A, self.lora_B
#
#
# # ── 验证 LoRALinear ──
# print("=" * 65)
# print("第二步：验证 LoRALinear 层")
# print("=" * 65)
# print()
#
# # 创建一个 LoRA 线性层
# d_in, d_out = 64, 128
# lora_layer = LoRALinear(d_in, d_out, r=4, alpha=8)
#
# # 统计参数
# total_params = sum(p.numel() for p in lora_layer.parameters())
# trainable_params = sum(p.numel() for p in lora_layer.parameters() if p.requires_grad)
# frozen_params = total_params - trainable_params
#
# print(f"LoRALinear({d_in}, {d_out}, r=4):")
# print(f"  原始权重 W₀:    {d_out}×{d_in} = {d_out * d_in:,} 参数 (冻结)")
# print(f"  LoRA B:         {d_out}×{lora_layer.r} = {d_out * lora_layer.r} 参数 (可训练)")
# print(f"  LoRA A:         {lora_layer.r}×{d_in} = {lora_layer.r * d_in} 参数 (可训练)")
# print(f"  总参数:         {total_params:,}")
# print(f"  可训练:         {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
# print()
#
# # 前向传播验证
# x_test = torch.randn(2, 10, d_in)
# out_test = lora_layer(x_test)
# print(f"  input shape:  {x_test.shape}")
# print(f"  output shape: {out_test.shape}")
# print()
#
# # 验证：合并前后的输出应该一致
# out_before_merge = lora_layer(x_test).clone()
# lora_layer.merge()
# out_after_merge = lora_layer(x_test)
# diff = (out_before_merge - out_after_merge).abs().max().item()
# print(f"  合并后与合并前的最大差异: {diff:.10f} (应为 0)")
# print()

# ══════════════════════════════════════════════════════════════════════
# 第三步：手动注入 LoRA 到一个简单 MLP —— 对比全量微调
# ══════════════════════════════════════════════════════════════════════
print("=" * 65)
print("第三步：全量微调 vs LoRA —— 同任务对比")
print("=" * 65)
print()

# 构造一个简单任务：学习函数 y = f(x, θ*)
# 我们先用一个"预训练"MLP 算 baseline，再分别用全量和 LoRA 微调


class SimpleMLP(nn.Module):
    """玩具 MLP：2 个隐藏层"""
    def __init__(self, d=64):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.fc3 = nn.Linear(d, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


# ── Step 1：创建"预训练"模型（随机初始化，等效于 pretrained）──
torch.manual_seed(42)
pretrained_model = SimpleMLP(d=64)
pretrained_state = {k: v.clone() for k, v in pretrained_model.state_dict().items()}

# ── Step 2：生成"新任务"数据 ──
torch.manual_seed(123)
N = 500
X = torch.randn(N, 64)
true_weights = torch.randn(64)
Y = torch.sigmoid(X @ true_weights + 0.1 * torch.randn(N))
Y_binary = (Y > 0.5).float()

X_train, Y_train = X[:400], Y_binary[:400]
X_test, Y_test = X[400:], Y_binary[400:]


def evaluate(model, X, Y):
    with torch.no_grad():
        preds = (torch.sigmoid(model(X)) > 0.5).float()
        acc = (preds == Y).float().mean().item()
    return acc


def train_one_epoch(model, X, Y, optimizer, epochs=200, verbose=False):
    """训练一个 epoch，返回测试准确率列表"""
    accs = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(X), Y)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            acc = evaluate(model, X_test, Y_test)
            accs.append((epoch + 1, acc))
            if verbose:
                print(f"    Epoch {epoch+1}/{epochs}: Loss={loss.item():.4f}, Test Acc={acc:.4f}")
    return accs


print("Baseline（预训练模型，不做微调）:")
base_acc = evaluate(pretrained_model, X_test, Y_test)
print(f"  测试准确率: {base_acc:.4f}  (≈随机猜测 0.5)")
print()

# ── Step 3：全量微调 ──
print("方案 A：全量微调（更新所有参数）")
model_full = SimpleMLP(d=64)
model_full.load_state_dict(pretrained_state)
optimizer_full = torch.optim.Adam(model_full.parameters(), lr=0.001)
accs_full = train_one_epoch(model_full, X_train, Y_train, optimizer_full, epochs=200, verbose=False)

n_full_params = sum(p.numel() for p in model_full.parameters() if p.requires_grad)
print(f"  可训练参数: {n_full_params:,}")
print(f"  最终测试准确率: {accs_full[-1][1]:.4f}")
print()

# ── Step 4：LoRA 微调 ──
print("方案 B：LoRA 微调（只训练低秩矩阵 A 和 B）")

# 手动把 fc1 和 fc2 替换为 LoRA 版本
class LoRAMLP(nn.Module):
    """把 SimpleMLP 的 fc1 和 fc2 替换为 LoRALinear"""
    def __init__(self, d=64, r=4, alpha=8):
        super().__init__()
        self.fc1 = LoRALinear(d, d, r=r, alpha=alpha)
        self.fc2 = LoRALinear(d, d, r=r, alpha=alpha)
        self.fc3 = nn.Linear(d, 1)  # 最后一层全量微调

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


model_lora = LoRAMLP(d=64, r=4, alpha=8)
# 载入预训练权重到 W₀
with torch.no_grad():
    model_lora.fc1.linear.weight.copy_(pretrained_state['fc1.weight'])
    model_lora.fc2.linear.weight.copy_(pretrained_state['fc2.weight'])
    model_lora.fc3.weight.copy_(pretrained_state['fc3.weight'])
    model_lora.fc3.bias.copy_(pretrained_state['fc3.bias'])

optimizer_lora = torch.optim.Adam(model_lora.parameters(), lr=0.001)
accs_lora = train_one_epoch(model_lora, X_train, Y_train, optimizer_lora, epochs=200, verbose=False)

n_lora_params = sum(p.numel() for p in model_lora.parameters() if p.requires_grad)
print(f"  可训练参数（全量: {n_full_params}, LoRA: {n_lora_params}，"
      f"节省 {(1-n_lora_params/n_full_params)*100:.1f}%）")
print(f"  最终测试准确率: {accs_lora[-1][1]:.4f}")
print()

# ── 对比 ──
print("═" * 40)
print("对比总结：")
print(f"  Baseline (不微调):   {base_acc:.4f}")
print(f"  全量微调:            {accs_full[-1][1]:.4f}  ({n_full_params:,} 参数)")
print(f"  LoRA (r=4):          {accs_lora[-1][1]:.4f}  ({n_lora_params} 参数)")
print()
print("关键发现：")
print("  LoRA 用 {:.1f}% 的参数达到了全量微调相近甚至更好的效果".format(
    n_lora_params / n_full_params * 100))
print('  这说明微调的"变化"确实可以用低秩矩阵来近似！')
print()
#
# ══════════════════════════════════════════════════════════════════════
# 第四步：不同 r 值的效果对比
# ══════════════════════════════════════════════════════════════════════
print("=" * 65)
print("第四步：不同 LoRA 秩（r）的效果对比")
print("=" * 65)
print()

r_values = [1, 2, 4, 8, 16,32]
results = {}

for r_val in r_values:
    model_r = LoRAMLP(d=64, r=r_val, alpha=2*r_val)
    with torch.no_grad():
        model_r.fc1.linear.weight.copy_(pretrained_state['fc1.weight'])
        model_r.fc2.linear.weight.copy_(pretrained_state['fc2.weight'])
        model_r.fc3.weight.copy_(pretrained_state['fc3.weight'])
        model_r.fc3.bias.copy_(pretrained_state['fc3.bias'])

    n_params = sum(p.numel() for p in model_r.parameters() if p.requires_grad)
    optimizer_r = torch.optim.Adam(model_r.parameters(), lr=0.001)
    accs_r = train_one_epoch(model_r, X_train, Y_train, optimizer_r, epochs=200, verbose=False)
    results[r_val] = (accs_r[-1][1], n_params)
    print(f"  r={r_val:2d}: Acc={accs_r[-1][1]:.4f}, 可训练参数={n_params}")

print()
print("规律：r 越大，表达能力越强，但参数量也线性增长")
print("  实际应用中 r=8 或 r=16 是常用的平衡点")
print()
#
# # ══════════════════════════════════════════════════════════════════════
# # 第五步：LoRA 的常见面试问题 & 答案
# # ══════════════════════════════════════════════════════════════════════
# print("=" * 65)
# print("第五步：LoRA 面试常见问题")
# print("=" * 65)
# print("""
# Q1: LoRA 为什么叫"低秩适应"？
# A: 因为微调时的权重更新 ΔW = B×A，而 B(d×r)×A(r×k) 的秩 ≤ r，
#    r 远小于 d 和 k，所以 ΔW 是"低秩"的。论文的核心假设就是：
#    模型在下游任务上的适配只需要在低秩子空间中进行。
#
# Q2: LoRA 的 α 和 r 分别控制什么？
# A: r 控制低秩矩阵的"宽度"，决定表达能力的上限。
#    α 控制 LoRA 贡献的"幅度"（实际缩放 = α/r）。
#    通常 α = 2r，这样当 r 加倍时，缩放系数不变。
#
# Q3: 为什么 A 用随机初始化，B 用零初始化？
# A: 训练开始时 ΔW = B×A = 0×A = 0，模型输出 = W₀x，
#    等于不做任何修改，避免训练初期破坏预训练知识。
#    A 随机初始化确保不同权重学到不同的"方向"。
#
# Q4: LoRA 一般加在哪些层上？
# A: 论文只加在 Attention 的 Q 和 V 投影上（W_Q 和 W_V）。
#    后来的实践证明 K 和 FFN 也可以加，效果更好。
#    一般"Attack on all linear layers"是默认做法。
#
# Q5: LoRA 推理时有什么开销？
# A: 理论上有额外开销（需要计算 BAx）。
#    但训练完成后可以把 ΔW 合并回 W₀：W = W₀ + (α/r)·BA。
#    合并后和原始模型完全一样，推理零额外开销！
#
# Q6: QLoRA 和 LoRA 的区别？
# A: QLoRA = LoRA + 4-bit 量化。在 LoRA 基础上把 W₀ 量化到 4-bit，
#    进一步降低显存占用。用 QLoRA 可以在单卡 24GB 上微调 65B 模型。
#
# Q7: LoRA 和你学的全量微调比，各有什么优劣势？
# A:
#    ┌──────────┬──────────────┬──────────────┐
#    │          │   全量微调    │    LoRA      │
#    ├──────────┼──────────────┼──────────────┤
#    │ 参数量   │ 全部 110M     │ ~0.3M (r=4)  │
#    │ 显存     │ ~8GB (base)  │ ~3GB (base)  │
#    │ 性能     │ 天花板更高    │ 接近全量      │
#    │ 多任务   │ 每个任务一个  │ 每个任务一个  │
#    │          │ 完整模型 (1GB) │ adapter (3MB)│
#    │ 适用场景 │ 有足够资源     │ 大模型/多任务  │
#    └──────────┴──────────────┴──────────────┘
# """)
#
# print("手撕完成！核心收获：")
# print("  1. 你能从零写 LoRALinear 了")
# print("  2. 你理解了 ΔW = BA 的数学含义")
# print("  3. 你看到了 LoRA 用极少参数逼近全量微调的效果")
# print("  4. 你能回答上面 7 个面试问题了")
# print()
# print("下一步：用 PEFT 库在真实 BERT 上跑 LoRA → 看下一个脚本")

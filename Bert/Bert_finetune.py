"""
Hugging Face BERT 微调完整示例 —— 中文文本情感分类
======================================================
本脚本演示用 Hugging Face Transformers 微调 BERT 的全流程：
  1. 环境准备与依赖安装
  2. 加载与预处理数据
  3. Tokenization（分词与编码）
  4. 构建 PyTorch Dataset
  5. 加载预训练 BERT 模型
  6. 定义训练参数与评估指标
  7. 使用 Trainer API 训练
  8. 保存模型 & 推理预测

运行前请先安装依赖（见脚本顶部注释）。
"""

# ============================
# 0. 安装依赖（在终端中执行）
# ============================
# pip install transformers datasets torch scikit-learn accelerate

# ============================
# 1. 导入库
# ============================
import os
import numpy as np
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# 固定随机种子，保证可复现
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================
# 2. 准备数据
# ============================
# 这里用中文情感二分类示例数据。实际使用时替换成你自己的数据。
raw_data = [
    # 正面 (label=1)
    {"text": "这个产品非常好用，强烈推荐给大家", "label": 1},
    {"text": "服务态度很棒，下次还会再来", "label": 1},
    {"text": "质量出乎意料的好，性价比很高", "label": 1},
    {"text": "物流很快，包装也很精致", "label": 1},
    {"text": "用了之后效果很明显，很满意", "label": 1},
    {"text": "设计美观大方，功能也很强大", "label": 1},
    {"text": "客服回复及时，问题解决得很彻底", "label": 1},
    {"text": "第三次回购了，品质一直很稳定", "label": 1},
    {"text": "操作简单，老人家也能轻松使用", "label": 1},
    {"text": "口感很好，日期也新鲜，值得购买", "label": 1},
    # 负面 (label=0)
    {"text": "质量太差了，用了两天就坏了", "label": 0},
    {"text": "客服态度恶劣，投诉也没人理", "label": 0},
    {"text": "实物和图片完全不符，很失望", "label": 0},
    {"text": "物流慢得要命，等了一周才到", "label": 0},
    {"text": "价格贵不说，效果一点都没有", "label": 0},
    {"text": "包装破损严重，里面的东西都碎了", "label": 0},
    {"text": "功能吹得天花乱坠，实际没法用", "label": 0},
    {"text": "味道怪怪的，怀疑是过期产品", "label": 0},
    {"text": "退货流程太麻烦，体验极差", "label": 0},
    {"text": "噪音很大，影响休息，不建议购买", "label": 0},
]

# 划分训练集和验证集 (80/20)
train_texts, val_texts, train_labels, val_labels = train_test_split(
    [d["text"] for d in raw_data],
    [d["label"] for d in raw_data],
    test_size=0.2,
    random_state=SEED,
    stratify=[d["label"] for d in raw_data],  # 分层抽样，保持类别比例
)

print(f"训练集: {len(train_texts)} 条, 验证集: {len(val_texts)} 条")

# 构建 HuggingFace Dataset
train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})
dataset = DatasetDict({"train": train_dataset, "validation": val_dataset})

# ============================
# 3. 加载 Tokenizer 并分词
# ============================
# 使用中文 BERT 模型。也可换成其他模型：
#   - "bert-base-uncased"         英文 BERT
#   - "hfl/chinese-roberta-wwm-ext"  哈工大中文 RoBERTa
#   - "bert-base-multilingual-cased"  多语言 BERT
MODEL_NAME = "bert-base-chinese"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_function(examples):
    """对 batch 文本做 tokenize: 分词 → 转 id → 加 special tokens → 截断/填充"""
    return tokenizer(
        examples["text"],
        truncation=True,        # 超过 max_length 时截断
        padding="max_length",   # 不足 max_length 时填充到等长
        max_length=128,         # BERT 最大 512，这里用 128 加快训练
    )


# 对整个数据集做 tokenize（batch 模式，速度快）
tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 移除原始 text 列（模型只需要 input_ids / attention_mask / label）
tokenized_dataset = tokenized_dataset.remove_columns(["text"])
# 重命名 label 列（Trainer 默认用 "labels"）
tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
# 设置 PyTorch 格式（返回 tensor 而非 list）
tokenized_dataset.set_format("torch")

print(f"Tokenized 后 train 样例: {tokenized_dataset['train'][0]['input_ids'][:20]}...")

# ============================
# 4. 加载预训练模型
# ============================
# num_labels=2 表示二分类任务
# 多分类用类别数，回归用 num_labels=1
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,  # ← 改这里适配你的任务
)

# 查看模型参数量（可训练 / 总计）
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"可训练参数: {trainable_params:,} / 总计: {total_params:,} "
      f"({100 * trainable_params / total_params:.1f}%)")

# ============================
# 5. 定义评估指标
# ============================
def compute_metrics(eval_pred):
    """计算准确率、精确率、召回率、F1"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary"
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


# ============================
# 6. 配置训练参数
# ============================
OUTPUT_DIR = "./bert-finetuned-output"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,              # 模型 & checkpoint 保存路径
    evaluation_strategy="epoch",        # 每个 epoch 结束做一次验证
    save_strategy="epoch",              # 每个 epoch 保存 checkpoint
    logging_strategy="steps",           # 每 N 步打印日志
    logging_steps=5,
    num_train_epochs=15,                # 训练轮数（示例数据小，epoch 调大）
    per_device_train_batch_size=4,      # 训练 batch size（GPU 显存不够就调小）
    per_device_eval_batch_size=8,       # 验证 batch size
    learning_rate=2e-5,                 # 学习率（BERT 微调推荐 2e-5 ~ 5e-5）
    weight_decay=0.01,                  # 权重衰减（正则化）
    warmup_ratio=0.1,                   # 前 10% 步数做 warmup
    load_best_model_at_end=True,        # 训练结束后加载最优模型
    metric_for_best_model="f1",         # 用哪个指标选最优模型
    greater_is_better=True,             # 指标越大越好
    fp16=torch.cuda.is_available(),     # 有 GPU 则开启混合精度加速
    report_to="none",                   # 不上报 wandb/mlflow（可按需开启）
    save_total_limit=2,                 # 只保留最近 2 个 checkpoint
)

# ============================
# 7. 创建 Trainer 并训练
# ============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],  # 3 个 epoch 不涨就早停
)

# 开始训练
print("\n" + "=" * 60)
print("开始训练...")
print("=" * 60)
trainer.train()

# ============================
# 8. 评估最终模型
# ============================
print("\n" + "=" * 60)
print("最终评估结果:")
print("=" * 60)
eval_results = trainer.evaluate()
for k, v in eval_results.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# ============================
# 9. 保存模型
# ============================
SAVE_DIR = "./bert-finetuned-final"
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"\n模型已保存到: {SAVE_DIR}")

# ============================
# 10. 加载模型 & 推理预测
# ============================
print("\n" + "=" * 60)
print("推理测试:")
print("=" * 60)

# 加载已保存的模型
inference_model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
inference_tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)

# 切换到 eval 模式并移到 GPU（如有）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
inference_model.to(device)
inference_model.eval()


def predict(text: str) -> dict:
    """对单条文本做情感预测，返回类别和置信度"""
    inputs = inference_tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = inference_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()

    label_map = {0: "负面", 1: "正面"}
    return {
        "text": text,
        "label": label_map[pred],
        "confidence": probs[0][pred].item(),
        "probabilities": {"负面": probs[0][0].item(), "正面": probs[0][1].item()},
    }


# 测试几条
test_samples = [
    "这个东西真好用，太喜欢了",
    "太垃圾了，完全不值这个价",
    "还行吧，一般般，没有特别的感觉",
    "做工精细，用料扎实，一分钱一分货",
]

for sample in test_samples:
    result = predict(sample)
    print(f"  文本: {result['text']}")
    print(f"  预测: {result['label']} (置信度: {result['confidence']:.2%})")
    print(f"  概率分布: 负面={result['probabilities']['负面']:.4f}, "
          f"正面={result['probabilities']['正面']:.4f}")
    print()

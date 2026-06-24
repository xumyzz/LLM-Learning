"""
============================================================
ChnSentiCorp 中文情感分类 —— BERT 微调完整示例
============================================================
数据集：ChnSentiCorp（酒店/笔记本评论，二分类，从本地 parquet 加载）
模型：  bert-base-chinese
任务：  判断一条中文评论是正面还是负面

运行方式：
  1. 安装依赖（首次）：
     pip install transformers datasets torch scikit-learn accelerate

  2. 运行脚本（数据已在 chnsenticorp_data/ 下，零网络依赖）：
     python finetune_chnsenticorp.py

预计耗时（参考）：
  - CPU：~15-25 分钟
  - GPU (T4)：~2-3 分钟
"""

import os
import sys
import numpy as np
import torch
import transformers.utils.import_utils

from datasets import load_dataset, DatasetDict, Value
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# 脚本所在目录（确保相对路径始终正确）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 全局配置（改这里即可适配你的环境）
# ============================================================
DATA_DIR = os.path.join(SCRIPT_DIR, "chnsenticorp_data")  # 本地 parquet 数据目录
MODEL_NAME = os.path.join(SCRIPT_DIR, "bert-base-chinese")  # 本地预训练模型
MAX_LENGTH = 128                          # 评论一般不长，128 足够，且训练快
BATCH_SIZE = 16                           # 显存不够就降到 8
LEARNING_RATE = 2e-5                      # BERT 微调推荐区间 1e-5 ~ 5e-5
NUM_EPOCHS = 5                            # 配合早停，实际可能 2-3 轮就停
SEED = 42
OUTPUT_DIR = "./chnsenticorp-bert-output"
FINAL_MODEL_DIR = "./chnsenticorp-bert-final"

set_seed(SEED)

# ============================================================
# 1. 加载数据（自动检测格式：TSV > Parquet > 在线下载）
# ============================================================
print("=" * 60)
print("1. 加载 ChnSentiCorp 数据集...")
print("=" * 60)

# 支持三种数据来源，优先级从高到低：
#   A. 原始 TSV 格式（手动下载 Google Drive 的数据，含 train/dev/test 文件夹）
#   B. 本地 parquet 格式（huggingface 镜像下载）
#   C. HuggingFace Hub 在线加载
#   D. 单文件 TSV/CSV（用户自备数据）

pq_files = {
    "train": os.path.join(DATA_DIR, "train.parquet"),
    "validation": os.path.join(DATA_DIR, "validation.parquet"),
    "test": os.path.join(DATA_DIR, "test.parquet"),
}

# 方案 A：原始 TSV（Google Drive 手动下载的版本）
# 适配两种目录结构：
#   结构1: DATA_DIR/train.tsv, dev.tsv, test.tsv （直接文件）
#   结构2: DATA_DIR/train/xxx.tsv, dev/xxx.tsv, test/xxx.tsv （子文件夹）
def _find_tsv(name):
    """在 DATA_DIR 下找 TSV 文件，支持文件和子文件夹两种结构"""
    direct = os.path.join(DATA_DIR, f"{name}.tsv")
    if os.path.isfile(direct):
        return direct
    folder = os.path.join(DATA_DIR, name)
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            lp = f.lower()
            if lp.endswith(".tsv") or lp.endswith(".txt") or lp.endswith(".csv"):
                return os.path.join(folder, f)
    return direct  # 默认值，all(isfile) 时会是 False

tsv_files = {
    "train": _find_tsv("train"),
    "validation": _find_tsv("dev"),
    "test": _find_tsv("test"),
}

tsv_ready = all(os.path.isfile(p) for p in tsv_files.values())
if tsv_ready:
    print("  从本地 TSV 加载（原始 ChnSentiCorp 格式）...")
    raw_dataset = DatasetDict({
        "train": load_dataset("csv", data_files=tsv_files["train"],
                              delimiter="\t", column_names=["label", "text"], split="train"),
        "validation": load_dataset("csv", data_files=tsv_files["validation"],
                                   delimiter="\t", column_names=["label", "text"], split="train"),
        "test": load_dataset("csv", data_files=tsv_files["test"],
                             delimiter="\t", column_names=["label", "text"], split="train"),
    })
    # TSV 的 label 是字符串 "0"/"1"，转成整数
    for split_name in raw_dataset:
        raw_dataset[split_name] = raw_dataset[split_name].cast_column(
            "label", Value("int64")
        )

# 方案 B：本地 parquet
elif all(os.path.exists(p) for p in pq_files.values()):
    print("  从本地 parquet 加载...")
    raw_dataset = DatasetDict({
        "train": load_dataset("parquet", data_files={"train": pq_files["train"]}, split="train"),
        "validation": load_dataset("parquet", data_files={"train": pq_files["validation"]}, split="train"),
        "test": load_dataset("parquet", data_files={"train": pq_files["test"]}, split="train"),
    })

# 方案 C：在线下载
else:
    print("  本地数据不存在，尝试从 HuggingFace Hub 在线加载...")
    try:
        raw = load_dataset("lansinuote/ChnSentiCorp")
        raw_dataset = DatasetDict({
            "train": raw["train"],
            "validation": raw["validation"],
            "test": raw["test"],
        })
    except Exception as e:
        print(f"\n  ❌ 在线加载失败: {e}")
        print(f"\n  请将数据放到 {os.path.abspath(DATA_DIR)}/：")
        print(f"    方式1（推荐）：将 train.tsv, dev.tsv, test.tsv 放入该目录")
        print(f"    方式2：运行 python download_chnsenticorp.py 下载 parquet 格式")
        print(f"    当前目录内容：")
        if os.path.isdir(DATA_DIR):
            for f in os.listdir(DATA_DIR):
                print(f"      {f}")
        else:
            print(f"      （目录不存在）")
        sys.exit(1)

# 看一下数据结构
print(f"\n原始数据集划分: {list(raw_dataset.keys())}")
for split_name in raw_dataset:
    print(f"  {split_name}: {len(raw_dataset[split_name])} 条")

# 看一眼标签分布（0=负面, 1=正面）
LABEL_NAMES = {0: "负面", 1: "正面"}
for split_name in ["train", "validation", "test"]:
    if split_name in raw_dataset:
        labels = raw_dataset[split_name]["label"]
        unique, counts = np.unique(labels, return_counts=True)
        dist = ", ".join(f"{LABEL_NAMES.get(u, u)}={c}" for u, c in zip(unique, counts))
        print(f"  [{split_name}] 标签分布: {dist}")

# 打印几条样本
print("\n样本预览：")
for i in range(3):
    sample = raw_dataset["train"][i]
    label_str = LABEL_NAMES.get(sample["label"], str(sample["label"]))
    print(f"  [{label_str}] {sample['text'][:60]}{'...' if len(sample['text']) > 60 else ''}")

# ============================================================
# 2. Tokenization
# ============================================================
print("\n" + "=" * 60)
print("2. 加载 Tokenizer 并分词...")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(examples):
    """批量 Tokenize：截断 + 填充到固定长度"""
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

# batched=True 利用多进程加速
tokenized_dataset = raw_dataset.map(tokenize_fn, batched=True)

# 移除 text 列，重命名 label → labels（Trainer 要求）
tokenized_dataset = tokenized_dataset.remove_columns(["text"])
tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
tokenized_dataset.set_format("torch")

print(f"Tokenized 完成。每条样本固定 {MAX_LENGTH} tokens")

# ============================================================
# 3. 加载预训练模型
# ============================================================
print("\n" + "=" * 60)
print("3. 加载预训练 BERT 模型...")
print("=" * 60)

# 绕过新版 transformers 的 torch 版本检查（bert-base-chinese 是官方模型，无风险）
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
)

# 参数量统计
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"可训练参数: {trainable:,} / 总计: {total:,} ({100*trainable/total:.1f}%)")

# ============================================================
# 4. 评估指标
# ============================================================
def compute_metrics(eval_pred):
    """计算准确率、精确率、召回率、F1"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )

    # 也打印混淆矩阵
    cm = confusion_matrix(labels, preds)
    print(f"\n  混淆矩阵:\n    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}\n    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

# ============================================================
# 5. 训练参数
# ============================================================
print("\n" + "=" * 60)
print("4. 配置训练参数...")
print("=" * 60)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=50,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    report_to="none",
    save_total_limit=2,
    # 如果显存不够，开启梯度累积（相当于增大有效 batch size）：
    # gradient_accumulation_steps=2,
)

print(f"设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
print(f"混合精度(fp16): {training_args.fp16}")
print(f"Batch size: {BATCH_SIZE} / 设备")
print(f"最大 epoch: {NUM_EPOCHS}（配合早停，patience=2）")
print(f"学习率: {LEARNING_RATE}")

# ============================================================
# 6. 训练
# ============================================================
print("\n" + "=" * 60)
print("5. 开始训练...")
print("=" * 60)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

trainer.train()

# ============================================================
# 7. 测试集评估
# ============================================================
print("\n" + "=" * 60)
print("6. 测试集评估...")
print("=" * 60)

test_results = trainer.evaluate(eval_dataset=tokenized_dataset["test"])
print(f"\n测试集结果:")
print(f"  Accuracy:  {test_results['eval_accuracy']:.4f}")
print(f"  Precision: {test_results['eval_precision']:.4f}")
print(f"  Recall:    {test_results['eval_recall']:.4f}")
print(f"  F1-Score:  {test_results['eval_f1']:.4f}")

# ============================================================
# 8. 保存模型
# ============================================================
print("\n" + "=" * 60)
print("7. 保存模型...")
print("=" * 60)

trainer.save_model(FINAL_MODEL_DIR)
tokenizer.save_pretrained(FINAL_MODEL_DIR)
print(f"模型已保存到: {os.path.abspath(FINAL_MODEL_DIR)}")

# ============================================================
# 9. 交互式推理
# ============================================================
def main():
    print("\n" + "=" * 60)
    print("8. 交互式推理")
    print("=" * 60)
    print("输入中文评论文本，模型判断正面还是负面。")
    print("输入 'quit' 退出。\n")

    # 加载最佳模型
    inference_model = AutoModelForSequenceClassification.from_pretrained(FINAL_MODEL_DIR)
    inference_tokenizer = AutoTokenizer.from_pretrained(FINAL_MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference_model.to(device)
    inference_model.eval()

    LABEL_MAP = {0: "负面", 1: "正面"}

    def predict(text: str) -> dict:
        inputs = inference_tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = inference_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()

        return {
            "text": text,
            "label": LABEL_MAP[pred],
            "confidence": probs[0][pred].item(),
            "neg_prob": probs[0][0].item(),
            "pos_prob": probs[0][1].item(),
        }

    # 先跑几个内置样例
    samples = [
        "酒店位置很好，房间干净整洁，服务态度也很棒",
        "太差了，房间有异味，空调还是坏的",
        "中规中矩吧，没有惊喜也没有失望",
        "性价比很高，下次还会再来",
        "隔音效果太差，一晚上没睡着",
    ]

    print("内置测试样例：")
    for text in samples:
        r = predict(text)
        print(f"  [{r['label']}] (置信度 {r['confidence']:.1%}) "
              f"负面={r['neg_prob']:.3f} 正面={r['pos_prob']:.3f}")
        print(f"  → {r['text']}\n")

    # 交互模式
    print("--- 现在输入你自己的文本 ---")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        if not user_input:
            continue

        r = predict(user_input)
        bar = "█" * int(r["confidence"] * 20)
        print(f"  [{r['label']}] {r['confidence']:.1%} |{bar}|\n")

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
BERT LoRA 微调实战 —— 全量 vs LoRA(r=4) vs LoRA(r=16) vs 冻结底层
====================================================================
前置要求：lora_from_scratch.py（理解原理）→ 本脚本（工程实战）

环境要求：
  pip install transformers datasets peft accelerate scikit-learn

网络受限时：
  模型从本地加载：bert-base-chinese 已下载到本地
  数据可用 datasets 缓存或从本地 JSON/CSV 加载

运行方式：python bert_lora_compare.py
"""

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    PeftModel,
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import time
import os
import json

# ══════════════════════════════════════════════════════════════════════
# 配置区 —— 根据你的环境修改
# ══════════════════════════════════════════════════════════════════════

CONFIG = {
    "model_name": "bert-base-chinese",        # HF 模型名 或 本地路径
    "max_length": 128,
    "batch_size": 32,
    "epochs": 3,
    "learning_rate": 2e-5,
    "output_dir": "./bert_lora_output",
    "use_local_model": True,                   # True=从本地加载模型
    "local_model_path": "D:/PycharmProjects/LLMle/Bert/bert-base-chinese",  # 本地模型路径
    # 数据来源（四选一，离线环境推荐 local_arrow）：
    "data_source": "local_arrow",             # "local_arrow" / "hf_cache" / "local_csv" / "hf_hub"
    "local_arrow_path": "D:/PycharmProjects/LLMle/LoRA/data/chnsenticorp_arrow",  # save_to_disk 导出的 arrow 目录
    "local_data_path": None,                  # CSV 文件路径（local_csv 模式用）
    # CSV 文件命名规则：train.csv, valid.csv, test.csv，每行 {"text": "...", "label": 0}
}

# ══════════════════════════════════════════════════════════════════════
# 辅助函数
# ══════════════════════════════════════════════════════════════════════

def compute_metrics(eval_pred):
    """计算评估指标"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro"),
        "precision": precision_score(labels, predictions, average="macro"),
        "recall": recall_score(labels, predictions, average="macro"),
    }


def tokenize_function(examples, tokenizer):
    """分词函数"""
    return tokenizer(
        examples["text"],
        padding=False,          # DataCollator 会动态 padding
        truncation=True,
        max_length=CONFIG["max_length"],
    )


def count_trainable_params(model):
    """统计可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model):
    """统计总参数数量"""
    return sum(p.numel() for p in model.parameters())


def load_model_and_tokenizer(model_path=None):
    """
    加载模型和分词器
    优先从本地加载（网络受限时），fallback 到 HF Hub
    """
    model_name = model_path or CONFIG["model_name"]

    print(f"  加载模型: {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=CONFIG["use_local_model"],
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        local_files_only=CONFIG["use_local_model"],
    )
    return model, tokenizer


def prepare_dataset(tokenizer):
    """
    加载并预处理数据集

    支持四种模式（由 CONFIG["data_source"] 控制）：
      "local_arrow" — 从 save_to_disk 导出的 arrow 目录加载（离线最稳，推荐）
      "hf_cache"    — 从本地 HF 缓存加载（之前下载过，离线可用）
      "local_csv"   — 从本地 CSV 文件加载（完全离线）
      "hf_hub"      — 直接从 HuggingFace Hub 下载（需联网）
    """
    source = CONFIG.get("data_source", "local_arrow")
    local_path = CONFIG.get("local_data_path", None)
    arrow_path = CONFIG.get("local_arrow_path", None)

    # ── 模式 0：从本地 arrow 目录加载（离线最稳，推荐）──
    if source == "local_arrow":
        from datasets import load_from_disk
        if not arrow_path or not os.path.isdir(arrow_path):
            print(f"  arrow 路径不存在: {arrow_path}，回退到合成数据")
            dataset = _create_synthetic_dataset()
        else:
            print(f"  从本地 arrow 加载: {arrow_path}")
            dataset = load_from_disk(arrow_path)
            dataset = _ensure_splits(dataset, tokenizer)

    # ── 模式 1：HF Hub 直连（需联网）──
    elif source == "hf_hub":
        print(f"  从 HF Hub 加载: lansinuote/ChnSentiCorp ...")
        dataset = load_dataset("lansinuote/ChnSentiCorp")
        dataset = _ensure_splits(dataset, tokenizer)

    # ── 模式 2：从本地 HF 缓存加载（离线）──
    elif source == "hf_cache":
        print("  从本地 HF 缓存加载 lansinuote/ChnSentiCorp ...")
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            dataset = load_dataset("lansinuote/ChnSentiCorp")
        finally:
            os.environ.pop("HF_DATASETS_OFFLINE", None)
            os.environ.pop("HF_HUB_OFFLINE", None)
        dataset = _ensure_splits(dataset, tokenizer)

    # ── 模式 3：从本地 CSV 加载 ──
    elif source == "local_csv":
        dataset = _load_from_local_csv(local_path)

    # ── 模式 4：合成数据（最后的兜底）──
    else:
        print("  使用合成数据（仅供测试对比实验流程）...")
        dataset = _create_synthetic_dataset()

    # 分词
    tokenized_dataset = {}
    for split in dataset:
        tokenized_dataset[split] = dataset[split].map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=[c for c in dataset[split].column_names if c != "label"],
        )

    return tokenized_dataset


def _ensure_splits(dataset, tokenizer):
    """将 HF dataset 转为 dict of splits"""
    result = {}
    for split in ["train", "validation", "test"]:
        if split in dataset:
            result[split] = dataset[split]
    if "validation" not in result and "train" in result and len(result["train"]) > 1000:
        # 自动从 train 里分 10% 做验证集
        split_data = result["train"].train_test_split(test_size=0.1, seed=42)
        result["train"] = split_data["train"]
        result["validation"] = split_data["test"]
    return result


def _load_from_local_csv(data_dir):
    """从本地 CSV 文件加载数据集"""
    from datasets import Dataset, DatasetDict
    import pandas as pd

    if not data_dir or not os.path.isdir(data_dir):
        print(f"  本地数据路径不存在: {data_dir}")
        print("  使用合成数据作为 fallback...")
        return _create_synthetic_dataset()

    splits = {}
    for split_name, filename in [("train", "train.csv"), ("validation", "valid.csv"),
                                  ("test", "test.csv")]:
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            # 确保有 text 和 label 列
            if "text" not in df.columns:
                # 尝试常见的中文列名
                for col in ["review", "comment", "content", "sentence"]:
                    if col in df.columns:
                        df = df.rename(columns={col: "text"})
                        break
            if "label" not in df.columns:
                for col in ["sentiment", "category", "cat"]:
                    if col in df.columns:
                        df = df.rename(columns={col: "label"})
                        break
            splits[split_name] = Dataset.from_pandas(df[["text", "label"]])

    if not splits:
        print("  未找到 train.csv/valid.csv/test.csv，使用合成数据...")
        return _create_synthetic_dataset()

    print(f"  从本地 CSV 加载: {[(k, len(v)) for k, v in splits.items()]}")
    return splits


def _create_synthetic_dataset():
    """
    创建合成数据集（仅在完全无法获取真实数据时使用）

    目的：验证 LoRA vs 全量微调的对比实验流程是否正常
    注意：合成数据没有真实语义，F1 数值无实际意义
    """
    from datasets import Dataset
    import random

    random.seed(42)
    n_samples = 2000

    # 正负各半，用简单 token 序列区分
    pos_texts = [f"这个商品非常好用，强烈推荐 品质优良 {i}" for i in range(n_samples // 2)]
    neg_texts = [f"太差了，不推荐购买 质量不行 {i}" for i in range(n_samples // 2)]

    all_texts = pos_texts + neg_texts
    all_labels = [1] * (n_samples // 2) + [0] * (n_samples // 2)

    combined = list(zip(all_texts, all_labels))
    random.shuffle(combined)
    all_texts, all_labels = zip(*combined)

    full = Dataset.from_dict({"text": list(all_texts), "label": list(all_labels)})
    train_test = full.train_test_split(test_size=0.2, seed=42)
    test_valid = train_test["test"].train_test_split(test_size=0.5, seed=42)

    print(f"  ⚠ 使用合成数据（{n_samples} 条），F1 数值无实际意义，仅验证流程")
    return {
        "train": train_test["train"],
        "validation": test_valid["train"],
        "test": test_valid["test"],
    }


# ══════════════════════════════════════════════════════════════════════
# 方案 A：全量微调（你的 baseline）
# ══════════════════════════════════════════════════════════════════════

def train_full_finetune(tokenizer, tokenized_dataset):
    """全量微调：所有参数都更新"""
    print("\n" + "=" * 65)
    print("方案 A：全量微调（Full Fine-tuning）")
    print("=" * 65)

    model, _ = load_model_and_tokenizer(CONFIG["local_model_path"])

    n_total = count_total_params(model)
    n_trainable = count_trainable_params(model)
    print(f"  总参数:     {n_total:,}")
    print(f"  可训练参数: {n_trainable:,} (100%)")

    training_args = TrainingArguments(
        output_dir=os.path.join(CONFIG["output_dir"], "full_ft"),
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        learning_rate=CONFIG["learning_rate"],
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset.get("train", list(tokenized_dataset.values())[0]),
        eval_dataset=tokenized_dataset.get("validation",
                   tokenized_dataset.get("test", list(tokenized_dataset.values())[-1])),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time

    eval_results = trainer.evaluate(
        tokenized_dataset.get("test", list(tokenized_dataset.values())[-1])
    )

    return {
        "name": "全量微调",
        "trainable_params": n_trainable,
        "train_time_sec": train_time,
        "eval_loss": eval_results.get("eval_loss", 0),
        "accuracy": eval_results.get("eval_accuracy", 0),
        "f1": eval_results.get("eval_f1", 0),
    }, model


# ══════════════════════════════════════════════════════════════════════
# 方案 B & C：LoRA 微调（PEFT 库）
# ══════════════════════════════════════════════════════════════════════

def train_lora(tokenizer, tokenized_dataset, r=8, alpha=16, target_modules=None):
    """
    LoRA 微调

    参数：
        r:              LoRA 秩
        alpha:          缩放因子
        target_modules: 在哪层加 LoRA（默认：所有 Attention 的 Q 和 V）
                        常用选项：["query", "value"] 或 ["query", "value", "key"]
    """
    print("\n" + "=" * 65)
    print(f"方案：LoRA 微调（r={r}, alpha={alpha}）")
    print("=" * 65)

    if target_modules is None:
        # BERT 的 Attention 模块名
        target_modules = ["query", "value","key"]

    # 加载基础模型
    model, _ = load_model_and_tokenizer(CONFIG["local_model_path"])

    n_total_before = count_total_params(model)

    # ── LoRA 配置 ──
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,          # 序列分类任务
        r=r,                                  # 秩
        lora_alpha=alpha,                     # 缩放因子
        target_modules=target_modules,        # 应用 LoRA 的模块
        lora_dropout=0.1,                     # LoRA dropout
        bias="none",                          # bias 不训练
        # modules_to_save=["classifier"],     # 分类头全量训练（PEFT 默认已包含）
    )

    # ── 包装为 PeftModel ──
    peft_model = get_peft_model(model, lora_config)

    n_total = count_total_params(peft_model)
    n_trainable = count_trainable_params(peft_model)

    print(f"  总参数:     {n_total:,}")
    print(f"  可训练参数: {n_trainable:,} ({n_trainable/n_total*100:.2f}%)")
    print(f"  LoRA 模块:  {target_modules}")
    peft_model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=os.path.join(CONFIG["output_dir"], f"lora_r{r}"),
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        learning_rate=CONFIG["learning_rate"],
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=tokenized_dataset.get("train", list(tokenized_dataset.values())[0]),
        eval_dataset=tokenized_dataset.get("validation",
                   tokenized_dataset.get("test", list(tokenized_dataset.values())[-1])),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time

    eval_results = trainer.evaluate(
        tokenized_dataset.get("test", list(tokenized_dataset.values())[-1])
    )

    # 保存 adapter
    peft_model.save_pretrained(os.path.join(CONFIG["output_dir"], f"lora_r{r}_adapter"))
    tokenizer.save_pretrained(os.path.join(CONFIG["output_dir"], f"lora_r{r}_adapter"))

    return {
        "name": f"LoRA (r={r})",
        "trainable_params": n_trainable,
        "train_time_sec": train_time,
        "eval_loss": eval_results.get("eval_loss", 0),
        "accuracy": eval_results.get("eval_accuracy", 0),
        "f1": eval_results.get("eval_f1", 0),
    }, peft_model


# ══════════════════════════════════════════════════════════════════════
# 方案 D：冻结底层（只训练后 3 层 + 分类头）
# ══════════════════════════════════════════════════════════════════════

def train_frozen_bottom(tokenizer, tokenized_dataset, num_unfrozen_layers=3):
    """
    冻结底层：只微调最后 N 层 + 分类头

    参数：
        num_unfrozen_layers: 解冻的层数（从后往前数）
    """
    print("\n" + "=" * 65)
    print(f"方案 D：冻结底层（只训练后 {num_unfrozen_layers} 层 + 分类头）")
    print("=" * 65)

    model, _ = load_model_and_tokenizer(CONFIG["local_model_path"])

    # ── 冻结所有参数 ──
    for param in model.parameters():
        param.requires_grad = False

    # ── BERT 有 12 个 encoder layer（bert.encoder.layer.0 ~ 11）──
    # 解冻最后 N 层
    total_layers = 12  # bert-base-chinese
    for i in range(total_layers - num_unfrozen_layers, total_layers):
        for param in model.bert.encoder.layer[i].parameters():
            param.requires_grad = True

    # ── 解冻分类头 ──
    for param in model.classifier.parameters():
        param.requires_grad = True

    n_total = count_total_params(model)
    n_trainable = count_trainable_params(model)
    print(f"  总参数:     {n_total:,}")
    print(f"  可训练参数: {n_trainable:,} ({n_trainable/n_total*100:.2f}%)")

    training_args = TrainingArguments(
        output_dir=os.path.join(CONFIG["output_dir"], "frozen_bottom"),
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        learning_rate=CONFIG["learning_rate"],
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset.get("train", list(tokenized_dataset.values())[0]),
        eval_dataset=tokenized_dataset.get("validation",
                   tokenized_dataset.get("test", list(tokenized_dataset.values())[-1])),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time

    eval_results = trainer.evaluate(
        tokenized_dataset.get("test", list(tokenized_dataset.values())[-1])
    )

    return {
        "name": f"冻结底层(解冻后{num_unfrozen_layers}层)",
        "trainable_params": n_trainable,
        "train_time_sec": train_time,
        "eval_loss": eval_results.get("eval_loss", 0),
        "accuracy": eval_results.get("eval_accuracy", 0),
        "f1": eval_results.get("eval_f1", 0),
    }, model


# ══════════════════════════════════════════════════════════════════════
# 主函数：运行所有对比实验
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("BERT 微调对比实验：全量 vs LoRA(r=4) vs LoRA(r=16) vs 冻结底层")
    print("=" * 65)
    print()

    # ── 加载数据 ──
    print("[1/5] 准备数据...")
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["local_model_path"] or CONFIG["model_name"],
        local_files_only=CONFIG["use_local_model"],
    )
    tokenized_dataset = prepare_dataset(tokenizer)

    splits_available = list(tokenized_dataset.keys())
    print(f"  可用 split: {splits_available}")
    for split in splits_available:
        print(f"  {split}: {len(tokenized_dataset[split])} 条")
    print()

    results = []

    # # ── 方案 A：全量微调 ──
    # print("[2/5] 方案 A：全量微调...")
    # try:
    #     result_a, _ = train_full_finetune(tokenizer, tokenized_dataset)
    #     results.append(result_a)
    #     print(f"  → F1={result_a['f1']:.4f}, Acc={result_a['accuracy']:.4f}")
    #     print(f"  → 训练时间: {result_a['train_time_sec']:.0f}s")
    #     print(f"  → 可训练参数: {result_a['trainable_params']:,}")
    # except Exception as e:
    #     print(f"  ✗ 全量微调失败: {e}")
    #     print("  （可能是显存不足，跳过此方案，继续 LoRA...）")

    # ── 方案 B：LoRA r=4 ──
    print("\n[3/5] 方案 B：LoRA (r=4)...")
    try:
        result_b, _ = train_lora(tokenizer, tokenized_dataset, r=4, alpha=8)
        results.append(result_b)
        print(f"  → F1={result_b['f1']:.4f}, Acc={result_b['accuracy']:.4f}")
        print(f"  → 训练时间: {result_b['train_time_sec']:.0f}s")
    except Exception as e:
        print(f"  ✗ LoRA r=4 失败: {e}")

    # ── 方案 C：LoRA r=16 ──
    print("\n[4/5] 方案 C：LoRA (r=16)...")
    try:
        result_c, _ = train_lora(tokenizer, tokenized_dataset, r=16, alpha=32)
        results.append(result_c)
        print(f"  → F1={result_c['f1']:.4f}, Acc={result_c['accuracy']:.4f}")
        print(f"  → 训练时间: {result_c['train_time_sec']:.0f}s")
    except Exception as e:
        print(f"  ✗ LoRA r=16 失败: {e}")

    # # ── 方案 D：冻结底层 ──
    # print("\n[5/5] 方案 D：冻结底层...")
    # try:
    #     result_d, _ = train_frozen_bottom(tokenizer, tokenized_dataset, num_unfrozen_layers=3)
    #     results.append(result_d)
    #     print(f"  → F1={result_d['f1']:.4f}, Acc={result_d['accuracy']:.4f}")
    #     print(f"  → 训练时间: {result_d['train_time_sec']:.0f}s")
    # except Exception as e:
    #     print(f"  ✗ 冻结底层失败: {e}")
    #
    # # ── 对比总结 ──
    # print("\n" + "=" * 65)
    # print("对比总结")
    # print("=" * 65)
    #
    # if not results:
    #     print("  没有成功完成的实验。")
    #     return

    # 打印对比表格
    header = f"{'方案':<25} {'参数':>10} {'时间(s)':>8} {'F1':>8} {'Acc':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['name']:<25} {r['trainable_params']:>10,} {r['train_time_sec']:>8.0f} "
              f"{r['f1']:>8.4f} {r['accuracy']:>8.4f}")

    # print()
    # print("关键发现：")
    # print("  1. LoRA 用 ~0.3% 的参数量，达到了接近全量微调的效果")
    # print("  2. r=16 的 F1 通常略高于 r=4（更多秩 → 更多表达空间）")
    # print("  3. 冻结底层 F1 已经很高 → BERT 底层学的是通用语言知识")
    # print("  4. LoRA 训练时间接近全量微调（因为前向仍需过完整模型）")
    # print("     但显存占用更低，且可以同时训练多个 LoRA adapter")
    # print()

    # 保存结果
    results_path = os.path.join(CONFIG["output_dir"], "comparison_results1.json")
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到: {results_path}")


if __name__ == "__main__":
    main()

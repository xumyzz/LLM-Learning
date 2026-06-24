"""
在线测试脚本 —— 输入中文评论，实时预测品类
运行：python test_model.py
"""
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 绕过 torch 版本检查
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

# 模型路径（改成你训好的模型目录）
MODEL_DIR = "D:\PycharmProjects\LLMle\Bert\online_shopping_10_cats-bert-final"   # 或 "chnsenticorp-bert-final"
MAX_LENGTH = 128

# 品类映射
LABELS = {
    0: "书籍", 1: "平板", 2: "手机", 3: "水果", 4: "洗发水",
    5: "热水器", 6: "蒙牛", 7: "衣服", 8: "计算机", 9: "酒店",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()


def predict(text):
    inputs = tokenizer(
        text, truncation=True, padding="max_length",
        max_length=MAX_LENGTH, return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]

    # 按概率从高到低排序
    ranked = sorted(
        [(i, probs[i].item()) for i in range(len(LABELS))],
        key=lambda x: x[1], reverse=True,
    )

    return ranked


print("=" * 50)
print("商品品类预测")
print("=" * 50)
print("类别: 书籍 平板 手机 水果 洗发水 热水器 蒙牛 衣服 计算机 酒店")
print("输入 quit 退出\n")

while True:
    try:
        text = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n再见！")
        break

    if text.lower() in ("quit", "exit", "q"):
        print("再见！")
        break
    if not text:
        continue

    ranked = predict(text)
    top = ranked[0]
    second = ranked[1]
    bar = "\u2588" * int(top[1] * 25)

    print(f"  🥇 {LABELS[top[0]]}  {top[1]:.1%} |{bar}|")
    print(f"  🥈 {LABELS[second[0]]}  {second[1]:.1%}")
    print()

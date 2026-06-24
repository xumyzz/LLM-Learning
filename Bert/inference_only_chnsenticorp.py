"""
纯推理脚本 —— 不依赖 datasets/pandas，只加载已训练的模型做预测
运行：python inference_only_chnsenticorp.py
"""
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

# 改这里指向你训好的模型目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_MODEL_DIR = os.path.join(SCRIPT_DIR, "chnsenticorp-bert-final")
MAX_LENGTH = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

model = AutoModelForSequenceClassification.from_pretrained(FINAL_MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(FINAL_MODEL_DIR)
model.to(device)
model.eval()

LABEL_MAP = {0: "负面", 1: "正面"}

def predict(text: str) -> dict:
    inputs = tokenizer(
        text, truncation=True, padding="max_length",
        max_length=MAX_LENGTH, return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
    return {
        "text": text,
        "label": LABEL_MAP[pred],
        "confidence": probs[0][pred].item(),
        "neg_prob": probs[0][0].item(),
        "pos_prob": probs[0][1].item(),
    }

# 内置测试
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

print("--- 输入你自己的文本，quit 退出 ---")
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
    bar = "\u2588" * int(r["confidence"] * 20)
    print(f"  [{r['label']}] {r['confidence']:.1%} |{bar}|\n")

"""
命令行预测工具
用法:
  python predict.py <图片路径>             单字体检测
  python predict.py --multi <图片路径>     多字体检测（切分+逐字识别）
  python predict.py --batch <文件夹路径>   批量单字体
"""

import sys
import pickle
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

from features import extract_features
from segment import segment_chars

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "font_classifier.pkl"


def load_model():
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    return data["classifier"], data["scaler"], data["class_names"]


def predict_image(image_path, clf, scaler, class_names, top_k=3):
    """单图预测，返回 top_k [(字体名, 概率), ...]"""
    gray = np.array(Image.open(image_path).convert("L"))
    feats = extract_features(gray).reshape(1, -1)
    feats = scaler.transform(feats)
    probs = clf.predict_proba(feats)[0]
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], probs[i]) for i in top_idx]


def predict_multi(image_path, clf, scaler, class_names):
    """
    多字体检测：切分字符 → 逐字识别 → 汇总结果。
    返回 (char_results, font_counts, total_chars)
    """
    gray = np.array(Image.open(image_path).convert("L"))
    char_imgs, bboxes = segment_chars(gray)

    if not char_imgs:
        print("警告: 未检测到字符，回退到整体识别")
        results = predict_image(image_path, clf, scaler, class_names)
        return [], {r[0]: 1.0 for r in results[:1]}, 1

    char_results = []  # [(char_index, bbox, [(font, prob), ...])]
    font_votes = Counter()

    for i, (cimg, bbox) in enumerate(zip(char_imgs, bboxes)):
        feats = extract_features(cimg).reshape(1, -1)
        feats = scaler.transform(feats)
        probs = clf.predict_proba(feats)[0]
        top_idx = np.argmax(probs)
        top_font = class_names[top_idx]
        top_prob = probs[top_idx]

        font_votes[top_font] += 1
        char_results.append((i, bbox, top_font, top_prob))

    total = len(char_results)
    font_counts = {font: count / total for font, count in font_votes.items()}
    return char_results, font_counts, total


def _print_bar(name, prob, width=40):
    bar = "█" * int(prob * width)
    print(f"  {name:20s} {prob:.3f} {bar}")


def main():
    if not MODEL_PATH.exists():
        print("错误: 未找到训练好的模型，请先运行 python train.py")
        sys.exit(1)

    clf, scaler, class_names = load_model()

    if len(sys.argv) < 2:
        print("用法:")
        print("  python predict.py <图片路径>             单字体检测")
        print("  python predict.py --multi <图片路径>     多字体检测")
        print("  python predict.py --batch <文件夹路径>   批量单字体")
        sys.exit(1)

    if sys.argv[1] == "--multi":
        if len(sys.argv) < 3:
            print("请指定图片路径")
            sys.exit(1)
        image_path = Path(sys.argv[2])
        print(f"加载模型成功，支持 {len(class_names)} 种字体")
        print(f"多字体检测: {image_path.name}")
        print("=" * 60)

        char_results, font_counts, total = predict_multi(image_path, clf, scaler, class_names)

        # 汇总
        print(f"\n检测到 {total} 个字符，字体分布:")
        print("-" * 40)
        sorted_fonts = sorted(font_counts.items(), key=lambda x: x[1], reverse=True)
        for font, ratio in sorted_fonts:
            cnt = int(round(ratio * total))
            _print_bar(f"{font} ({cnt}/{total})", ratio, width=30)

        # 逐字详情
        print(f"\n逐字识别结果:")
        print("-" * 40)
        for idx, bbox, font, prob in char_results:
            x, y, bw, bh = bbox
            print(f"  字符{idx+1:3d} @({x:3d},{y:3d}) {font:20s} {prob:.3f}")

    elif sys.argv[1] == "--batch":
        folder = Path(sys.argv[2])
        image_files = sorted(
            list(folder.glob("*.png")) + list(folder.glob("*.jpg")) +
            list(folder.glob("*.jpeg")) + list(folder.glob("*.bmp"))
        )
        print(f"加载模型成功，支持 {len(class_names)} 种字体\n")
        for img_path in image_files:
            results = predict_image(img_path, clf, scaler, class_names)
            print(f"{img_path.name}:")
            for name, prob in results:
                _print_bar(name, prob)
            print()
    else:
        image_path = Path(sys.argv[1])
        results = predict_image(image_path, clf, scaler, class_names)
        print(f"加载模型成功，支持 {len(class_names)} 种字体")
        print(f"预测结果: {image_path.name}")
        print("-" * 40)
        for name, prob in results:
            _print_bar(name, prob)


if __name__ == "__main__":
    main()

"""
实验脚本：运行 6 组实验并生成报告图表。

实验 1: 基础分类性能 + 混淆矩阵
实验 2: 字号鲁棒性
实验 3: 噪声/模糊鲁棒性
实验 4: 字串数量对识别率影响
实验 5: 相似字体混淆分析
实验 6: 特征消融实验
"""

import pickle
import sys
import io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

from features import extract_features, feature_names

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FONT_DIR = Path("C:/Windows/Fonts")

FONT_MAP = {
    "SimSun":       FONT_DIR / "simsun.ttc",
    "SimHei":       FONT_DIR / "simhei.ttf",
    "KaiTi":        FONT_DIR / "simkai.ttf",
    "FangSong":     FONT_DIR / "simfang.ttf",
    "MicrosoftYaHei": FONT_DIR / "msyh.ttc",
    "STKaiti":      FONT_DIR / "STKAITI.TTF",
    "YouYuan":      FONT_DIR / "SIMYOU.TTF",
    "LiSu":         FONT_DIR / "SIMLI.TTF",
    "Arial":        FONT_DIR / "arial.ttf",
    "TimesNewRoman": FONT_DIR / "times.ttf",
    "Georgia":      FONT_DIR / "georgia.ttf",
    "Calibri":      FONT_DIR / "calibri.ttf",
}

FONT_LANG = {
    "SimSun": "cn", "SimHei": "cn", "KaiTi": "cn", "FangSong": "cn",
    "MicrosoftYaHei": "cn", "STKaiti": "cn", "YouYuan": "cn", "LiSu": "cn",
    "Arial": "en", "TimesNewRoman": "en", "Georgia": "en", "Calibri": "en",
}

CN_CHARS = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能"
EN_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

SAVE_DPI = 150


# ---------------------------------------------------------------------------
# 数据集加载
# ---------------------------------------------------------------------------

def load_train_set():
    X_all, y_all, class_names = [], [], []
    sorted_names = sorted(FONT_MAP.keys())
    for label, name in enumerate(sorted_names):
        d = DATA_DIR / "train" / name
        if not d.exists():
            continue
        class_names.append(name)
        for png in d.glob("*.png"):
            try:
                gray = np.array(Image.open(png).convert("L"))
            except Exception:
                continue
            X_all.append(extract_features(gray))
            y_all.append(label)
    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int32), class_names


def load_test_set():
    X_all, y_all = [], []
    sorted_names = sorted(FONT_MAP.keys())
    for label, name in enumerate(sorted_names):
        d = DATA_DIR / "test" / name
        if not d.exists():
            continue
        for png in d.glob("*.png"):
            try:
                gray = np.array(Image.open(png).convert("L"))
            except Exception:
                continue
            X_all.append(extract_features(gray))
            y_all.append(label)
    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int32)


def load_model():
    with open(MODEL_DIR / "font_classifier.pkl", "rb") as f:
        data = pickle.load(f)
    return data["classifier"], data["scaler"], data["class_names"]


# ---------------------------------------------------------------------------
# 实验 1: 基础分类性能 + 混淆矩阵热力图
# ---------------------------------------------------------------------------

def exp_basic_performance():
    print("\n" + "=" * 60)
    print("实验 1: 基础分类性能")
    X, y, names = load_train_set()
    X_t, y_t = load_test_set()
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    X_t_s = scaler.transform(X_t)

    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    clf.fit(X_s, y)
    y_pred = clf.predict(X_t_s)

    cm = confusion_matrix(y_t, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, cmap="YlOrRd")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Predict", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Experiment 1: Confusion Matrix (Normalized)", fontsize=14)
    plt.colorbar(im, ax=ax)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if cm_norm[i, j] > 0.5 else "black")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_confusion_matrix.png", dpi=SAVE_DPI)
    plt.close()
    print(f"准确率: {np.mean(y_pred == y_t):.4f}")
    print(f"图表已保存: {RESULTS_DIR / 'exp1_confusion_matrix.png'}")


# ---------------------------------------------------------------------------
# 实验 2: 字号鲁棒性
# ---------------------------------------------------------------------------

def render_font(font_path, char, size):
    img = Image.new("L", (128, 128), 255)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(font_path), size)
    except Exception:
        return None
    bbox = draw.textbbox((0, 0), char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (128 - tw) / 2 - bbox[0]
    y = (128 - th) / 2 - bbox[1]
    draw.text((x, y), char, fill=0, font=font)
    return img


def exp_size_robustness():
    print("\n" + "=" * 60)
    print("实验 2: 字号鲁棒性")
    clf, scaler, names = load_model()
    sizes = [12, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80]
    cn_fonts = [k for k, v in FONT_LANG.items() if v == "cn"]
    chars = "的了是我不在人"  # 10 个通用汉字

    results = {}
    for font_name in names:
        if font_name not in FONT_MAP:
            continue
        acc_by_size = []
        for size in sizes:
            correct, total = 0, 0
            for ch in chars:
                img = render_font(FONT_MAP[font_name], ch, size)
                if img is None:
                    continue
                gray = np.array(img)
                feats = extract_features(gray).reshape(1, -1)
                feats = scaler.transform(feats)
                pred = clf.predict(feats)[0]
                pred_name = names[pred]
                if pred_name == font_name:
                    correct += 1
                total += 1
            acc = correct / total if total > 0 else 0
            acc_by_size.append(acc)
        results[font_name] = acc_by_size

    fig, ax = plt.subplots(figsize=(12, 6))
    for name, accs in results.items():
        ax.plot(sizes, accs, "o-", label=name, linewidth=1.5, markersize=4)
    ax.set_xlabel("Font Size (pt)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Experiment 2: Font Size Robustness", fontsize=14)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_size_robustness.png", dpi=SAVE_DPI)
    plt.close()
    print(f"图表已保存: {RESULTS_DIR / 'exp2_size_robustness.png'}")

    # 打印各字号平均准确率
    avg_by_size = [np.mean([results[n][i] for n in results]) for i in range(len(sizes))]
    for sz, acc in zip(sizes, avg_by_size):
        print(f"  {sz:3d}pt: {acc:.3f}")
    print(f"  全字号平均: {np.mean(avg_by_size):.3f}")


# ---------------------------------------------------------------------------
# 实验 3: 噪声/模糊鲁棒性
# ---------------------------------------------------------------------------

def exp_noise_robustness():
    print("\n" + "=" * 60)
    print("实验 3: 噪声/模糊鲁棒性")
    clf, scaler, names = load_model()
    cn_fonts = [k for k, v in FONT_LANG.items() if v == "cn" and k in names]
    chars = "的一是了我不"  # 减少字符加快

    # 噪声强度
    noise_levels = [0, 2, 4, 6, 8, 10, 14, 18]
    blur_levels = [0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5]

    def test_noise(sigma):
        correct, total = 0, 0
        for fn in cn_fonts:
            for ch in chars:
                img = render_font(FONT_MAP[fn], ch, 36)
                if img is None:
                    continue
                if sigma > 0:
                    arr = np.array(img, dtype=np.float32)
                    noise = np.random.normal(0, sigma, arr.shape)
                    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
                    img = Image.fromarray(arr)
                feats = extract_features(np.array(img)).reshape(1, -1)
                feats = scaler.transform(feats)
                pred = clf.predict(feats)[0]
                if names[pred] == fn:
                    correct += 1
                total += 1
        return correct / total if total > 0 else 0

    def test_blur(sigma):
        correct, total = 0, 0
        for fn in cn_fonts:
            for ch in chars:
                img = render_font(FONT_MAP[fn], ch, 36)
                if img is None:
                    continue
                if sigma > 0:
                    img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
                feats = extract_features(np.array(img)).reshape(1, -1)
                feats = scaler.transform(feats)
                pred = clf.predict(feats)[0]
                if names[pred] == fn:
                    correct += 1
                total += 1
        return correct / total if total > 0 else 0

    noise_acc = [test_noise(s) for s in noise_levels]
    blur_acc = [test_blur(s) for s in blur_levels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(noise_levels, noise_acc, "o-", color="red", linewidth=2, markersize=6)
    ax1.set_xlabel("Gaussian Noise σ", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("Experiment 3a: Noise Robustness", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)

    ax2.plot(blur_levels, blur_acc, "o-", color="blue", linewidth=2, markersize=6)
    ax2.set_xlabel("Gaussian Blur σ", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("Experiment 3b: Blur Robustness", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_robustness.png", dpi=SAVE_DPI)
    plt.close()
    print(f"图表已保存: {RESULTS_DIR / 'exp3_robustness.png'}")

    for nl, acc in zip(noise_levels, noise_acc):
        print(f"  噪声 σ={nl:3d}: {acc:.3f}")
    print("  ---")
    for bl, acc in zip(blur_levels, blur_acc):
        print(f"  模糊 σ={bl:.1f}: {acc:.3f}")


# ---------------------------------------------------------------------------
# 实验 4: 字串数量投票
# ---------------------------------------------------------------------------

def exp_ensemble_voting():
    print("\n" + "=" * 60)
    print("实验 4: 多字符投票对识别率的影响")
    clf, scaler, names = load_model()
    cn_fonts = [k for k, v in FONT_LANG.items() if v == "cn" and k in names]
    test_chars = "的不同这中小会大到然天"
    sizes = [36]

    for fn in cn_fonts[:6]:  # 只测前6种中文字体
        for size in sizes:
            probs_all = []
            for ch in test_chars:
                img = render_font(FONT_MAP[fn], ch, size)
                if img is None:
                    continue
                feats = extract_features(np.array(img)).reshape(1, -1)
                feats = scaler.transform(feats)
                probs = clf.predict_proba(feats)[0]
                probs_all.append(probs)

            if not probs_all:
                continue
            probs_all = np.array(probs_all)
            n_chars = len(probs_all)

            # 测试不同的投票字符数
            acc_by_n = []
            for k in range(1, n_chars + 1):
                correct = 0
                trials = 50
                for _ in range(trials):
                    idx = np.random.choice(n_chars, k, replace=False)
                    avg_prob = probs_all[idx].mean(axis=0)
                    pred = np.argmax(avg_prob)
                    if names[pred] == fn:
                        correct += 1
                acc_by_n.append(correct / trials)
            print(f"  {fn:20s}: 单字={acc_by_n[0]:.2f}  5字={acc_by_n[4]:.2f}  10字={acc_by_n[9]:.2f}  all={acc_by_n[-1]:.2f}")

    # 汇总曲线
    print("  (汇总曲线见图表)")


# ---------------------------------------------------------------------------
# 实验 5: 相似字体混淆分析
# ---------------------------------------------------------------------------

def exp_similar_fonts():
    print("\n" + "=" * 60)
    print("实验 5: 相似字体混淆分析")

    clf, scaler, names = load_model()
    X_t, y_t = load_test_set()
    X_t_s = scaler.transform(X_t)
    cm = confusion_matrix(y_t, clf.predict(X_t_s))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # 找混淆对
    print("  Top 混淆对 (规范化混淆率 > 0.05):")
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm_norm[i, j] > 0.05:
                pairs.append((cm_norm[i, j], names[i], names[j]))
    pairs.sort(reverse=True)
    for rate, true_name, pred_name in pairs[:15]:
        print(f"    {true_name:20s} → {pred_name:20s}: {rate:.3f}")


# ---------------------------------------------------------------------------
# 实验 6: 特征消融实验
# ---------------------------------------------------------------------------

def exp_ablation():
    print("\n" + "=" * 60)
    print("实验 6: 特征消融实验")

    X_train, y_train, names = load_train_set()
    X_test, y_test = load_test_set()

    # 特征分组 (维度索引)
    groups = {
        "Stroke Width":     (0, 4),        # 4
        "Glyph Ratio":      (4, 5),        # 1
        "Hu Moments":       (5, 12),       # 7
        "Projection":       (12, 32),      # 20
        "Gradient Dir":     (32, 40),      # 8
        "Grid Density":     (40, 65),      # 25
        "Serif":            (65, 66),      # 1
    }

    # Full model
    scaler_full = StandardScaler()
    X_tr = scaler_full.fit_transform(X_train)
    X_te = scaler_full.transform(X_test)
    clf_full = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    clf_full.fit(X_tr, y_train)
    full_acc = clf_full.score(X_te, y_test)

    # 去掉每组
    results = []
    for gname, (s, e) in groups.items():
        mask = np.ones(X_train.shape[1], dtype=bool)
        mask[s:e] = False
        X_tr_a = X_train[:, mask]
        X_te_a = X_test[:, mask]
        scaler_a = StandardScaler()
        X_tr_a = scaler_a.fit_transform(X_tr_a)
        X_te_a = scaler_a.transform(X_te_a)
        clf_a = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
        clf_a.fit(X_tr_a, y_train)
        acc = clf_a.score(X_te_a, y_test)
        results.append((gname, acc))
        print(f"  去掉 {gname:16s}: {acc:.4f}  (Δ = {acc - full_acc:+.4f})")

    print(f"  全特征:              {full_acc:.4f}")

    # 条形图
    fig, ax = plt.subplots(figsize=(10, 5))
    gnames = [r[0] for r in results] + ["All Features"]
    accs = [r[1] for r in results] + [full_acc]
    colors = ["#E74C3C" if a < full_acc - 0.01 else "#2ECC71" for a in accs[:-1]] + ["#3498DB"]
    bars = ax.barh(gnames, accs, color=colors)
    ax.axvline(full_acc, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Accuracy", fontsize=12)
    ax.set_title("Experiment 6: Feature Ablation", fontsize=14)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{acc:.4f}", va="center", fontsize=10)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp6_ablation.png", dpi=SAVE_DPI)
    plt.close()
    print(f"图表已保存: {RESULTS_DIR / 'exp6_ablation.png'}")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    if not (MODEL_DIR / "font_classifier.pkl").exists():
        print("错误: 请先运行 python train.py 训练模型")
        sys.exit(1)

    print("字体识别实验报告")
    print("=" * 60)

    exp_basic_performance()
    exp_size_robustness()
    exp_noise_robustness()
    exp_ensemble_voting()
    exp_similar_fonts()
    exp_ablation()

    print(f"\n全部实验完成，图表保存在: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

"""
训练字体识别 SVM 分类器。
从 data/ 目录加载图片 → 提取特征 → 标准化 → 训练 → 保存模型。
"""

import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV

from features import extract_features

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def load_dataset(split="train"):
    """加载数据集，返回 X (n_samples, n_features), y (labels), class_names。"""
    split_dir = DATA_DIR / split
    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])

    X, y = [], []
    class_names = []

    for label, class_dir in enumerate(class_dirs):
        class_names.append(class_dir.name)
        pngs = list(class_dir.glob("*.png"))
        print(f"  [{split}] {class_dir.name}: {len(pngs)} samples")

        for png in pngs:
            try:
                gray = np.array(Image.open(png).convert("L"))
            except Exception:
                continue
            feats = extract_features(gray)
            X.append(feats)
            y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    return X, y, class_names


def train_with_gridsearch(X_train, y_train):
    """网格搜索最优 SVM 超参数。"""
    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.1],
        "kernel": ["rbf", "linear"],
    }
    base = SVC(probability=True, random_state=42, cache_size=500)
    gs = GridSearchCV(base, param_grid, cv=3, n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    print(f"\n最佳参数: {gs.best_params_}")
    print(f"最佳交叉验证分数: {gs.best_score_:.4f}")
    return gs.best_estimator_


def train_simple(X_train, y_train):
    """直接训练 RBF SVM（跳过网格搜索，快速可用）。"""
    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    clf.fit(X_train, y_train)
    return clf


def main():
    quick = "--quick" in sys.argv

    print("加载训练集...")
    X_train, y_train, class_names = load_dataset("train")
    print(f"\n训练集: {X_train.shape}, 类别: {len(class_names)}")

    print("\n" + "=" * 50)
    if quick:
        print("快速模式 (跳过网格搜索)")
        clf = train_simple(X_train, y_train)
    else:
        print("网格搜索调参...")
        clf = train_with_gridsearch(X_train, y_train)

    # 标准化器
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    clf.fit(X_train_scaled, y_train)

    # 训练集回测
    y_pred = clf.predict(X_train_scaled)
    train_acc = np.mean(y_pred == y_train)
    print(f"\n训练集准确率: {train_acc:.4f}")

    # 加载测试集评估
    print("\n加载测试集...")
    X_test, y_test, _ = load_dataset("test")
    X_test_scaled = scaler.transform(X_test)
    y_test_pred = clf.predict(X_test_scaled)
    test_acc = np.mean(y_test_pred == y_test)
    print(f"\n测试集准确率: {test_acc:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_test_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_test_pred)
    print("混淆矩阵:")
    print(cm)

    # 保存
    model_path = MODEL_DIR / "font_classifier.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "classifier": clf,
            "scaler": scaler,
            "class_names": class_names,
        }, f)
    print(f"\n模型已保存到: {model_path}")

    # 保存混淆矩阵用于实验
    np.save(MODEL_DIR / "confusion_matrix.npy", cm)
    np.save(MODEL_DIR / "feature_importance.npy",
            np.abs(clf.coef_).mean(axis=0) if clf.kernel == "linear" else np.zeros(1))


if __name__ == "__main__":
    main()

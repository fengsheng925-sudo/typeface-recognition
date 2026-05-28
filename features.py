"""
特征提取模块
从文字二值图像中提取 7 类手工特征，返回固定长度特征向量。

特征一览（共 ~66 维）：
  1. 笔画宽度    — 水平/垂直 run-length 统计 (4维)
  2. 字面率      — 黑像素占比 (1维)
  3. 轮廓 Hu 矩  — 7 个旋转缩放平移不变量 (7维)
  4. 投影特征    — 水平/垂直投影降采样 (20维)
  5. 笔画方向    — Sobel 梯度方向直方图 (8维)
  6. 网格密度    — 5×5 网格黑像素占比 (25维)
  7. 衬线检测    — 上下边缘突起检测 (1维)
"""

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# 预处理
# ---------------------------------------------------------------------------

def binarize(gray):
    """OTSU 二值化，返回黑色为前景的二值图（0=背景, 255=前景）。"""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


# ---------------------------------------------------------------------------
# 1. 笔画宽度特征 (4维)
# ---------------------------------------------------------------------------

def stroke_width_features(binary):
    """
    在二值图上做水平/垂直方向的 run-length 统计。
    返回 [横run中位数, 横run方差, 竖run中位数, 竖run方差]。
    宋体横细竖粗，黑体横竖等宽，这是区分核心。
    """
    def run_length_stats(arr_1d):
        """统计连续前景像素段的长度中位数和方差。"""
        runs = []
        count = 0
        for v in arr_1d:
            if v > 0:
                count += 1
            else:
                if count > 1:
                    runs.append(count)
                count = 0
        if count > 1:
            runs.append(count)
        if not runs:
            return 0.0, 0.0
        return np.median(runs), np.var(runs)

    h_runs, h_vars = [], []
    v_runs, v_vars = [], []

    rows, cols = binary.shape

    # 抽样行做水平 run-length
    for r in np.linspace(0, rows - 1, min(20, rows), dtype=int):
        med, var = run_length_stats(binary[r, :])
        h_runs.append(med)
        h_vars.append(var)

    # 抽样列做垂直 run-length
    for c in np.linspace(0, cols - 1, min(20, cols), dtype=int):
        med, var = run_length_stats(binary[:, c])
        v_runs.append(med)
        v_vars.append(var)

    return np.array([
        np.median(h_runs) if h_runs else 0,
        np.median(h_vars) if h_vars else 0,
        np.median(v_runs) if v_runs else 0,
        np.median(v_vars) if v_vars else 0,
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. 字面率 (1维)
# ---------------------------------------------------------------------------

def glyph_ratio(binary):
    """前景像素 / 图像总面积。黑体中宫大→字面率高，仿宋字形瘦→字面率低。"""
    return np.sum(binary > 0) / binary.size


# ---------------------------------------------------------------------------
# 3. 轮廓 Hu 矩 (7维)
# ---------------------------------------------------------------------------

def hu_moments_features(binary):
    """提取前景区域轮廓的 7 个 Hu 不变矩（log 变换）。"""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(7, dtype=np.float32)

    # 取最大轮廓
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 3:
        return np.zeros(7, dtype=np.float32)

    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments)
    hu = np.abs(hu.flatten())
    # log 变换防溢出
    hu = np.log(hu + 1e-10)
    return hu.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. 投影特征 (20维)
# ---------------------------------------------------------------------------

def projection_features(binary, bins=10):
    """水平/垂直投影各降采样到 bins 个值，反映笔画在空间上的疏密。"""
    h_proj = np.sum(binary > 0, axis=1).astype(np.float32)
    v_proj = np.sum(binary > 0, axis=0).astype(np.float32)

    # 归一化并降采样
    def downsample(arr, n):
        if len(arr) == 0:
            return np.zeros(n, dtype=np.float32)
        m = max(arr.max(), 1)
        arr = arr / m
        # 等宽分箱
        seg = len(arr) // n
        if seg < 1:
            seg = 1
        out = []
        for i in range(n):
            start = i * seg
            end = start + seg if i < n - 1 else len(arr)
            out.append(np.mean(arr[start:end]) if end > start else 0)
        return np.array(out, dtype=np.float32)

    return np.concatenate([downsample(h_proj, bins), downsample(v_proj, bins)])


# ---------------------------------------------------------------------------
# 5. 笔画方向特征 (8维)
# ---------------------------------------------------------------------------

def gradient_direction_features(gray, bins=8):
    """Sobel 边缘梯度方向直方图。宋体横竖边缘多，楷体方向分布均匀。"""
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    angle = np.arctan2(grad_y, grad_x) * 180 / np.pi  # [-180, 180]

    # 只统计强边缘
    mask = mag > np.percentile(mag, 70)
    angles = angle[mask]
    angles = np.abs(angles) % 180  # 对称化，方向只关心 0~180

    hist, _ = np.histogram(angles, bins=bins, range=(0, 180))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-10)
    return hist


# ---------------------------------------------------------------------------
# 6. 网格密度特征 (25维)
# ---------------------------------------------------------------------------

def grid_density_features(binary, grid=5):
    """5×5 均匀网格内黑像素占比，捕捉字形空间结构。"""
    h, w = binary.shape
    feats = []
    for i in range(grid):
        for j in range(grid):
            r1, r2 = i * h // grid, (i + 1) * h // grid
            c1, c2 = j * w // grid, (j + 1) * w // grid
            block = binary[r1:r2, c1:c2]
            feats.append(np.sum(block > 0) / block.size)
    return np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# 7. 衬线检测特征 (1维)
# ---------------------------------------------------------------------------

def serif_feature(binary):
    """
    检测顶部/底部区域的短水平突起。
    对顶部 20% 和底部 80% 区域做水平 run-length，
    短 run 的密度可反映衬线存在。
    """
    h, w = binary.shape
    top_zone = binary[:h // 5, :]
    bot_zone = binary[4 * h // 5:, :]

    def short_run_density(zone):
        """统计短于 w/10 的水平前景段的数量密度。"""
        short = 0
        total = 0
        threshold = max(2, w // 12)
        for row in zone:
            count = 0
            for v in row:
                if v > 0:
                    count += 1
                else:
                    if count > 1:
                        total += 1
                        if count < threshold:
                            short += 1
                    count = 0
            if count > 1:
                total += 1
                if count < threshold:
                    short += 1
        if total == 0:
            return 0.0
        return short / total

    return np.array([(short_run_density(top_zone) + short_run_density(bot_zone)) / 2],
                    dtype=np.float32)


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def extract_features(gray):
    """
    输入灰度图 (H, W)，返回一维特征向量 (66维)。
    """
    binary = binarize(gray)

    feats = np.concatenate([
        stroke_width_features(binary),       # 4
        [glyph_ratio(binary)],               # 1
        hu_moments_features(binary),         # 7
        projection_features(binary),         # 20
        gradient_direction_features(gray),   # 8
        grid_density_features(binary),       # 25
        serif_feature(binary),               # 1
        # ---- 总计 66 维 ----
    ])

    # NaN / inf 清理
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float32)


def feature_names():
    """返回特征名列表，用于分析。"""
    names = []
    names += [f"stroke_med_h", f"stroke_var_h", f"stroke_med_v", f"stroke_var_v"]
    names += ["glyph_ratio"]
    names += [f"hu_{i}" for i in range(7)]
    names += [f"proj_h_{i}" for i in range(10)]
    names += [f"proj_v_{i}" for i in range(10)]
    names += [f"grad_dir_{i}" for i in range(8)]
    names += [f"grid_{i}_{j}" for i in range(5) for j in range(5)]
    names += ["serif_ratio"]
    return names

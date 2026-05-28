"""
字符切分模块：将包含多字符的图像拆分为单个字符，供逐字识别。
"""

import numpy as np
import cv2


def segment_chars(gray, min_area=50, padding=4):
    """
    输入灰度图，返回切分出的字符图片列表及其 bbox。

    参数
    ----
    gray : np.ndarray, 灰度图 (H, W)
    min_area : int, 过滤掉面积小于此值的噪声块
    padding : int, 切出字符周围的白边像素数

    返回
    ----
    char_images : list of np.ndarray, 每个字符的灰度小图
    bboxes : list of (x, y, w, h), 每个字符在原图中的位置
    """
    h, w = gray.shape

    # OTSU 二值化，黑底白字 → 白底黑字，方便找轮廓
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 形态学闭运算，连接断开的笔画（如"说""明"的偏旁）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 找连通域
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue
        # 太细长的可能是噪声或标点
        aspect = bw / max(bh, 1)
        if aspect > 5 or aspect < 0.1:
            continue
        bboxes.append((x, y, bw, bh))

    if not bboxes:
        return [], []

    # 按阅读顺序排列：先按行分组，再行内从左到右
    bboxes = _sort_reading_order(bboxes)

    # 切出每个字符
    char_images = []
    valid_bboxes = []
    for x, y, bw, bh in bboxes:
        x1 = max(x - padding, 0)
        y1 = max(y - padding, 0)
        x2 = min(x + bw + padding, w)
        y2 = min(y + bh + padding, h)

        if x2 <= x1 or y2 <= y1:
            continue

        char_img = gray[y1:y2, x1:x2].copy()

        # 统一缩放到 128×128，保持特征提取的一致性
        char_img = _resize_keep_ratio(char_img, 128)

        char_images.append(char_img)
        valid_bboxes.append((x, y, bw, bh))

    return char_images, valid_bboxes


def _sort_reading_order(bboxes):
    """按阅读顺序排列 bbox：先按行（y坐标）分组，行内从左到右。"""
    if len(bboxes) <= 1:
        return bboxes

    # 按 y 坐标排序
    bboxes = sorted(bboxes, key=lambda b: b[1])

    # 分组：y 重叠超过 50% 的视为同一行
    lines = []
    current_line = [bboxes[0]]
    for bbox in bboxes[1:]:
        prev = current_line[-1]
        # 当前 bbox 与上一行的 y 范围重叠超过 50%
        prev_ymin, prev_ymax = prev[1], prev[1] + prev[3]
        cur_ymin, cur_ymax = bbox[1], bbox[1] + bbox[3]
        overlap = min(prev_ymax, cur_ymax) - max(prev_ymin, cur_ymin)
        overlap_ratio = overlap / max(prev[3], bbox[3], 1)
        if overlap_ratio > 0.5:
            current_line.append(bbox)
        else:
            lines.append(current_line)
            current_line = [bbox]
    lines.append(current_line)

    # 每行内按 x 从左到右排序
    result = []
    for line in lines:
        line_sorted = sorted(line, key=lambda b: b[0])
        result.extend(line_sorted)
    return result


def _resize_keep_ratio(gray, target_size):
    """等比缩放灰度图到 target_size×target_size，保持宽高比，补白边居中。"""
    h, w = gray.shape
    scale = (target_size - 10) / max(h, w)  # 留一些边距
    new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)

    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_size, target_size), 255, dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def draw_bboxes(gray, bboxes, color=0):
    """在原图上画出 bbox 框，用于可视化。"""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    for x, y, bw, bh in bboxes:
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0) if color == 0 else color, 2)
    return img

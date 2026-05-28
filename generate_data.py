"""
字体图片数据生成器
从系统字体渲染中英文单字图片，生成训练/测试集。
"""

import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---- 配置 ----
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
FONT_DIR = Path("C:/Windows/Fonts")

# 选定的目标字体
FONT_MAP = {
    # 中文字体
    "SimSun":       FONT_DIR / "simsun.ttc",
    "SimHei":       FONT_DIR / "simhei.ttf",
    "KaiTi":        FONT_DIR / "simkai.ttf",
    "FangSong":     FONT_DIR / "simfang.ttf",
    "MicrosoftYaHei": FONT_DIR / "msyh.ttc",
    "STKaiti":      FONT_DIR / "STKAITI.TTF",
    "YouYuan":      FONT_DIR / "SIMYOU.TTF",
    "LiSu":         FONT_DIR / "SIMLI.TTF",
    # 英文字体
    "Arial":        FONT_DIR / "arial.ttf",
    "TimesNewRoman": FONT_DIR / "times.ttf",
    "Georgia":      FONT_DIR / "georgia.ttf",
    "Calibri":      FONT_DIR / "calibri.ttf",
}

# 渲染用中文字符：覆盖基本笔画结构
CN_CHARS = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就"
    "分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得"
    "经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制"
    "机当使点从业本去把性应开它合因只从想前心样长又么天内间很手第看"
    "关其此问头文道明回走建见将外马美山从正日花没看提先人天么"
)

EN_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

# 针对每种字体决定生成 CN / EN / 两者
FONT_LANG = {
    "SimSun": "cn", "SimHei": "cn", "KaiTi": "cn", "FangSong": "cn",
    "MicrosoftYaHei": "cn", "STKaiti": "cn", "YouYuan": "cn", "LiSu": "cn",
    "Arial": "en", "TimesNewRoman": "en", "Georgia": "en", "Calibri": "en",
}

FONT_SIZES = [8, 10, 12, 14, 16, 18, 24, 32, 40, 56, 72]
SAMPLES_PER_FONT = 2000      # 每种字体训练样本数
TEST_PER_FONT = 400
IMAGE_SIZE = 128              # 输出正方形图片边长

random.seed(42)
np.random.seed(42)


def render_char(char, font_path, font_size, image_size=IMAGE_SIZE):
    """渲染单个字符为灰度图，居中放置。"""
    img = Image.new("L", (image_size, image_size), 255)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except Exception:
        return None

    # 获取字符包围盒，居中绘制
    bbox = draw.textbbox((0, 0), char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (image_size - tw) / 2 - bbox[0]
    y = (image_size - th) / 2 - bbox[1]
    draw.text((x, y), char, fill=0, font=font)
    return img


def apply_screen_sim(img):
    """
    模拟屏幕截图中的文字退化效果：
    缩小再放大，产生类似 ClearType 抗锯齿 + segment 缩放后的柔化边缘。
    """
    w, h = img.size
    # 缩小到 25%-50%，模拟小字号截图的低分辨率
    scale = random.uniform(0.2, 0.5)
    small_w = max(int(w * scale), 16)
    small_h = max(int(h * scale), 16)
    img_small = img.resize((small_w, small_h), Image.BILINEAR)
    # 放大回原尺寸，产生插值柔化
    img_back = img_small.resize((w, h), Image.BILINEAR)
    # 轻微模糊模拟抗锯齿
    img_back = img_back.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))
    return img_back


def apply_augment(img):
    """随机增强：旋转、噪声、模糊、屏幕模拟。"""
    # 50% 概率模拟屏幕退化效果（这是关键改进）
    if random.random() < 0.5:
        img = apply_screen_sim(img)

    # 随机旋转 -6° ~ +6°
    angle = random.uniform(-6, 6)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)

    # 20% 概率加高斯噪声
    if random.random() < 0.2:
        arr = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, random.uniform(2, 8), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # 15% 概率加高斯模糊
    if random.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

    return img


def generate_for_font(font_name, split="train"):
    """为一种字体生成全部样本。"""
    font_path = FONT_MAP[font_name]
    lang = FONT_LANG[font_name]
    num = SAMPLES_PER_FONT if split == "train" else TEST_PER_FONT

    out_dir = DATA_DIR / split / font_name
    out_dir.mkdir(parents=True, exist_ok=True)

    chars = CN_CHARS if lang == "cn" else EN_CHARS
    meta = []  # (filename, char, font_size)

    for i in range(num):
        char = random.choice(chars)
        size = random.choice(FONT_SIZES)
        fname = f"{i:05d}.png"

        img = render_char(char, font_path, size)
        if img is None:
            continue

        if split == "train":
            img = apply_augment(img)

        img.save(out_dir / fname)
        meta.append((fname, char, size))

    # 写 metadata
    with open(out_dir / "meta.txt", "w", encoding="utf-8") as f:
        for fn, ch, sz in meta:
            f.write(f"{fn}\t{ch}\t{sz}\n")

    print(f"  [{split}] {font_name}: {len(meta)} samples")


def main():
    print("开始生成数据...")
    for name in FONT_MAP:
        generate_for_font(name, "train")
        generate_for_font(name, "test")
    print(f"\n完成！数据保存在: {DATA_DIR}")

    # 统计
    total_train = sum(
        len(list((DATA_DIR / "train" / d).glob("*.png"))) for d in (DATA_DIR / "train").iterdir() if d.is_dir()
    )
    total_test = sum(
        len(list((DATA_DIR / "test" / d).glob("*.png"))) for d in (DATA_DIR / "test").iterdir() if d.is_dir()
    )
    print(f"训练集: {total_train} 张, 测试集: {total_test} 张")


if __name__ == "__main__":
    main()

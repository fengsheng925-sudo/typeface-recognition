"""
字体识别 GUI
Tkinter 图形界面：选择图片 → 显示识别结果。
支持单字体检测和多字体检测两种模式。
"""

import pickle
import sys
from pathlib import Path
from collections import Counter
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk, ImageGrab, ImageDraw
import cv2

from features import extract_features
from segment import segment_chars

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "font_classifier.pkl"


class FontRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Font Recognition — 字体识别")
        self.root.geometry("780x560")
        self.root.configure(bg="#F5F5F5")

        self.multi_mode = tk.BooleanVar(value=False)  # False=单字体, True=多字体

        if not MODEL_PATH.exists():
            tk.Label(root, text="错误: 未找到模型\n请先运行 python train.py", fg="red", font=("", 14)).pack()
            return

        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        self.clf = data["classifier"]
        self.scaler = data["scaler"]
        self.class_names = data["class_names"]

        self._build_ui()

    def _build_ui(self):
        # 顶部工具栏
        top = tk.Frame(self.root, bg="#FFFFFF", padx=10, pady=10)
        top.pack(fill="x")

        tk.Label(top, text="字体识别", font=("Microsoft YaHei", 16, "bold"),
                 bg="#FFFFFF", fg="#2C3E50").pack(side="left")

        # 模式切换
        mode_frame = tk.Frame(top, bg="#FFFFFF")
        mode_frame.pack(side="left", padx=30)

        tk.Label(mode_frame, text="模式:", font=("", 10), bg="#FFFFFF").pack(side="left")
        self.btn_single = tk.Button(mode_frame, text="单字体", command=self._set_single,
                                     font=("", 10), bg="#3498DB", fg="white",
                                     padx=12, pady=3, cursor="hand2", relief="sunken")
        self.btn_single.pack(side="left", padx=2)
        self.btn_multi = tk.Button(mode_frame, text="多字体", command=self._set_multi,
                                    font=("", 10), bg="#95A5A6", fg="white",
                                    padx=12, pady=3, cursor="hand2", relief="raised")
        self.btn_multi.pack(side="left", padx=2)

        # 右侧按钮
        self.btn_open = tk.Button(top, text="选择图片", command=self.load_image,
                                  font=("", 11), bg="#E74C3C", fg="white",
                                  padx=20, pady=5, cursor="hand2")
        self.btn_open.pack(side="right", padx=5)

        self.btn_paste = tk.Button(top, text="从剪贴板", command=self.from_clipboard,
                                   font=("", 11), bg="#2ECC71", fg="white",
                                   padx=20, pady=5, cursor="hand2")
        self.btn_paste.pack(side="right", padx=5)

        # 主内容区
        main = tk.Frame(self.root, bg="#F5F5F5")
        main.pack(fill="both", expand=True, padx=20, pady=10)

        # 左侧：图片显示区
        self.img_frame = tk.Label(main, text="点击「选择图片」加载", font=("", 12),
                                  bg="#ECF0F1", fg="#7F8C8D", width=45, height=18, relief="groove")
        self.img_frame.pack(side="left", padx=(0, 15))

        # 右侧：结果面板
        right = tk.Frame(main, bg="#F5F5F5")
        right.pack(side="left", fill="both", expand=True)

        self.lbl_result_title = tk.Label(right, text="识别结果", font=("Microsoft YaHei", 13, "bold"),
                                         bg="#F5F5F5", fg="#2C3E50")
        self.lbl_result_title.pack(anchor="w", pady=(0, 5))

        self.lbl_mode_hint = tk.Label(right, text="[单字体模式]", font=("", 9),
                                      bg="#F5F5F5", fg="#7F8C8D")
        self.lbl_mode_hint.pack(anchor="w", pady=(0, 8))

        self.result_tree = ttk.Treeview(right, columns=("prob", "bar"), show="headings", height=14)
        self.result_tree.heading("#0", text="字体")
        self.result_tree.heading("prob", text="概率")
        self.result_tree.heading("bar", text="置信度")
        self.result_tree.column("#0", width=140)
        self.result_tree.column("prob", width=60, anchor="center")
        self.result_tree.column("bar", width=200)
        self.result_tree.pack(fill="both", expand=True)

        # 状态栏
        self.status = tk.Label(self.root, text=f"就绪  |  支持 {len(self.class_names)} 种字体",
                               font=("", 9), bg="#ECF0F1", fg="#7F8C8D", anchor="w",
                               padx=10, pady=3)
        self.status.pack(fill="x", side="bottom")

    def _set_single(self):
        self.multi_mode.set(False)
        self.btn_single.config(bg="#3498DB", relief="sunken")
        self.btn_multi.config(bg="#95A5A6", relief="raised")
        self.lbl_mode_hint.config(text="[单字体模式] — 整张图判断一种字体")

    def _set_multi(self):
        self.multi_mode.set(True)
        self.btn_multi.config(bg="#E67E22", relief="sunken")
        self.btn_single.config(bg="#95A5A6", relief="raised")
        self.lbl_mode_hint.config(text="[多字体模式] — 切分字符后逐字识别")

    def load_image(self):
        path = filedialog.askopenfilename(
            title="选择文字图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("所有文件", "*.*")]
        )
        if path:
            self.predict(path)

    def from_clipboard(self):
        try:
            img = ImageGrab.grabclipboard()
            if img is None:
                self.status.config(text="剪贴板中没有图片")
                return
            tmp = ROOT / "data" / "_clipboard_temp.png"
            img.save(tmp)
            self.predict(tmp)
        except Exception as e:
            self.status.config(text=f"剪贴板读取失败: {e}")

    # ------------------------------------------------------------------
    # 预测入口：根据模式分发
    # ------------------------------------------------------------------

    def predict(self, path):
        try:
            pil_img = Image.open(path).convert("L")
        except Exception as e:
            self.status.config(text=f"无法打开图片: {e}")
            return

        if self.multi_mode.get():
            self._predict_multi(pil_img, path)
        else:
            self._predict_single(pil_img)

    # ------------------------------------------------------------------
    # 单字体检测
    # ------------------------------------------------------------------

    def _predict_single(self, pil_img):
        thumb = pil_img.copy()
        thumb.thumbnail((340, 300), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(thumb)
        self.img_frame.config(image=tk_img, text="")
        self.img_frame.image = tk_img

        gray = np.array(pil_img)
        feats = extract_features(gray).reshape(1, -1)
        feats = self.scaler.transform(feats)
        probs = self.clf.predict_proba(feats)[0]

        self._show_results(probs)

        top1 = self.class_names[np.argmax(probs)]
        self.status.config(text=f"识别结果: {top1}  (置信度 {probs.max():.1%})")

    # ------------------------------------------------------------------
    # 多字体检测
    # ------------------------------------------------------------------

    def _predict_multi(self, pil_img, path):
        gray = np.array(pil_img)
        char_imgs, bboxes = segment_chars(gray)

        # 在原图上画 bbox 和标签
        display_img = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(display_img)

        font_votes = Counter()
        char_info = []

        for i, (cimg, bbox) in enumerate(zip(char_imgs, bboxes)):
            feats = extract_features(cimg).reshape(1, -1)
            feats = self.scaler.transform(feats)
            probs = self.clf.predict_proba(feats)[0]
            top_idx = np.argmax(probs)
            top_font = self.class_names[top_idx]
            top_prob = probs[top_idx]

            font_votes[top_font] += 1
            x, y, bw, bh = bbox
            char_info.append((bbox, top_font, top_prob))

            # 画框 + 字体名标签
            color = (46, 204, 113) if top_prob > 0.5 else (231, 76, 60)
            draw.rectangle([x, y, x + bw, y + bh], outline=color, width=2)
            draw.text((x, max(y - 12, 0)), f"{i+1}:{top_font}", fill=color)

        # 显示标注后的图
        thumb = display_img.copy()
        thumb.thumbnail((340, 300), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(thumb)
        self.img_frame.config(image=tk_img, text="")
        self.img_frame.image = tk_img

        # 显示字体分布
        total = len(char_info)
        self._show_font_distribution(font_votes, total, char_info)

    # ------------------------------------------------------------------
    # 结果显示
    # ------------------------------------------------------------------

    def _show_results(self, probs):
        """单字体模式：概率排序显示。"""
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)

        top_idx = np.argsort(probs)[::-1]
        for rank, idx in enumerate(top_idx):
            name = self.class_names[idx]
            prob = probs[idx]
            bar = f"{name:16s}  {'█' * int(prob * 25)}"
            tag = "top1" if rank == 0 else ""
            self.result_tree.insert("", "end", text=name, values=(f"{prob:.3f}", bar), tags=tag)

        self.result_tree.tag_configure("top1", background="#D5F5E3",
                                       font=("Microsoft YaHei", 10, "bold"))

    def _show_font_distribution(self, font_votes, total, char_info):
        """多字体模式：显示字体分布 + 逐字结果。"""
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)

        # 字体分布
        sorted_fonts = sorted(font_votes.items(), key=lambda x: x[1], reverse=True)
        for font, count in sorted_fonts:
            ratio = count / total
            n_blocks = int(ratio * 25)
            bar = f"{font:16s}  {'█' * n_blocks}  {count}/{total}"
            tag = "major" if ratio >= 0.3 else ""
            self.result_tree.insert("", "end", text=font, values=(f"{ratio:.2f}", bar), tags=tag)

        self.result_tree.tag_configure("major", background="#D5F5E3",
                                       font=("Microsoft YaHei", 10, "bold"))

        # 逐字分隔线
        self.result_tree.insert("", "end", text="──── 逐字详情 ────", values=("", ""))

        for i, (bbox, font, prob) in enumerate(char_info):
            x, y, bw, bh = bbox
            bar = f"#{i+1:2d} @({x:3d},{y:3d}) {font:16s}"
            self.result_tree.insert("", "end", text=f"字{i+1}", values=(f"{prob:.3f}", bar))

        top = sorted_fonts[0] if sorted_fonts else ("?", 0)
        self.status.config(
            text=f"共 {total} 个字符 | 主要字体: {top[0]} ({top[1]}/{total})")


def main():
    root = tk.Tk()
    app = FontRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

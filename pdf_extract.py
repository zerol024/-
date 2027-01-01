# -*- coding: utf-8 -*-
"""V1.4.1 PDF 原生文字层提取实验；不调用 OCR 或大模型，不修改源文件。"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DPI = 200  # 与现有 app.py 的 create_preview 一致


# 1. 将 PyMuPDF 未旋转页面坐标(pt)转换为渲染图片坐标(px)
def to_pixels(bbox, matrix, pix):
    r = pymupdf.Rect(bbox) * matrix
    return [
        round(r.x0 - pix.x, 3), round(r.y0 - pix.y, 3),
        round(r.x1 - pix.x, 3), round(r.y1 - pix.y, 3),
    ]


# 2. 从指定 PDF 页面提取行、单词、字符及其原始坐标
# 返回图片和统一的数据结构，后续坐标匹配模块可直接调用。
def extract_pdf_page(pdf_path, page_number=1, dpi=DEFAULT_DPI):
    with pymupdf.open(str(pdf_path)) as doc:
        if doc.needs_pass:
            raise ValueError("PDF 已加密，当前实验不支持密码输入。")
        if not 1 <= page_number <= len(doc):
            raise ValueError(f"页码必须在 1 到 {len(doc)} 之间。")
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        # 页面旋转在前，DPI 缩放在后；减去 pixmap 的像素原点。
        matrix = page.rotation_matrix * pymupdf.Matrix(dpi / 72, dpi / 72)

        def record(text, bbox):
            return {"text": text,
                    "bbox_pt": [round(float(v), 4) for v in bbox],
                    "bbox_px": to_pixels(bbox, matrix, pix)}

        # RAWDICT 提供字符级坐标，保留原始文字，不在此阶段猜测含义。
        flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        raw = page.get_text("rawdict", flags=flags, sort=False)
        lines = []
        for block in raw["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                chars = [record(c["c"], c["bbox"])
                         for span in line.get("spans", [])
                         for c in span.get("chars", [])]
                text = "".join(c["text"] for c in chars)
                if not text.strip():
                    continue
                item = record(text, line["bbox"])
                item.update(line_id=len(lines) + 1, direction=list(line["dir"]),
                            chars=chars)
                lines.append(item)
        words = []
        for x0, y0, x1, y1, text, block_no, line_no, word_no in page.get_text("words", sort=False):
            item = record(text, (x0, y0, x1, y1))
            item.update(block_no=block_no, line_no=line_no, word_no=word_no)
            words.append(item)
        data = {
            "source": "pdf_text_layer", "pdf_name": Path(pdf_path).name,
            "page_number": page_number, "page_count": len(doc),
            "dpi": dpi, "page_rotation": page.rotation,
            "page_size_pt": [page.rect.width, page.rect.height],
            "image_size_px": [pix.width, pix.height],
            "pixel_origin": [pix.x, pix.y],
            "coordinate_system": "bbox_pt: unrotated MuPDF top-left points; bbox_px: rendered page top-left pixels",
            "line_count": len(lines), "word_count": len(words),
            "char_count": sum(len(l["chars"]) for l in lines),
            "has_text": bool(lines), "lines": lines, "words": words,
        }
    return image, data


# 3. 绘制绿色文字行定位框，只用于检查，不是正式气泡编号。
def draw_text_boxes(image, data):
    check = image.copy()
    draw = ImageDraw.Draw(check)
    for line in data["lines"]:
        x0, y0, x1, y1 = line["bbox_px"]
        if all(math.isfinite(v) for v in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0:
            draw.rectangle((x0, y0, x1, y1), outline=(0, 165, 70), width=2)
    return check


# 4. 独立运行入口：保存实验输出，不覆盖现有 results 或 demo_results。





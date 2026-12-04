#!/usr/bin/env python3
"""Printable ArUco targets and a centre cross as one HTML page, true size in millimetres.

    python make_aruco_sheet.py --size 30 --ids 0,1,2,3,4,5,6,7 --out aruco_sheet_30mm.html

--size is the OUTER black square of each marker (the usual definition). Every marker gets a white margin
so it can be cut out and stuck on a dark or wooden surface. A separate centre cross follows the markers.
Needs OpenCV (cv2.aruco) only to get the bit pattern.
"""
import argparse
import html
import sys

import cv2
import numpy as np

PAGE_W, PAGE_H, EDGE = 210.0, 297.0, 10.0  # A4 in mm, and the unprinted edge we keep clear
GAP = 8.0


def marker_modules(dictionary, marker_id):
    """6x6 matrix of 0/1 (1 = black), including the 1-module black border."""
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, 6)
    return (img < 128).astype(np.uint8)


def build(size_mm, ids, dict_name="DICT_4X4_50"):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    mod = size_mm / 6.0
    margin = max(5.0, mod)  # white quiet zone around the black square
    cell = size_mm + 2 * margin
    cols = max(1, int((PAGE_W - 2 * EDGE + GAP) // (cell + GAP)))
    parts, mats = [], {}
    for n, mid in enumerate(ids):
        r, c = divmod(n, cols)
        x0 = EDGE + c * (cell + GAP)
        y0 = 62.0 + r * (cell + GAP + 7)
        if y0 + cell + 7 > PAGE_H - EDGE:
            sys.exit("too many markers for one A4 page at this size")
        m = marker_modules(dictionary, mid)
        mats[mid] = m
        parts.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{cell:.2f}" height="{cell:.2f}" fill="#fff" stroke="#999" stroke-width="0.15" stroke-dasharray="1.5 1.5"/>')
        bx, by = x0 + margin, y0 + margin
        for i in range(6):
            for j in range(6):
                if m[i, j]:
                    parts.append(f'<rect x="{bx + j * mod:.3f}" y="{by + i * mod:.3f}" width="{mod + 0.01:.3f}" height="{mod + 0.01:.3f}" fill="#000"/>')
        parts.append(f'<text x="{x0 + cell / 2:.2f}" y="{y0 + cell + 5:.2f}" text-anchor="middle" font-size="4" font-family="sans-serif" fill="#000">ID {mid}  ({size_mm:g} mm)</text>')
    r, c = divmod(len(ids), cols)
    x0 = EDGE + c * (cell + GAP)
    y0 = 62.0 + r * (cell + GAP + 7)
    if x0 + cell > PAGE_W - EDGE or y0 + cell + 7 > PAGE_H - EDGE:
        sys.exit("markers and centre cross do not fit on one A4 page at this size")
    cx, cy = x0 + cell / 2, y0 + cell / 2
    half_span = size_mm / 3.0
    parts.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{cell:.2f}" height="{cell:.2f}" fill="#fff" stroke="#999" stroke-width="0.15" stroke-dasharray="1.5 1.5"/>')
    parts.append(f'<line x1="{cx - half_span:.2f}" y1="{cy:.2f}" x2="{cx + half_span:.2f}" y2="{cy:.2f}" stroke="#000" stroke-width="0.4"/>')
    parts.append(f'<line x1="{cx:.2f}" y1="{cy - half_span:.2f}" x2="{cx:.2f}" y2="{cy + half_span:.2f}" stroke="#000" stroke-width="0.4"/>')
    parts.append(f'<text x="{cx:.2f}" y="{y0 + cell + 5:.2f}" text-anchor="middle" font-size="4" font-family="sans-serif" fill="#000">中心十字</text>')
    return parts, mats


def verify(mats, size_mm, dict_name="DICT_4X4_50"):
    """Render the exact bit matrices that go into the page and make sure OpenCV reads them back."""
    ppm = 12  # pixels per mm
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    det = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    ok = True
    for mid, m in mats.items():
        cellpx = int(size_mm * ppm / 6)
        big = np.kron(1 - m, np.ones((cellpx, cellpx), np.uint8)) * 255
        pad = cellpx * 2
        canvas = cv2.copyMakeBorder(big, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        _, ids, _ = det.detectMarkers(canvas)
        found = [] if ids is None else [int(i) for i in ids.ravel()]
        if found != [mid]:
            ok = False
            print(f"  VERIFY FAIL: drew ID {mid}, OpenCV read {found}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=30.0, help="outer black square, mm (default 30)")
    ap.add_argument("--ids", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",") if x.strip() != ""]
    parts, mats = build(a.size, ids)
    ok = verify(mats, a.size)
    out = a.out or f"aruco_sheet_{a.size:g}mm.html"
    svg = "\n".join(parts)
    title = html.escape("ArUco 标签页(DICT_4X4_50)")
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>
  @page {{ size: A4; margin: 0 }}
  html, body {{ margin: 0; padding: 0; background: #fff }}
  svg {{ display: block; width: {PAGE_W}mm; height: {PAGE_H}mm }}
  @media screen {{ body {{ background: #ddd }} svg {{ margin: 8px auto; background: #fff; box-shadow: 0 0 6px #888 }} }}
</style></head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W}mm" height="{PAGE_H}mm" viewBox="0 0 {PAGE_W} {PAGE_H}">
<text x="{EDGE}" y="16" font-size="6" font-family="sans-serif" font-weight="bold">ArUco 标签 · DICT_4X4_50 · 黑色方块边长 {a.size:g} mm</text>
<text x="{EDGE}" y="24" font-size="3.6" font-family="sans-serif">1. 打印设置:缩放 100%(实际大小),不要选“适应页面”;边距选“无”;纸张 A4;用哑光纸。</text>
<text x="{EDGE}" y="30" font-size="3.6" font-family="sans-serif">2. 打印后用尺量下面这条线,必须是 100 mm。不是的话,标签尺寸会不准,毫米换算会整体偏差。</text>
<text x="{EDGE}" y="36" font-size="3.6" font-family="sans-serif">3. 沿虚线剪下：ID 0–3 放四角，ID 4–7 放边中点，十字放中心；保持同一平面。</text>
<text x="{EDGE}" y="42" font-size="3.6" font-family="sans-serif">4. 用指针对准标定点并记录机器 X、Y；再在网页点击同一点，填入「平台标定」表。</text>
<line x1="{EDGE}" y1="52" x2="{EDGE + 100}" y2="52" stroke="#000" stroke-width="0.4"/>
<line x1="{EDGE}" y1="49.5" x2="{EDGE}" y2="54.5" stroke="#000" stroke-width="0.4"/>
<line x1="{EDGE + 100}" y1="49.5" x2="{EDGE + 100}" y2="54.5" stroke="#000" stroke-width="0.4"/>
<text x="{EDGE + 104}" y="53.2" font-size="3.6" font-family="sans-serif">= 100 mm</text>
{svg}
</svg></body></html>
"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}: {len(ids)} markers + 1 centre cross, {a.size:g} mm, readback check {'OK' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

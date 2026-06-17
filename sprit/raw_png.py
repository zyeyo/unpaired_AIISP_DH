# import rawpy
# import cv2
# import numpy as np
#
# # 替换成你的ARW路径
# arw_path = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\visual_result1\001_wood2_IMG_20251208_055231.raw"
# save_png_path = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\visual_result1\image2.png"
#
# # 读取ARW，完全不做任何ISP处理
# with rawpy.imread(arw_path) as raw:
#     # 【关键】直接取出 原始拜耳RAW数组，无白平衡、无去马赛克、无调色
#     bayer_raw = raw.raw_image.copy()
#
# # 保存为 16bit 无损单通道PNG
# cv2.imwrite(save_png_path, bayer_raw.astype(np.uint16))
#
# print("转换完成！输出：原始拜耳16bit PNG")

import os
import cv2
import numpy as np
from pathlib import Path


# =========================
# 路径配置
# =========================

raw_dir = r"E:\Workproj\raw2rgbdataset\raw"

save_model_dir = r"E:\Workproj\raw2rgbdataset\raw_for_model_png"
save_preview_dir = r"E:\Workproj\raw2rgbdataset\raw_preview_png"

width = 4032
height = 3024

crop_to_4000x3000 = False

os.makedirs(save_model_dir, exist_ok=True)
os.makedirs(save_preview_dir, exist_ok=True)


def unpack_raw10(data):
    if data.size % 5 != 0:
        raise ValueError(f"RAW10 数据长度不是 5 的倍数，当前长度: {data.size}")

    data = data.reshape(-1, 5).astype(np.uint16)

    p0 = (data[:, 0] << 2) | ((data[:, 4] >> 0) & 0x03)
    p1 = (data[:, 1] << 2) | ((data[:, 4] >> 2) & 0x03)
    p2 = (data[:, 2] << 2) | ((data[:, 4] >> 4) & 0x03)
    p3 = (data[:, 3] << 2) | ((data[:, 4] >> 6) & 0x03)

    return np.stack([p0, p1, p2, p3], axis=1).reshape(-1)


def process_one_raw(raw_path):
    raw_path = Path(raw_path)

    print("\n==============================")
    print("正在处理:", raw_path.name)

    save_model_png_path = Path(save_model_dir) / f"{raw_path.stem}_for_model.png"
    save_preview_png_path = Path(save_preview_dir) / f"{raw_path.stem}_preview.png"

    file_size = os.path.getsize(raw_path)
    expected_size = width * height * 10 // 8

    print("文件大小:", file_size)
    print("期望 RAW10 大小:", expected_size)

    if file_size != expected_size:
        print("跳过：文件大小不匹配，请检查宽高或 RAW 格式")
        return False

    data = np.fromfile(raw_path, dtype=np.uint8)

    bayer_raw = unpack_raw10(data)
    bayer_raw = bayer_raw.reshape((height, width))

    print("解包后:")
    print("shape:", bayer_raw.shape)
    print("dtype:", bayer_raw.dtype)
    print("min:", bayer_raw.min())
    print("max:", bayer_raw.max())
    print("mean:", bayer_raw.mean())

    if crop_to_4000x3000:
        target_w = 4000
        target_h = 3000

        x0 = (width - target_w) // 2
        y0 = (height - target_h) // 2

        x0 = x0 // 2 * 2
        y0 = y0 // 2 * 2

        bayer_raw = bayer_raw[y0:y0 + target_h, x0:x0 + target_w]

        print("裁剪后:")
        print("shape:", bayer_raw.shape)
        print("crop x0:", x0)
        print("crop y0:", y0)
        print("min:", bayer_raw.min())
        print("max:", bayer_raw.max())
        print("mean:", bayer_raw.mean())

    # 给模型用：不左移，不归一化，不做 ISP
    model_png = bayer_raw.astype(np.uint16)
    cv2.imwrite(str(save_model_png_path), model_png)

    # 读回来验证 PNG 是否保存正常
    check = cv2.imread(str(save_model_png_path), cv2.IMREAD_UNCHANGED)

    if check is None:
        print("PNG 回读失败:", save_model_png_path)
        return False

    print("\nPNG 回读检查:")
    print("shape:", check.shape)
    print("dtype:", check.dtype)
    print("min:", check.min())
    print("max:", check.max())
    print("mean:", check.mean())
    print("是否和原始数组完全一致:", np.array_equal(check, model_png))

    # 给人眼看的预览图，不要送进模型
    preview_png = (bayer_raw.astype(np.uint16) << 6)
    cv2.imwrite(str(save_preview_png_path), preview_png)

    print("\n保存完成:")
    print("模型输入 PNG:", save_model_png_path)
    print("预览 PNG:", save_preview_png_path)

    return True


def main():
    raw_dir_path = Path(raw_dir)

    raw_files = sorted(raw_dir_path.glob("*.raw"))

    print("RAW 文件夹:", raw_dir_path)
    print("找到 RAW 文件数量:", len(raw_files))

    if len(raw_files) == 0:
        print("没有找到 .raw 文件，请检查 raw_dir 路径")
        return

    success_count = 0
    skip_count = 0
import os
import csv
import cv2
import numpy as np
from pathlib import Path

# ============================================================
# 只需要改这里
# ============================================================

RAW_PNG_DIR = r"E:\Workproj\raw2rgbdataset\raw_preview_png"   # 你的 RAW 转出来的 _for_model.png 文件夹
JPG_DIR = r"E:\Workproj\raw2rgbdataset\rgb"                    # 对应的 JPG 文件夹

OUT_CSV = r"E:\Workproj\raw2rgbdataset\alignment_check_report.csv"
PREVIEW_DIR = r"E:\Workproj\raw2rgbdataset\alignment_check_preview"
SAVE_PREVIEW = True

# JPG 通常是 4000x3000；脚本也会自动从 jpg 读取尺寸
EXPECTED_JPG_W = 4000
EXPECTED_JPG_H = 3000

# 如果 RAW 是 Bayer，后续真正裁剪最好从偶数坐标开始，避免 Bayer pattern 错位。
# 这里验证时也默认只搜索偶数 offset。
EVEN_OFFSET_ONLY = True

# 匹配分数计算时缩小到这个尺寸以内，加速。越大越准，但越慢。
MAX_EVAL_SIDE = 3000

# 文件名后缀：RAW PNG 可能叫 xxx_for_model.png 或 xxx_preview.png
RAW_SUFFIXES_TO_STRIP = ["_for_model", "_preview"]

# 判断阈值
SCORE_MARGIN = 0.05      # crop_score 比 resize_score 高多少才认为 crop 更好
SHIFT_GOOD_PX = 5.0      # 局部最大位移小于这个，认为几何基本一致
SHIFT_WARN_PX = 10.0     # 大于这个，说明可能有缩放/畸变/不对应

# ============================================================


def strip_raw_suffix(stem: str) -> str:
    s = stem
    for suf in RAW_SUFFIXES_TO_STRIP:
        if s.endswith(suf):
            s = s[:-len(suf)]
    return s


def build_jpg_map(jpg_dir: Path):
    jpg_map = {}
    exts = ["*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG"]
    for pattern in exts:
        for p in jpg_dir.glob(pattern):
            jpg_map[p.stem.lower()] = p
    return jpg_map


def find_matching_jpg(raw_png_path: Path, jpg_map: dict):
    base = strip_raw_suffix(raw_png_path.stem).lower()

    if base in jpg_map:
        return jpg_map[base]

    # 兜底：如果 jpg 文件名里包含 raw 的 base，或者 raw 的 base 包含 jpg 的 stem
    candidates = []
    for stem, p in jpg_map.items():
        if base in stem or stem in base:
            candidates.append(p)

    if len(candidates) == 1:
        return candidates[0]

    return None


def normalize01(img):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [1, 99])
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max())
    out = (img - lo) / (hi - lo + 1e-6)
    return np.clip(out, 0.0, 1.0)


def edge_map(img):
    img = normalize01(img)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    return normalize01(edge)


def ncc(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = a - a.mean()
    b = b - b.mean()
    denom = a.std() * b.std() + 1e-6
    return float((a * b).mean() / denom)


def resize_for_eval(img, target_w, target_h):
    # 统一缩到 target_w x target_h
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


def get_eval_size(w, h, max_side):
    scale = min(max_side / max(w, h), 1.0)
    ew = max(64, int(round(w * scale)))
    eh = max(64, int(round(h * scale)))
    return ew, eh, scale


def crop_model_search(raw_gray, jpg_gray):
    raw_h, raw_w = raw_gray.shape[:2]
    jpg_h, jpg_w = jpg_gray.shape[:2]

    max_x = raw_w - jpg_w
    max_y = raw_h - jpg_h
    if max_x < 0 or max_y < 0:
        raise ValueError(f"RAW PNG 尺寸比 JPG 小，无法 crop：raw={raw_w}x{raw_h}, jpg={jpg_w}x{jpg_h}")

    eval_w, eval_h, _ = get_eval_size(jpg_w, jpg_h, MAX_EVAL_SIDE)
    jpg_eval = resize_for_eval(jpg_gray, eval_w, eval_h)
    jpg_edge = edge_map(jpg_eval)

    step = 2 if EVEN_OFFSET_ONLY else 1

    best = {
        "x": None,
        "y": None,
        "score": -999.0,
    }

    for y in range(0, max_y + 1, step):
        for x in range(0, max_x + 1, step):
            crop = raw_gray[y:y + jpg_h, x:x + jpg_w]
            crop_eval = resize_for_eval(crop, eval_w, eval_h)
            crop_edge = edge_map(crop_eval)
            score = ncc(crop_edge, jpg_edge)

            if score > best["score"]:
                best = {"x": x, "y": y, "score": score}

    return best


def resize_model_score(raw_gray, jpg_gray):
    jpg_h, jpg_w = jpg_gray.shape[:2]
    eval_w, eval_h, _ = get_eval_size(jpg_w, jpg_h, MAX_EVAL_SIDE)

    raw_resized = cv2.resize(raw_gray, (jpg_w, jpg_h), interpolation=cv2.INTER_AREA)

    raw_eval = resize_for_eval(raw_resized, eval_w, eval_h)
    jpg_eval = resize_for_eval(jpg_gray, eval_w, eval_h)

    return ncc(edge_map(raw_eval), edge_map(jpg_eval))


def local_shift_test(raw_crop, jpg_gray, grid=4):
    h, w = jpg_gray.shape[:2]
    eval_w, eval_h, scale = get_eval_size(w, h, MAX_EVAL_SIDE)

    raw_eval = resize_for_eval(raw_crop, eval_w, eval_h)
    jpg_eval = resize_for_eval(jpg_gray, eval_w, eval_h)

    raw_edge = edge_map(raw_eval)
    jpg_edge = edge_map(jpg_eval)

    shifts = []
    for gy in range(grid):
        for gx in range(grid):
            y0 = gy * eval_h // grid
            y1 = (gy + 1) * eval_h // grid
            x0 = gx * eval_w // grid
            x1 = (gx + 1) * eval_w // grid

            a = raw_edge[y0:y1, x0:x1].astype(np.float32)
            b = jpg_edge[y0:y1, x0:x1].astype(np.float32)

            if a.shape[0] < 32 or a.shape[1] < 32:
                continue

            # phaseCorrelate 返回 b 相对于 a 的平移估计
            shift, response = cv2.phaseCorrelate(a, b)
            dx = shift[0] / max(scale, 1e-6)
            dy = shift[1] / max(scale, 1e-6)

            # response 太低通常表示该块纹理不足或匹配不可靠
            if response > 0.02:
                shifts.append((dx, dy, response))

    if len(shifts) == 0:
        return None

    shifts = np.array(shifts, dtype=np.float32)
    mag = np.sqrt(shifts[:, 0] ** 2 + shifts[:, 1] ** 2)

    return {
        "shift_mean_px": float(mag.mean()),
        "shift_max_px": float(mag.max()),
        "valid_blocks": int(len(shifts)),
    }


def border_statistics(raw_gray, jpg_w, jpg_h, x0, y0):
    raw_h, raw_w = raw_gray.shape[:2]
    center = raw_gray[y0:y0 + jpg_h, x0:x0 + jpg_w]

    center_std = float(center.std())
    center_edge_mean = float(edge_map(resize_for_eval(center, 800, 600)).mean())

    parts = {}
    if y0 > 0:
        parts["top"] = raw_gray[:y0, :]
    if raw_h - (y0 + jpg_h) > 0:
        parts["bottom"] = raw_gray[y0 + jpg_h:, :]
    if x0 > 0:
        parts["left"] = raw_gray[y0:y0 + jpg_h, :x0]
    if raw_w - (x0 + jpg_w) > 0:
        parts["right"] = raw_gray[y0:y0 + jpg_h, x0 + jpg_w:]

    result = {}
    invalid_edges = []

    for name, part in parts.items():
        if part.size == 0:
            continue

        part_std = float(part.std())
        ph, pw = part.shape[:2]
        tw = max(32, min(800, pw))
        th = max(32, min(600, ph))
        part_edge_mean = float(edge_map(resize_for_eval(part, tw, th)).mean())

        std_ratio = part_std / (center_std + 1e-6)
        edge_ratio = part_edge_mean / (center_edge_mean + 1e-6)

        result[name] = {
            "std_ratio": std_ratio,
            "edge_ratio": edge_ratio,
        }

        # 边缘纹理和方差都显著低于中心，通常像黑边/无效区/固定边缘
        if std_ratio < 0.30 and edge_ratio < 0.30:
            invalid_edges.append(name)

    return result, invalid_edges


def save_debug_preview(raw_gray, jpg_gray, best_x, best_y, out_path):
    jpg_h, jpg_w = jpg_gray.shape[:2]
    raw_crop = raw_gray[best_y:best_y + jpg_h, best_x:best_x + jpg_w]
    raw_resize = cv2.resize(raw_gray, (jpg_w, jpg_h), interpolation=cv2.INTER_AREA)

    show_w, show_h, _ = get_eval_size(jpg_w, jpg_h, 900)

    a = (normalize01(resize_for_eval(raw_crop, show_w, show_h)) * 255).astype(np.uint8)
    b = (normalize01(resize_for_eval(raw_resize, show_w, show_h)) * 255).astype(np.uint8)
    c = (normalize01(resize_for_eval(jpg_gray, show_w, show_h)) * 255).astype(np.uint8)

    ae = (edge_map(a) * 255).astype(np.uint8)
    be = (edge_map(b) * 255).astype(np.uint8)
    ce = (edge_map(c) * 255).astype(np.uint8)

    row1 = np.concatenate([a, b, c], axis=1)
    row2 = np.concatenate([ae, be, ce], axis=1)
    canvas = np.concatenate([row1, row2], axis=0)

    cv2.imwrite(str(out_path), canvas)


def read_raw_png(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"读取 RAW PNG 失败: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def read_jpg_gray(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"读取 JPG 失败: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def analyze_pair(raw_png_path: Path, jpg_path: Path):
    raw_gray = read_raw_png(raw_png_path)
    jpg_gray = read_jpg_gray(jpg_path)

    raw_h, raw_w = raw_gray.shape[:2]
    jpg_h, jpg_w = jpg_gray.shape[:2]

    crop_best = crop_model_search(raw_gray, jpg_gray)
    resize_score = resize_model_score(raw_gray, jpg_gray)

    x0 = int(crop_best["x"])
    y0 = int(crop_best["y"])
    crop_score = float(crop_best["score"])

    raw_crop = raw_gray[y0:y0 + jpg_h, x0:x0 + jpg_w]
    shift = local_shift_test(raw_crop, jpg_gray)
    border_stat, invalid_edges = border_statistics(raw_gray, jpg_w, jpg_h, x0, y0)

    shift_mean = None if shift is None else shift["shift_mean_px"]
    shift_max = None if shift is None else shift["shift_max_px"]
    shift_blocks = 0 if shift is None else shift["valid_blocks"]

    if crop_score > resize_score + SCORE_MARGIN:
        if shift_max is not None and shift_max <= SHIFT_GOOD_PX:
            conclusion = "crop_likely__extra_border_or_unused_pixels"
        elif shift_max is not None and shift_max >= SHIFT_WARN_PX:
            conclusion = "crop_score_higher_but_local_shift_large__possible_warp_or_mismatch"
        else:
            conclusion = "crop_likely__check_preview"
    elif resize_score > crop_score + SCORE_MARGIN:
        conclusion = "resize_likely__do_not_use_same_coordinates_directly"
    else:
        conclusion = "uncertain__scores_close_check_preview_or_raw_reading"

    row = {
        "raw_png": raw_png_path.name,
        "jpg": jpg_path.name,
        "raw_w": raw_w,
        "raw_h": raw_h,
        "jpg_w": jpg_w,
        "jpg_h": jpg_h,
        "extra_w": raw_w - jpg_w,
        "extra_h": raw_h - jpg_h,
        "best_x": x0,
        "best_y": y0,
        "crop_score": crop_score,
        "resize_score": float(resize_score),
        "score_diff_crop_minus_resize": crop_score - float(resize_score),
        "shift_mean_px": "" if shift_mean is None else shift_mean,
        "shift_max_px": "" if shift_max is None else shift_max,
        "shift_valid_blocks": shift_blocks,
        "invalid_edges": ";".join(invalid_edges),
        "conclusion": conclusion,
    }

    # 展开边缘统计
    for side in ["top", "bottom", "left", "right"]:
        row[f"{side}_std_ratio"] = ""
        row[f"{side}_edge_ratio"] = ""
        if side in border_stat:
            row[f"{side}_std_ratio"] = border_stat[side]["std_ratio"]
            row[f"{side}_edge_ratio"] = border_stat[side]["edge_ratio"]

    if SAVE_PREVIEW:
        preview_dir = Path(PREVIEW_DIR)
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / f"{raw_png_path.stem}__compare.png"
        save_debug_preview(raw_gray, jpg_gray, x0, y0, out_path)
        row["preview"] = str(out_path)

    return row


def main():
    raw_dir = Path(RAW_PNG_DIR)
    jpg_dir = Path(JPG_DIR)

    if not raw_dir.exists():
        raise FileNotFoundError(f"RAW_PNG_DIR 不存在: {raw_dir}")
    if not jpg_dir.exists():
        raise FileNotFoundError(f"JPG_DIR 不存在: {jpg_dir}")

    raw_png_files = []
    for pattern in ["*.png", "*.PNG"]:
        raw_png_files.extend(raw_dir.glob(pattern))
    raw_png_files = sorted(raw_png_files)

    jpg_map = build_jpg_map(jpg_dir)

    print("RAW PNG 文件夹:", raw_dir)
    print("JPG 文件夹:", jpg_dir)
    print("找到 RAW PNG 数量:", len(raw_png_files))
    print("找到 JPG 数量:", len(jpg_map))

    rows = []
    ok_count = 0
    fail_count = 0

    for raw_png_path in raw_png_files:
        print("\n==============================")
        print("处理:", raw_png_path.name)

        jpg_path = find_matching_jpg(raw_png_path, jpg_map)
        if jpg_path is None:
            print("[跳过] 找不到对应 JPG")
            fail_count += 1
            continue

        print("对应 JPG:", jpg_path.name)

        try:
            row = analyze_pair(raw_png_path, jpg_path)
            rows.append(row)
            ok_count += 1

            print("raw size:", f"{row['raw_w']}x{row['raw_h']}")
            print("jpg size:", f"{row['jpg_w']}x{row['jpg_h']}")
            print("best offset:", row["best_x"], row["best_y"])
            print("crop_score:", row["crop_score"])
            print("resize_score:", row["resize_score"])
            print("shift_max_px:", row["shift_max_px"])
            print("invalid_edges:", row["invalid_edges"])
            print("结论:", row["conclusion"])

        except Exception as e:
            print("[ERROR]", e)
            fail_count += 1

    if len(rows) > 0:
        out_csv = Path(OUT_CSV)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print("\nCSV 已保存:", out_csv)

        # 简单汇总 offset 稳定性
        offsets = [(r["best_x"], r["best_y"]) for r in rows]
        unique_offsets = sorted(set(offsets))
        print("\nOffset 汇总:")
        for off in unique_offsets:
            cnt = offsets.count(off)
            print(off, "数量:", cnt)

    print("\n==============================")
    print("完成")
    print("成功:", ok_count)
    print("失败/跳过:", fail_count)


if __name__ == "__main__":
    main()

    for raw_file in raw_files:
        ok = process_one_raw(raw_file)
        if ok:
            success_count += 1
        else:
            skip_count += 1

    print("\n==============================")
    print("全部处理完成")
    print("成功:", success_count)
    print("跳过:", skip_count)
    print("模型 PNG 输出目录:", save_model_dir)
    print("预览 PNG 输出目录:", save_preview_dir)
    print("注意：推理时只能使用 _for_model.png，不能使用 _preview.png")


if __name__ == "__main__":
    main()
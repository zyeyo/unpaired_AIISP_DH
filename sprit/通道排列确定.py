import os
import csv
import json
import time
from pathlib import Path
from collections import defaultdict

import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as compare_ssim

from models import BaselineModel


# ============================================================
# 配置
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RAW_DIR = r"E:\Workproj\raw2rgbdataset\2"

REF_DIR = r"E:\Workproj\raw2rgbdataset\1"

MODEL_PATH = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\checkpoint\baseline_model_66550.pth"

RESULT_DIR = "channel_order_calibration_results"

os.makedirs(RESULT_DIR, exist_ok=True)

RANKING_CSV = os.path.join(RESULT_DIR, "channel_order_ranking.csv")
PER_IMAGE_CSV = os.path.join(RESULT_DIR, "channel_order_per_image_metrics.csv")
BEST_CONFIG_TXT = os.path.join(RESULT_DIR, "best_channel_config.txt")
BEST_CONFIG_JSON = os.path.join(RESULT_DIR, "best_channel_config.json")

BATCH_SIZE = 1
NUM_WORKERS = 0

# RAW 和 RGB 支持的后缀
RAW_EXTS = [".png", ".tif", ".tiff"]
REF_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]

# 是否递归搜索子目录
RECURSIVE_SEARCH = False

# 指标评估尺寸：width × height
EVAL_WIDTH = 4032
EVAL_HEIGHT = 3024

# RAW10 配置
RAW_MAX_VAL = 1023.0

# 判断是否唯一正确的阈值
MIN_SSIM_MARGIN = 0.002
MIN_PSNR_MARGIN = 0.20
MIN_WIN_RATE = 0.60


# ============================================================
# 工具函数
# ============================================================

def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_pair_key(filename):
    """
    从文件名中提取配对 key。

    例如:
        001_wood2_IMG_20251208_055231_for_model.png -> 001
        001_wood2_IMG_20251208_055231_1.jpg        -> 001
    """

    stem = Path(filename).stem
    key = stem.split("_")[0]
    return key


def imread_unicode(path, flags):
    """
    兼容 Windows 中文路径 / 特殊字符路径。
    """

    path = str(path)
    data = np.fromfile(path, dtype=np.uint8)

    if data.size == 0:
        return None

    img = cv2.imdecode(data, flags)
    return img


def resize_rgb_to_eval_size(img_rgb):
    """
    统一 resize 到 EVAL_WIDTH × EVAL_HEIGHT。
    输出 shape: EVAL_HEIGHT, EVAL_WIDTH, 3
    """

    h, w = img_rgb.shape[:2]

    if h == EVAL_HEIGHT and w == EVAL_WIDTH:
        return img_rgb

    interpolation = cv2.INTER_AREA

    if EVAL_WIDTH > w or EVAL_HEIGHT > h:
        interpolation = cv2.INTER_LINEAR

    img_rgb = cv2.resize(
        img_rgb,
        (EVAL_WIDTH, EVAL_HEIGHT),
        interpolation=interpolation
    )

    return img_rgb


def list_image_files(image_dir, exts):
    image_dir = Path(image_dir)

    if not image_dir.exists():
        raise ValueError(f"目录不存在: {image_dir}")

    if RECURSIVE_SEARCH:
        all_files = [p for p in image_dir.rglob("*") if p.is_file()]
    else:
        all_files = [p for p in image_dir.iterdir() if p.is_file()]

    image_files = [
        p for p in all_files
        if p.suffix.lower() in exts
    ]

    image_files = sorted(
        image_files,
        key=lambda p: (get_pair_key(p.name), p.name)
    )

    return image_files, all_files


# ============================================================
# Bayer 拆分和打包
# ============================================================

def split_bayer(raw_array, pattern):
    """
    输入:
        raw_array: H,W 单通道 Bayer RAW

    输出:
        R, G1, G2, B
    """

    raw_array = raw_array.astype(np.float32)

    h, w = raw_array.shape
    h = h // 2 * 2
    w = w // 2 * 2
    raw_array = raw_array[:h, :w]

    if pattern == "RGGB":
        R = raw_array[0::2, 0::2]
        G1 = raw_array[0::2, 1::2]
        G2 = raw_array[1::2, 0::2]
        B = raw_array[1::2, 1::2]

    elif pattern == "BGGR":
        B = raw_array[0::2, 0::2]
        G1 = raw_array[0::2, 1::2]
        G2 = raw_array[1::2, 0::2]
        R = raw_array[1::2, 1::2]

    elif pattern == "GRBG":
        G1 = raw_array[0::2, 0::2]
        R = raw_array[0::2, 1::2]
        B = raw_array[1::2, 0::2]
        G2 = raw_array[1::2, 1::2]

    elif pattern == "GBRG":
        G1 = raw_array[0::2, 0::2]
        B = raw_array[0::2, 1::2]
        R = raw_array[1::2, 0::2]
        G2 = raw_array[1::2, 1::2]

    else:
        raise ValueError(f"未知 Bayer pattern: {pattern}")

    return R, G1, G2, B


def pack_bayer_for_model(raw_array, pattern, channel_order):
    """
    把单通道 Bayer RAW 打包为模型输入 4 通道。
    """

    R, G1, G2, B = split_bayer(raw_array, pattern)

    channels = {
        "R": R,
        "G1": G1,
        "G2": G2,
        "B": B,
    }

    black_levels = {
        "B_G1_R_G2": np.array([64, 65, 66, 63], dtype=np.float32),
        "R_G1_B_G2": np.array([66, 65, 64, 63], dtype=np.float32),
        "B_G2_R_G1": np.array([64, 63, 66, 65], dtype=np.float32),
        "R_G2_B_G1": np.array([66, 63, 64, 65], dtype=np.float32),
    }

    if channel_order not in black_levels:
        raise ValueError(f"未知 channel_order: {channel_order}")

    order = channel_order.split("_")

    raw_combined = np.dstack([channels[c] for c in order])
    min_vals = black_levels[channel_order]

    return raw_combined, min_vals


# ============================================================
# Dataset
# ============================================================

class RawImageDataset(Dataset):
    def __init__(self, image_dir, bayer_pattern, channel_order):
        self.image_dir = Path(image_dir)
        self.bayer_pattern = bayer_pattern
        self.channel_order = channel_order

        image_paths, all_files = list_image_files(
            image_dir=self.image_dir,
            exts=RAW_EXTS
        )

        if len(image_paths) == 0:
            preview = [p.name for p in all_files[:20]]

            raise ValueError(
                f"输入目录没有找到 RAW 图像文件: {self.image_dir}\n"
                f"支持后缀: {RAW_EXTS}\n"
                f"目录下前 20 个文件: {preview}"
            )

        # 检查 RAW key 是否唯一
        key_to_path = {}

        for path in image_paths:
            key = get_pair_key(path.name)

            if key in key_to_path:
                raise ValueError(
                    f"RAW 文件 key 重复: {key}\n"
                    f"已有: {key_to_path[key]}\n"
                    f"重复: {path}\n"
                    f"当前规则要求前缀 key 唯一。"
                )

            key_to_path[key] = path

        self.image_paths = image_paths

        print(f"\nRAW 文件数量: {len(self.image_paths)}")
        print("前几个 RAW 文件:")
        for p in self.image_paths[:5]:
            print("  ", p.name, "key =", get_pair_key(p.name))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        filename = image_path.name

        tensor = self.preprocess_raw_image(
            image_path=image_path,
            bayer_pattern=self.bayer_pattern,
            channel_order=self.channel_order
        )

        return tensor, filename

    @staticmethod
    def preprocess_raw_image(image_path, bayer_pattern, channel_order):
        raw_array = imread_unicode(image_path, cv2.IMREAD_UNCHANGED)

        if raw_array is None:
            raise ValueError(f"RAW 读取失败: {image_path}")

        if raw_array.ndim != 2:
            raise ValueError(
                f"输入必须是单通道 Bayer RAW，但当前 shape={raw_array.shape}: {image_path}"
            )

        if raw_array.max() > 2048:
            raise ValueError(
                f"输入最大值超过 2048，疑似不是未左移 RAW10 PNG: {image_path}\n"
                f"当前 max={raw_array.max()}"
            )

        raw_combined, min_vals = pack_bayer_for_model(
            raw_array=raw_array,
            pattern=bayer_pattern,
            channel_order=channel_order
        )

        normalized = (raw_combined - min_vals) / (RAW_MAX_VAL - min_vals)
        normalized = np.clip(normalized, 0.0, 1.0)

        tensor = torch.tensor(
            normalized,
            dtype=torch.float32
        ).permute(2, 0, 1)

        return tensor


# ============================================================
# 参考 RGB 缓存
# ============================================================

class ReferenceCache:
    def __init__(self, ref_dir):
        self.ref_dir = Path(ref_dir)
        self.cache = {}

        ref_paths, all_files = list_image_files(
            image_dir=self.ref_dir,
            exts=REF_EXTS
        )

        if len(ref_paths) == 0:
            preview = [p.name for p in all_files[:20]]

            raise ValueError(
                f"RGB 参考图目录没有找到图像文件: {self.ref_dir}\n"
                f"支持后缀: {REF_EXTS}\n"
                f"目录下前 20 个文件: {preview}"
            )

        self.key_to_ref_path = {}

        for path in ref_paths:
            key = get_pair_key(path.name)

            if key in self.key_to_ref_path:
                raise ValueError(
                    f"RGB 参考图 key 重复: {key}\n"
                    f"已有: {self.key_to_ref_path[key]}\n"
                    f"重复: {path}\n"
                    f"当前规则要求前缀 key 唯一。"
                )

            self.key_to_ref_path[key] = path

        print(f"\nRGB 参考图数量: {len(self.key_to_ref_path)}")
        print("前几个 RGB 参考图:")
        for key in list(sorted(self.key_to_ref_path.keys()))[:5]:
            print("  ", key, "->", self.key_to_ref_path[key].name)

    def read_reference_rgb(self, raw_filename):
        """
        根据 RAW 文件名前缀 key 找对应 RGB 图。
        """

        key = get_pair_key(raw_filename)

        if key in self.cache:
            return self.cache[key]

        if key not in self.key_to_ref_path:
            available_keys = list(sorted(self.key_to_ref_path.keys()))[:20]

            raise FileNotFoundError(
                f"找不到 RAW 对应的 RGB 参考图。\n"
                f"RAW 文件: {raw_filename}\n"
                f"提取 key: {key}\n"
                f"参考图目录: {self.ref_dir}\n"
                f"参考图已有 key 前 20 个: {available_keys}"
            )

        ref_path = self.key_to_ref_path[key]

        ref_bgr = imread_unicode(ref_path, cv2.IMREAD_COLOR)

        if ref_bgr is None:
            raise ValueError(f"RGB 参考图读取失败: {ref_path}")

        ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)

        # 关键：参考 RGB 统一到 4032 × 3024
        ref_rgb = resize_rgb_to_eval_size(ref_rgb)

        self.cache[key] = ref_rgb

        return ref_rgb


# ============================================================
# 指标计算
# ============================================================

def output_to_uint8_rgb(output_tensor):
    """
    output_tensor:
        C,H,W, float, range usually 0~1

    return:
        H,W,3, uint8 RGB
    """

    output_tensor = output_tensor.detach().cpu()
    output_tensor = torch.clamp(output_tensor, 0.0, 1.0)

    output_np = output_tensor.permute(1, 2, 0).numpy()
    output_np = (output_np * 255.0).round().astype(np.uint8)

    return output_np


def safe_compare_ssim(ref_rgb, pred_rgb):
    """
    兼容不同版本 skimage。
    """

    try:
        ssim = compare_ssim(
            ref_rgb,
            pred_rgb,
            channel_axis=2,
            data_range=255
        )
    except TypeError:
        ssim = compare_ssim(
            ref_rgb,
            pred_rgb,
            multichannel=True,
            data_range=255
        )

    return float(ssim)


def compute_metrics(pred_rgb, ref_rgb):
    """
    pred_rgb/ref_rgb:
        H,W,3, uint8 RGB
    """

    if pred_rgb.shape != ref_rgb.shape:
        raise ValueError(
            f"预测图和参考图 shape 不一致: pred={pred_rgb.shape}, ref={ref_rgb.shape}"
        )

    pred = pred_rgb.astype(np.float32)
    ref = ref_rgb.astype(np.float32)

    mse = np.mean((pred - ref) ** 2)
    mae = np.mean(np.abs(pred - ref))

    if mse < 1e-12:
        psnr = 99.0
    else:
        psnr = 20.0 * np.log10(255.0 / np.sqrt(mse))

    ssim = safe_compare_ssim(ref_rgb, pred_rgb)

    return {
        "psnr": float(psnr),
        "ssim": float(ssim),
        "mae": float(mae),
    }


def combo_score(result):
    return (
        result["mean_ssim"],
        result["mean_psnr"],
        -result["mean_mae"]
    )


# ============================================================
# 权重加载
# ============================================================

def clean_state_dict(state_dict):
    new_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        new_state_dict[k] = v

    return new_state_dict


def torch_load_compatible(path, device):
    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=device
        )

    return checkpoint


def load_model_weight(model, model_path, device):
    checkpoint = torch_load_compatible(model_path, device)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "net" in checkpoint:
            state_dict = checkpoint["net"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    state_dict = clean_state_dict(state_dict)

    model.load_state_dict(state_dict, strict=True)


# ============================================================
# 单个组合评估
# ============================================================

def evaluate_one_combo(
    model,
    raw_dir,
    ref_cache,
    bayer_pattern,
    channel_order
):
    combo_name = f"{bayer_pattern}_{channel_order}"

    dataset = RawImageDataset(
        image_dir=raw_dir,
        bayer_pattern=bayer_pattern,
        channel_order=channel_order
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE.type == "cuda" else False
    )

    all_psnr = []
    all_ssim = []
    all_mae = []

    per_image_results = []

    total_time = 0.0
    total_images = 0

    model.eval()

    with torch.no_grad():
        for input_tensors, filenames in dataloader:
            input_tensors = input_tensors.to(DEVICE, non_blocking=True)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.time()

            outputs = model(input_tensors)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            total_time += time.time() - start_time
            total_images += len(filenames)

            for i, filename in enumerate(filenames):
                pred_rgb = output_to_uint8_rgb(outputs[i])

                # 关键：预测结果也统一到 4032 × 3024
                pred_rgb = resize_rgb_to_eval_size(pred_rgb)

                # 按 001 / 002 / 003 前缀匹配 RGB，并 resize 到 4032 × 3024
                ref_rgb = ref_cache.read_reference_rgb(
                    raw_filename=filename
                )

                metrics = compute_metrics(pred_rgb, ref_rgb)

                all_psnr.append(metrics["psnr"])
                all_ssim.append(metrics["ssim"])
                all_mae.append(metrics["mae"])

                per_image_results.append({
                    "filename": filename,
                    "pair_key": get_pair_key(filename),
                    "combo": combo_name,
                    "bayer_pattern": bayer_pattern,
                    "channel_order": channel_order,
                    "psnr": metrics["psnr"],
                    "ssim": metrics["ssim"],
                    "mae": metrics["mae"],
                })

    result = {
        "combo": combo_name,
        "bayer_pattern": bayer_pattern,
        "channel_order": channel_order,
        "mean_ssim": float(np.mean(all_ssim)),
        "mean_psnr": float(np.mean(all_psnr)),
        "mean_mae": float(np.mean(all_mae)),
        "time_per_image": float(total_time / max(total_images, 1)),
        "num_images": total_images,
    }

    return result, per_image_results


# ============================================================
# 胜率统计和唯一性判断
# ============================================================

def add_win_count(results, per_image_results):
    """
    对每张图，看 16 种组合里谁的 SSIM 最高。
    """

    by_file = defaultdict(list)

    for row in per_image_results:
        by_file[row["filename"]].append(row)

    win_count = defaultdict(int)

    for filename, rows in by_file.items():
        rows = sorted(
            rows,
            key=lambda x: (x["ssim"], x["psnr"], -x["mae"]),
            reverse=True
        )

        winner = rows[0]["combo"]
        win_count[winner] += 1

    num_files = len(by_file)

    for result in results:
        combo = result["combo"]
        result["win_count"] = int(win_count[combo])
        result["win_rate"] = float(win_count[combo] / max(num_files, 1))

    return results


def judge_unique_best(results):
    results = sorted(results, key=combo_score, reverse=True)

    best = results[0]
    second = results[1]

    ssim_margin = best["mean_ssim"] - second["mean_ssim"]
    psnr_margin = best["mean_psnr"] - second["mean_psnr"]

    is_unique = (
        best["win_rate"] >= MIN_WIN_RATE
        and (
            ssim_margin >= MIN_SSIM_MARGIN
            or psnr_margin >= MIN_PSNR_MARGIN
        )
    )

    return is_unique, best, second, ssim_margin, psnr_margin


# ============================================================
# CSV / JSON 保存
# ============================================================

def save_ranking_csv(results, csv_path):
    results = sorted(results, key=combo_score, reverse=True)

    fieldnames = [
        "rank",
        "combo",
        "bayer_pattern",
        "channel_order",
        "mean_ssim",
        "mean_psnr",
        "mean_mae",
        "time_per_image",
        "num_images",
        "win_count",
        "win_rate",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rank, result in enumerate(results, start=1):
            row = {
                "rank": rank,
                **result
            }
            writer.writerow(row)

    print("排名 CSV 已保存:", csv_path)


def save_per_image_csv(per_image_results, csv_path):
    fieldnames = [
        "filename",
        "pair_key",
        "combo",
        "bayer_pattern",
        "channel_order",
        "ssim",
        "psnr",
        "mae",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in per_image_results:
            writer.writerow(row)

    print("逐图指标 CSV 已保存:", csv_path)


def save_best_config(
    is_unique,
    best,
    second,
    ssim_margin,
    psnr_margin
):
    config = {
        "is_unique": bool(is_unique),
        "bayer_pattern": best["bayer_pattern"],
        "channel_order": best["channel_order"],
        "combo": best["combo"],
        "mean_ssim": best["mean_ssim"],
        "mean_psnr": best["mean_psnr"],
        "mean_mae": best["mean_mae"],
        "win_count": best["win_count"],
        "win_rate": best["win_rate"],
        "second_combo": second["combo"],
        "second_bayer_pattern": second["bayer_pattern"],
        "second_channel_order": second["channel_order"],
        "second_mean_ssim": second["mean_ssim"],
        "second_mean_psnr": second["mean_psnr"],
        "second_mean_mae": second["mean_mae"],
        "ssim_margin": ssim_margin,
        "psnr_margin": psnr_margin,
        "eval_width": EVAL_WIDTH,
        "eval_height": EVAL_HEIGHT,
    }

    with open(BEST_CONFIG_JSON, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    with open(BEST_CONFIG_TXT, "w", encoding="utf-8") as f:
        f.write("Best channel configuration\n")
        f.write("==========================\n")
        f.write(f"is_unique: {is_unique}\n")
        f.write(f"bayer_pattern: {best['bayer_pattern']}\n")
        f.write(f"channel_order: {best['channel_order']}\n")
        f.write(f"combo: {best['combo']}\n")
        f.write(f"mean_ssim: {best['mean_ssim']}\n")
        f.write(f"mean_psnr: {best['mean_psnr']}\n")
        f.write(f"mean_mae: {best['mean_mae']}\n")
        f.write(f"win_count: {best['win_count']}\n")
        f.write(f"win_rate: {best['win_rate']}\n")
        f.write(f"second_combo: {second['combo']}\n")
        f.write(f"second_mean_ssim: {second['mean_ssim']}\n")
        f.write(f"second_mean_psnr: {second['mean_psnr']}\n")
        f.write(f"second_mean_mae: {second['mean_mae']}\n")
        f.write(f"ssim_margin: {ssim_margin}\n")
        f.write(f"psnr_margin: {psnr_margin}\n")
        f.write("\n")
        f.write("Use this in later scripts:\n")
        f.write(f'FIXED_BAYER_PATTERN = "{best["bayer_pattern"]}"\n')
        f.write(f'FIXED_CHANNEL_ORDER = "{best["channel_order"]}"\n')

    print("最佳配置 TXT 已保存:", BEST_CONFIG_TXT)
    print("最佳配置 JSON 已保存:", BEST_CONFIG_JSON)


# ============================================================
# 主流程
# ============================================================

def main():
    set_seed(0)

    print("Using device:", DEVICE)
    print("RAW_DIR:", RAW_DIR)
    print("REF_DIR:", REF_DIR)
    print("MODEL_PATH:", MODEL_PATH)
    print("RESULT_DIR:", RESULT_DIR)
    print(f"EVAL SIZE: {EVAL_WIDTH} x {EVAL_HEIGHT}")

    bayer_patterns = [
        "RGGB",
        "BGGR",
        "GRBG",
        "GBRG",
    ]

    channel_orders = [
        "B_G1_R_G2",
        "R_G1_B_G2",
        "B_G2_R_G1",
        "R_G2_B_G1",
    ]

    model = BaselineModel().to(DEVICE)

    print("\n加载权重:")
    print(MODEL_PATH)

    load_model_weight(
        model=model,
        model_path=MODEL_PATH,
        device=DEVICE
    )

    ref_cache = ReferenceCache(REF_DIR)

    all_results = []
    all_per_image_results = []

    for bayer_pattern in bayer_patterns:
        for channel_order in channel_orders:
            print("\n========================================")
            print("测试组合:", bayer_pattern, channel_order)
            print("========================================")

            result, per_image_results = evaluate_one_combo(
                model=model,
                raw_dir=RAW_DIR,
                ref_cache=ref_cache,
                bayer_pattern=bayer_pattern,
                channel_order=channel_order
            )

            all_results.append(result)
            all_per_image_results.extend(per_image_results)

            print(
                f"{result['combo']} | "
                f"SSIM={result['mean_ssim']:.6f}, "
                f"PSNR={result['mean_psnr']:.4f}, "
                f"MAE={result['mean_mae']:.4f}, "
                f"time={result['time_per_image']:.4f}s/img"
            )

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    all_results = add_win_count(
        results=all_results,
        per_image_results=all_per_image_results
    )

    all_results = sorted(all_results, key=combo_score, reverse=True)

    save_ranking_csv(all_results, RANKING_CSV)
    save_per_image_csv(all_per_image_results, PER_IMAGE_CSV)

    is_unique, best, second, ssim_margin, psnr_margin = judge_unique_best(all_results)

    save_best_config(
        is_unique=is_unique,
        best=best,
        second=second,
        ssim_margin=ssim_margin,
        psnr_margin=psnr_margin
    )

    print("\n\n================================================")
    print("通道排列标定结果")
    print("================================================")

    print("\n第一名:")
    print("combo:", best["combo"])
    print("bayer_pattern:", best["bayer_pattern"])
    print("channel_order:", best["channel_order"])
    print("mean_ssim:", best["mean_ssim"])
    print("mean_psnr:", best["mean_psnr"])
    print("mean_mae:", best["mean_mae"])
    print("win_count:", best["win_count"])
    print("win_rate:", best["win_rate"])

    print("\n第二名:")
    print("combo:", second["combo"])
    print("bayer_pattern:", second["bayer_pattern"])
    print("channel_order:", second["channel_order"])
    print("mean_ssim:", second["mean_ssim"])
    print("mean_psnr:", second["mean_psnr"])
    print("mean_mae:", second["mean_mae"])
    print("win_count:", second["win_count"])
    print("win_rate:", second["win_rate"])

    print("\n差距:")
    print("SSIM margin:", ssim_margin)
    print("PSNR margin:", psnr_margin)

    if is_unique:
        print("\n结论：可以认为当前存在唯一正确的通道排列。")
        print("后续脚本建议固定为:")
        print(f'FIXED_BAYER_PATTERN = "{best["bayer_pattern"]}"')
        print(f'FIXED_CHANNEL_ORDER = "{best["channel_order"]}"')
    else:
        print("\n结论：当前结果还不够唯一，不建议直接固定。")
        print("建议增加验证图片数量，尤其加入肤色、绿色植物、天空、高光边缘等场景。")

    print("\n输出文件:")
    print("1.", RANKING_CSV)
    print("2.", PER_IMAGE_CSV)
    print("3.", BEST_CONFIG_TXT)
    print("4.", BEST_CONFIG_JSON)


if __name__ == "__main__":
    main()
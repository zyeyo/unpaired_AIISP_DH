import torch
import os
import time
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from models import BaselineModel
import cv2
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
set_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

INPUT_DIR = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\images"
OUTPUT_DIR = "visual_result2"

MODEL_LOAD_PATH = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\无配对bestpth\top50pth_DH_step1\baseline_model_224180.pth"

os.makedirs(OUTPUT_DIR, exist_ok=True)

batch_size = 1

# 当前组合：BGGR + R_G1_B_G2
BAYER_PATTERN = "BGGR"
CHANNEL_ORDER = "R_G1_B_G2"
TEST_NAME = f"{BAYER_PATTERN}_{CHANNEL_ORDER}"
# ============================================================
# Bayer 拆分函数：只保留 BGGR
# ============================================================
def split_bayer_bggr(raw_array):
    """
    输入: 单通道 BGGR Bayer RAW
    输出: R, G1, G2, B
    """
    raw_array = raw_array.astype(np.float32)

    h, w = raw_array.shape
    h = h // 2 * 2
    w = w // 2 * 2
    raw_array = raw_array[:h, :w]

    B = raw_array[0::2, 0::2]
    G1 = raw_array[0::2, 1::2]
    G2 = raw_array[1::2, 0::2]
    R = raw_array[1::2, 1::2]

    return R, G1, G2, B


def pack_bayer_for_model(raw_array):
    """
    模型输入顺序:
        [R, G1, B, G2]
    """
    R, G1, G2, B = split_bayer_bggr(raw_array)

    RAW_combined = np.dstack((R, G1, B, G2))
    min_vals = np.array([65, 65, 65, 65], dtype=np.float32)

    return RAW_combined, min_vals


# ============================================================
# Dataset
# ============================================================
class RawImageDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = image_dir

        # 强烈建议 INPUT_DIR 里只放未左移的 RAW PNG
        self.image_files = [
            f for f in os.listdir(image_dir)
            if f.lower().endswith(".png")
        ]

        if len(self.image_files) == 0:
            raise ValueError(f"输入目录没有 PNG 文件: {image_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        tensor = self.preprocess_raw_image(image_path)
        return tensor, self.image_files[idx]

    @staticmethod
    def preprocess_raw_image(image_path):
        raw_array = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

        if raw_array is None:
            raise ValueError(f"读取失败: {image_path}")

        if raw_array.ndim != 2:
            raise ValueError(
                f"输入必须是单通道 Bayer PNG，但当前 shape={raw_array.shape}。"
                f"请确认 INPUT_DIR 里没有 RGB PNG/JPG。"
            )

        print("\n================ 输入检查 ================")
        print("image:", image_path)
        print("bayer_pattern:", BAYER_PATTERN)
        print("channel_order:", CHANNEL_ORDER)
        print("shape:", raw_array.shape)
        print("dtype:", raw_array.dtype)
        print("min:", raw_array.min())
        print("max:", raw_array.max())
        print("mean:", raw_array.mean())

        if raw_array.max() > 2048:
            raise ValueError(
                "输入最大值超过 2048，疑似用了 preview PNG 或左移后的 PNG。\n"
                "模型输入应该是未左移 RAW10 PNG，max 应该 <= 1023。"
            )

        RAW_combined, min_vals = pack_bayer_for_model(raw_array)

        max_val = 1023.0
        normalized_channels = (RAW_combined - min_vals) / (max_val - min_vals)

        print("min_vals:", min_vals)
        print("normalized min:", normalized_channels.min())
        print("normalized max:", normalized_channels.max())
        print("normalized mean:", normalized_channels.mean())

        if normalized_channels.max() > 2.0:
            raise ValueError(
                "归一化后最大值过大。请检查是否输入了左移后的 PNG，或者 max_val 是否不对。"
            )

        tensor = torch.tensor(
            normalized_channels,
            dtype=torch.float32
        ).permute(2, 0, 1)

        return tensor


# ============================================================
# 保存模型输出
# ============================================================
def save_generated_image(output_tensor, save_path):
    output_tensor = output_tensor.permute(1, 2, 0).detach().cpu()
    output_tensor = torch.clamp(output_tensor, 0, 1)

    output_image = (output_tensor.numpy() * 255).astype(np.uint8)

    Image.fromarray(output_image).save(save_path)


# ============================================================
# 主程序：只跑 RGGB + B_G1_R_G2
# ============================================================
if __name__ == "__main__":
    print("\n\n==========================================")
    print("正在运行:", TEST_NAME)
    print("==========================================")

    model = BaselineModel().to(device)
    model.load_state_dict(
        torch.load(MODEL_LOAD_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    save_dir = os.path.join(OUTPUT_DIR, TEST_NAME)
    os.makedirs(save_dir, exist_ok=True)

    dataset = RawImageDataset(INPUT_DIR)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    total_time = 0.0
    total_images = 0

    for batch_idx, (input_tensors, filenames) in enumerate(dataloader):
        input_tensors = input_tensors.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.time()

        with torch.no_grad():
            generated_outputs = model(input_tensors)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.time() - start_time
        per_image_time = elapsed_time / len(filenames)

        total_time += elapsed_time
        total_images += len(filenames)

        print(
            f"{TEST_NAME}, Batch {batch_idx}, "
            f"batch_time={elapsed_time:.4f}s, "
            f"per_image={per_image_time:.4f}s"
        )

        for i, filename in enumerate(filenames):
            name, ext = os.path.splitext(filename)

            output_path = os.path.join(
                save_dir,
                f"{name}_{TEST_NAME}.png"
            )

            save_generated_image(generated_outputs[i], output_path)
            print("保存:", output_path)

    if total_images > 0:
        print(f"\nAverage time per image: {total_time / total_images:.4f}s")
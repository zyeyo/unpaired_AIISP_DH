from pathlib import Path
from PIL import Image, ImageOps


# =========================
# 硬编码路径与参数
# =========================

RAW_PNG_DIR = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\visual_result2\223980best"

OUT_RAW_PATCH_DIR = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\step2\iPhone"

PATCH_SIZE = 256
STRIDE = 256

EXPECTED_RAW_SIZE = (4032, 3024)

RAW_EXTS = [".png", ".jpg", ".jpeg"]

def collect_images(folder, exts):
    folder = Path(folder)
    exts = {ext.lower() for ext in exts}

    return sorted([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    ])


def check_size(img, expected_size, image_path):
    if img.size != expected_size:
        raise ValueError(
            f"图像尺寸错误：{image_path}\n"
            f"当前尺寸：{img.size}\n"
            f"期望尺寸：{expected_size}"
        )


def main():
    raw_dir = Path(RAW_PNG_DIR)
    out_raw_dir = Path(OUT_RAW_PATCH_DIR)
    out_raw_dir.mkdir(parents=True, exist_ok=True)

    raw_files = collect_images(raw_dir, RAW_EXTS)

    print(f"找到图像数量：{len(raw_files)}")

    if len(raw_files) == 0:
        raise RuntimeError("没有找到图像文件。")

    patch_index = 0

    for image_index, raw_path in enumerate(raw_files):
        print(f"\n处理第 {image_index + 1}/{len(raw_files)} 张：")
        print(f"图像: {raw_path}")

        with Image.open(raw_path) as raw_img:
            # 关键：按 EXIF Orientation 旋正
            raw_img = ImageOps.exif_transpose(raw_img)
            raw_img.load()

            check_size(raw_img, EXPECTED_RAW_SIZE, raw_path)

            width, height = raw_img.size

            num_x = width // PATCH_SIZE
            num_y = height // PATCH_SIZE

            print(f"当前图像尺寸：{width} x {height}")
            print(f"横向 patch 数量：{num_x}")
            print(f"纵向 patch 数量：{num_y}")
            print(f"当前大图可裁剪 patch 数量：{num_x * num_y}")

            for y in range(0, num_y * PATCH_SIZE, STRIDE):
                for x in range(0, num_x * PATCH_SIZE, STRIDE):
                    box = (
                        x,
                        y,
                        x + PATCH_SIZE,
                        y + PATCH_SIZE
                    )

                    raw_patch = raw_img.crop(box)

                    raw_patch_name = f"{patch_index}.png"
                    raw_patch_path = out_raw_dir / raw_patch_name

                    raw_patch.save(raw_patch_path)

                    patch_index += 1

    print("\n处理完成。")
    print(f"总共生成 patch 数量：{patch_index}")
    print(f"patch 输出目录：{out_raw_dir}")


if __name__ == "__main__":
    main()
import os
from PIL import Image


def resize_images(input_dir, output_dir, size=(512, 512)):
    os.makedirs(output_dir, exist_ok=True)

    supported_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(supported_exts):
            continue

        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        try:
            with Image.open(input_path) as img:
                # 如果是 RGB/JPG 等普通图片，直接 resize
                resized_img = img.resize(size, Image.BICUBIC)

                # 保存
                resized_img.save(output_path)

            print(f"保存: {output_path}")

        except Exception as e:
            print(f"处理失败: {input_path}, error: {e}")


if __name__ == "__main__":
    INPUT_DIR = r"E:\Workproj\raw2rgbdataset\rgb"
    OUTPUT_DIR = r"E:\Workproj\raw2rgbdataset\rgbresize"

    # 指定 resize 后的大小: (width, height)
    TARGET_SIZE = (4032, 3024)

    resize_images(INPUT_DIR, OUTPUT_DIR, TARGET_SIZE)
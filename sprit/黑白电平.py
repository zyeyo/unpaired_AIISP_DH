# import rawpy
# import numpy as np
# import matplotlib.pyplot as plt
#
# ARW_PATH = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\fujifilm\mediatek_raw\0.png"
#
# with rawpy.imread(ARW_PATH) as raw:
#     raw_data = raw.raw_image_visible.astype(np.float32)
#
#     black = raw.black_level_per_channel
#     white = raw.white_level
#
# print("=== 官方参数 ===")
# print("black_level_per_channel:", black)
# print("white_level:", white)
#
# print("\n=== RAW整体统计 ===")
# print("min:", raw_data.min())
# print("max:", raw_data.max())
# print("mean:", raw_data.mean())
#
# # ---------- Bayer拆分 ----------
# R  = raw_data[0::2, 0::2]
# G1 = raw_data[0::2, 1::2]
# G2 = raw_data[1::2, 0::2]
# B  = raw_data[1::2, 1::2]
#
# channels = [R, G1, G2, B]
# names = ["R", "G1", "G2", "B"]
#
# print("\n=== 各通道统计 ===")
# for name, ch in zip(names, channels):
#     print(f"{name}: min={ch.min():.1f}, max={ch.max():.1f}, mean={ch.mean():.1f}")
#
# # ---------- 黑电平验证 ----------
# print("\n=== 黑电平验证 ===")
#
# for name, ch, b in zip(names, channels, [black[0], black[1], black[3], black[2]]):
#     diff = ch.min() - b
#     print(f"{name}: min - black = {diff:.1f}")
#
# print("\n判断规则：")
# print("✔ 接近 0（±几十） → 正常")
# print("❗ 远小于 0 → 有异常像素（正常现象）")
# print("❗ 远大于 0 → 黑电平可能不匹配")
#
# # ---------- 直方图 ----------
# plt.figure(figsize=(10,6))
#
# for ch, name in zip(channels, names):
#     plt.hist(ch.flatten(), bins=200, alpha=0.4, label=name)
#
# plt.axvline(x=black[0], color='k', linestyle='--', label='black level')
# plt.title("RAW Histogram")
# plt.legend()
# plt.xlabel("Pixel Value")
# plt.ylabel("Count")
# plt.show()
#
# # ---------- 自动推荐参数 ----------
# print("\n=== 推荐参数 ===")
#
# recommended_black = np.array([black[0], black[1], black[3], black[2]], dtype=np.float32)
# recommended_white = float(white)
#
# print("min_vals =", recommended_black.tolist())
# print("max_val =", recommended_white)

import os
import numpy as np
import matplotlib.pyplot as plt

# -------------------- 用户参数 --------------------
RAW_PATH = r"E:\Workproj\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\Learned-Lightweight-Smartphone-ISP-with-Unpaired-Data-main\0528pic\raw\001_IMG_20251208_055628.raw"

# 如果知道尺寸可以填，否则设为 None，脚本会尝试猜
WIDTH = None
HEIGHT = None

# 假设 RAW 类型：'uint16', 'RAW10', 'RAW12'
RAW_TYPE = 'RAW10'
# -------------------------------------------------

def unpack_raw10(data):
    data = data.reshape(-1,5).astype(np.uint16)
    p0 = (data[:,0]<<2)|((data[:,4]>>0)&0x03)
    p1 = (data[:,1]<<2)|((data[:,4]>>2)&0x03)
    p2 = (data[:,2]<<2)|((data[:,4]>>4)&0x03)
    p3 = (data[:,3]<<2)|((data[:,4]>>6)&0x03)
    return np.stack([p0,p1,p2,p3],axis=1).reshape(-1)

def unpack_raw12(data):
    data = data.reshape(-1,3).astype(np.uint16)
    p0 = (data[:,0]<<4)|(data[:,2]&0x0F)
    p1 = (data[:,1]<<4)|((data[:,2]>>4)&0x0F)
    return np.stack([p0,p1],axis=1).reshape(-1)

# 读取文件
file_size = os.path.getsize(RAW_PATH)
print("文件大小 bytes:", file_size)

with open(RAW_PATH,'rb') as f:
    raw_bytes = f.read()

# -------------------- 尺寸判断 --------------------
if WIDTH is None or HEIGHT is None:
    # 尝试通过文件大小和 RAW 类型推算
    if RAW_TYPE=='uint16':
        total_pixels = file_size//2
    elif RAW_TYPE=='RAW10':
        total_pixels = file_size*8//10
    elif RAW_TYPE=='RAW12':
        total_pixels = file_size*8//12
    else:
        raise ValueError("RAW_TYPE 错误")

    # 尝试找接近 4:3 的尺寸
    height = int(np.sqrt(total_pixels*3/4))
    width = int(total_pixels/height)
    print(f"猜测尺寸: {width} x {height}")
else:
    width = WIDTH
    height = HEIGHT

# -------------------- RAW 解包 --------------------
if RAW_TYPE=='uint16':
    raw_data = np.frombuffer(raw_bytes, dtype=np.uint16)
elif RAW_TYPE=='RAW10':
    data = np.frombuffer(raw_bytes, dtype=np.uint8)
    raw_data = unpack_raw10(data)
elif RAW_TYPE=='RAW12':
    data = np.frombuffer(raw_bytes, dtype=np.uint8)
    raw_data = unpack_raw12(data)
else:
    raise ValueError("RAW_TYPE 错误")

# 截取多余数据
raw_data = raw_data[:width*height]
raw_data = raw_data.reshape(height, width).astype(np.float32)

# -------------------- Bayer 拆分 --------------------
R  = raw_data[0::2, 0::2]
G1 = raw_data[0::2, 1::2]
G2 = raw_data[1::2, 0::2]
B  = raw_data[1::2, 1::2]

channels = [R, G1, G2, B]
names = ["R","G1","G2","B"]

# -------------------- 统计 --------------------
print("\n=== RAW整体统计 ===")
print("min:", raw_data.min())
print("max:", raw_data.max())
print("mean:", raw_data.mean())

print("\n=== 各通道统计 ===")
for name,ch in zip(names,channels):
    print(f"{name}: min={ch.min():.1f}, max={ch.max():.1f}, mean={ch.mean():.1f}")

# -------------------- 黑电平推荐 --------------------
# 由于裸 RAW 可能没有官方黑电平，可以用每个通道最小值作为估计
recommended_black = [ch.min() for ch in channels]
recommended_white = raw_data.max()

print("\n=== 推荐参数 ===")
print("min_vals =", recommended_black)
print("max_val =", recommended_white)

# -------------------- 直方图 --------------------
plt.figure(figsize=(10,6))
for ch,name in zip(channels,names):
    plt.hist(ch.flatten(), bins=200, alpha=0.4, label=name)

plt.axvline(x=min(recommended_black), color='k', linestyle='--', label='estimated black level')
plt.title("RAW Histogram")
plt.legend()
plt.xlabel("Pixel Value")
plt.ylabel("Count")
plt.show()
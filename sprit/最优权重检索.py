import os
import re
import shutil
import pandas as pd

# 1. top30_psnr.csv 文件路径
csv_file = r"/data/zyeyo/AIISP_DH/top50_psnr.csv"

# 2. 存放 .pth 的源文件夹
pth_source_dir = r"/data/zyeyo/AIISP_DH/output/"

# 3. 复制到的目标文件夹
pth_target_dir = r"/data/zyeyo/AIISP_DH/top50pth/"

os.makedirs(pth_target_dir, exist_ok=True)

# 读取 top30_psnr.csv
df = pd.read_csv(csv_file)
df.columns = [str(c).strip().lower() for c in df.columns]

print("CSV 列名:", list(df.columns))

# 自动找记录 csv 文件名的列
if "filename" in df.columns:
    name_col = "filename"
elif "file" in df.columns:
    name_col = "file"
else:
    name_col = df.columns[0]

print("使用这一列提取 ID:", name_col)

# 提取 CSV 文件名中的数字，比如 320750.csv -> 320750
ids = []

for value in df[name_col]:
    value = str(value).strip()

    match = re.search(r"(\d+)\.csv$", value, re.IGNORECASE)

    if match:
        ids.append(match.group(1))
    else:
        match = re.search(r"\d+", value)
        if match:
            ids.append(match.group())

ids = sorted(set(ids))

print(f"提取到 {len(ids)} 个 ID:")
print(ids)

copied = []
missing = []
multiple_found = []

for id_num in ids:
    # 严格匹配这个文件名
    target_pth_name = f"baseline_model_{id_num}.pth"

    matched_paths = []

    for root, dirs, files in os.walk(pth_source_dir):
        for file in files:
            if file == target_pth_name:
                matched_paths.append(os.path.join(root, file))

    if len(matched_paths) == 0:
        print(f"未找到: {target_pth_name}")
        missing.append(id_num)
        continue

    # 如果多个目录下都有同名 pth，只复制第一个
    src_path = matched_paths[0]
    dst_path = os.path.join(pth_target_dir, target_pth_name)

    shutil.copy2(src_path, dst_path)

    copied.append((id_num, src_path, dst_path))

    print(f"已复制: {src_path} -> {dst_path}")

    if len(matched_paths) > 1:
        multiple_found.append((id_num, matched_paths))

# 保存日志
log_path = os.path.join(pth_target_dir, "copied_pth_log.csv")

with open(log_path, "w", encoding="utf-8-sig") as f:
    f.write("id,source,target\n")
    for id_num, src, dst in copied:
        f.write(f"{id_num},{src},{dst}\n")

missing_path = os.path.join(pth_target_dir, "missing_ids.txt")

with open(missing_path, "w", encoding="utf-8") as f:
    for id_num in missing:
        f.write(id_num + "\n")

multi_path = os.path.join(pth_target_dir, "multiple_found.txt")

with open(multi_path, "w", encoding="utf-8") as f:
    for id_num, paths in multiple_found:
        f.write(f"\nID {id_num} 找到多个同名 pth:\n")
        for p in paths:
            f.write(p + "\n")

print("\n完成！")
print(f"CSV 中 ID 数量: {len(ids)}")
print(f"成功复制: {len(copied)} 个 .pth 文件")
print(f"未找到: {len(missing)} 个 ID")
print(f"复制日志: {log_path}")
print(f"多个同名文件记录: {multi_path}")
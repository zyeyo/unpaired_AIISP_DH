import os
import pandas as pd

# 要统计的文件夹路径
folder_path = r"/data/zyeyo/AIISP_DH/csv/"   # 当前文件夹，可以改成你的路径

# PSNR 列名，可根据你的 CSV 文件实际列名修改
psnr_column = "psnr"

results = []

for filename in os.listdir(folder_path):
    if filename.lower().endswith((".csv", ".cvs")):
        file_path = os.path.join(folder_path, filename)

        try:
            df = pd.read_csv(file_path)

            # 统一列名为小写，避免 PSNR / psnr / Psnr 不一致
            df.columns = [col.lower() for col in df.columns]

            if psnr_column not in df.columns:
                print(f"跳过 {filename}: 找不到 psnr 列")
                continue

            avg_psnr = df[psnr_column].mean()

            results.append({
                "filename": filename,
                "average_psnr": avg_psnr
            })

        except Exception as e:
            print(f"读取 {filename} 失败: {e}")

# 按平均 PSNR 从高到低排序
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="average_psnr", ascending=False)

# 取前 30 名
top50 = results_df.head(50)

# 保存结果
top50.to_csv("top50_psnr.csv", index=False, encoding="utf-8-sig")

print("统计完成，前 50 名已保存到 top30_psnr.csv")
print(top50)
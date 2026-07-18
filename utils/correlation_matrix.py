import pandas as pd
import os
from glob import glob

# =========================
# 输入根目录
# =========================
input_root = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\new_data\100_time_series_csv"

# =========================
# 输出根目录
# =========================
output_root = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\new_data\100x100_correlation_matrix"

# 六个类别
categories = [
    "Anomic",
    "Broca",
    "Conduction",
    "Global",
    "Healthy",
    "None"
]

# =========================
# 开始批量处理
# =========================
for category in categories:

    # 当前类别输入文件夹
    input_dir = os.path.join(input_root, category)

    # 当前类别输出文件夹
    output_dir = os.path.join(output_root, category)

    # 自动创建输出文件夹
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有csv文件
    csv_files = glob(os.path.join(input_dir, "*.csv"))

    print(f"\n开始处理类别: {category}")
    print(f"文件数量: {len(csv_files)}")

    # 遍历每个csv文件
    for file_path in csv_files:

        try:
            # 读取csv
            df = pd.read_csv(file_path, header=None)

            # 打印原始形状
            print(f"\n读取文件: {os.path.basename(file_path)}")
            print(f"原始数据形状: {df.shape}")

            # =====================================
            # 计算100×100皮尔逊相关系数矩阵
            # =====================================
            correlation_matrix = df.corr(method='pearson')

            # 输出文件名
            output_file = os.path.join(
                output_dir,
                os.path.basename(file_path)
            )

            # 保存相关矩阵
            correlation_matrix.to_csv(
                output_file,
                index=False,
                header=False
            )

            print(f"相关矩阵形状: {correlation_matrix.shape}")
            print(f"保存成功: {output_file}")

        except Exception as e:

            print(f"处理失败: {file_path}")
            print(f"错误信息: {e}")

print("\n全部处理完成！")

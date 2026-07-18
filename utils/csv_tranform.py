import os
import pandas as pd

# 输入文件夹（txt文件所在位置）
input_folder = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\new_data\400_time_series\Anomic"

# 输出文件夹（csv保存位置）
output_folder = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\new_data\400_time_series_csv\Anomic"

# 如果输出文件夹不存在，则自动创建
os.makedirs(output_folder, exist_ok=True)

# 遍历所有txt文件
for filename in os.listdir(input_folder):

    # 只处理.txt文件
    if filename.endswith(".txt"):

        txt_path = os.path.join(input_folder, filename)

        # csv文件名（把.txt改成.csv）
        csv_filename = os.path.splitext(filename)[0] + ".csv"
        csv_path = os.path.join(output_folder, csv_filename)

        try:
            # 读取txt文件
            # 默认按空格分隔
            data = pd.read_csv(txt_path, header=None, delim_whitespace=True)

            # 保存为csv
            data.to_csv(csv_path, index=False, header=False)

            print(f"转换成功: {filename} -> {csv_filename}")

        except Exception as e:
            print(f"转换失败: {filename}")
            print(e)

print("全部转换完成！")
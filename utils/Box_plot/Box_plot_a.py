import os
import pandas as pd
import matplotlib.pyplot as plt

# 六组CSV所在文件夹
INPUT_DIR = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\every_indicator"

# 输出图片
SAVE_PATH = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\every_indicator\boxplot_metrics.png"

# 获取全部CSV
csv_files = sorted([
    os.path.join(INPUT_DIR, f)
    for f in os.listdir(INPUT_DIR)
    if f.endswith(".csv")
])

# 创建画布
fig, axes = plt.subplots(2,2,figsize=(14, 10))
axes = axes.flatten()

# 四个指标
metrics = ["MSE","KL","R2","Lyapunov"]

# 逐个指标绘制
for idx, metric in enumerate(metrics):
    group_data = []
    for file in csv_files:
        df = pd.read_csv(file)

        # 去除缺失值
        values = df[metric].dropna().values
        group_data.append(values)

    axes[idx].boxplot(
        group_data,
        labels=[str(i) for i in range(1, len(group_data)+1)],
        showfliers=True
    )

    axes[idx].set_title(metric, fontsize=14)
    axes[idx].set_xlabel("Group")
    axes[idx].set_ylabel(metric)
    axes[idx].grid(True, linestyle="--", alpha=0.5)


fig.suptitle("Distribution of Four Metrics Across Six Groups",fontsize=18)

# 自动布局
plt.tight_layout()

# 给总标题留空间
plt.subplots_adjust(top=0.92)

# 保存图片
plt.savefig(SAVE_PATH,dpi=600,bbox_inches="tight")
# plt.close()
plt.show()

print("\n绘图完成")
print("保存位置：")
print(SAVE_PATH)

plt.show()
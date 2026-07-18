import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# 输入 / 输出路径
EXP_DIR = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\new_data\100_time_series_csv"
SAVE_PATH = r"C:\Users\chenzhijia\Desktop\Network-SDE-Inference-main\Network-SDE-Inference_1\utils\new_data\100_time_series_csv"

# 自动创建保存目录（关键！）
os.makedirs(SAVE_PATH, exist_ok=True)

# 读取文件
exp_files = sorted([
    os.path.join(EXP_DIR, f)
    for f in os.listdir(EXP_DIR)
    if f.endswith(".csv")
])

group_names = [
    "Aphasia",
    "Broca",
    "Conduction",
    "Global",
    "Healthy",
    "None"
]

print(f"发现 {len(exp_files)} 组数据")

# 绘图函数
def draw_lyapunov(save_name):

    fig, ax = plt.subplots(figsize=(12, 8))

    data_all = []
    positions = []

    pos = 1

    for file in exp_files:

        df = pd.read_csv(file)

        # 读取 maximum_lyapunov_exponent
        if "maximum_lyapunov_exponent" in df.columns:
            values = df["maximum_lyapunov_exponent"].dropna().values
        else:
            values = df.iloc[:, 6].dropna().values

        data_all.append(values)
        positions.append(pos)

        pos += 1.2

    # boxplot
    bp = ax.boxplot(
        data_all,
        positions=positions,
        widths=0.5,
        showfliers=False,
        patch_artist=True
    )

    color = "blue"

    for i in range(len(bp["boxes"])):
        bp["boxes"][i].set(facecolor="white", edgecolor=color, linewidth=2.5)
        bp["medians"][i].set(color=color, linewidth=2.5)

        bp["whiskers"][2*i].set(color=color, linewidth=2.0)
        bp["whiskers"][2*i+1].set(color=color, linewidth=2.0)

        bp["caps"][2*i].set(color=color, linewidth=2.0)
        bp["caps"][2*i+1].set(color=color, linewidth=2.0)

    # x轴
    ax.set_xticks(positions)
    ax.set_xticklabels(group_names, fontsize=12, fontweight='bold')

    ax.set_ylabel("Maximum Lyapunov Exponent", fontsize=18, fontweight='bold')

    ax.grid(True, linestyle="--", alpha=0.5)

    # 图例
    ax.legend(
        handles=[Patch(facecolor="white", edgecolor="blue", label="Experiment")],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        frameon=False
    )

    plt.tight_layout()

    # 保存
    save_file = os.path.join(SAVE_PATH, save_name)
    plt.savefig(save_file, dpi=600, bbox_inches="tight")

    print(f"已保存: {save_file}")

    plt.show()


# 运行
draw_lyapunov("Lyapunov_boxplot.png")
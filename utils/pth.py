import torch

# 模型路径
MODEL_PATH = r"E:\Network-SDE-Inference\utils\every_indicator_EXP\Anomic_EXP\Lorenz_model.pth"

# 加载模型参数
state_dict = torch.load(MODEL_PATH, map_location="cpu")

print("========== 模型参数列表 ==========")

# 查看所有网络层参数
for name, param in state_dict.items():
    print(name, param.shape)

print("\n========== 参数数量统计 ==========")

total_params = 0
for param in state_dict.values():
    total_params += param.numel()

print(f"模型总参数量: {total_params}")
print(type(state_dict))

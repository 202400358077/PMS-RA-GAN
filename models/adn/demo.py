#encoding:utf-8
import torch
import numpy as np
from ADN1 import adn18
from simam_module import simam_module

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建 ADN18 + SimAM 模型
model = adn18(num_classes=2, attention_module=simam_module)
model.to(device)
model.eval()

# ------------------------------
# 示例输入：256×256 时频图
# ------------------------------
def preprocess(img):
    img = img.astype(np.float32)

    # 归一化
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    # 1 → 3 通道
    img = np.stack([img]*3, axis=-1)

    tensor = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
    return tensor.to(device)

# 随机一张图（替换成你的 WVD）
test_img = np.random.randn(256,256)
x = preprocess(test_img)

with torch.no_grad():
    logits = model(x)
    prob = torch.softmax(logits, dim=1).cpu().numpy()

print("输出概率 [杂波, 目标] =", prob)

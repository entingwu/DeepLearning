import torch
import torch.nn as nn
from IPython.core.pylabtools import figsize
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim

batch_size = 30
lr = 0.001 # 学习率
epochs = 50

# 1. 构造数据
x = torch.randn(1000, 1) # 1000个样本，每个样本1个特征
y = x * 5 + 10 + torch.randn(1000, 1) * 2 # 添加噪声

# 2. 数据集和数据加载器
ds = TensorDataset(x, y)
ds_loader = DataLoader(ds, batch_size=batch_size)

# 3. 选择模型
model = nn.Linear(1, 1) # 线性回归模型

# 4. 定义损失函数和优化器
loss_fn = nn.MSELoss() # 均方误差损失函数
optimizer = optim.SGD(model.parameters(), lr=lr) # 随机梯度下降优化器, 批量

# 5. 训练模型
loss_list = []
for epoch in range(epochs):

  loss_total = 0
  for inputs, target in ds_loader:
    # 1. 正向传播
    y_pred = model(inputs)
    
    # 2. 计算损失
    loss = loss_fn(y_pred, target)
    
    # 3. 反向传播(计算梯度)
    loss.backward()
    
    # 4. 更新参数
    optimizer.step()

    # 5. 清空梯度(清除叶子节点的梯度)
    optimizer.zero_grad()
    # 批次总损失 = 批次的平均损失 * 样本行数
    loss_total += loss.item() * inputs.shape[0] # (N, x)
  
  loss_list.append(loss_total / len(ds)) # 除以总条数

print(model.weight)
print(model.bias)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize = (10, 5))

ax[0].plot(loss_list)

ax[1].scatter(x, y)
ax[1].plot(x, model(x).detach().numpy(), c='r')
plt.show()
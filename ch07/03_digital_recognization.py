import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.common import get_device, get_digital_data

batch_size = 128
lr = 0.01
epochs = 30

device = get_device()
print(device)

# 1. 读取数据
train_x, train_y, test_x, test_y = get_digital_data()

# (N, 784) => (N, C, H, W)
train_x = train_x.reshape(-1, 1, 28, 28)
test_x = test_x.reshape(-1, 1, 28, 28)

# 2. 创建数据加载器
train_ds = TensorDataset(train_x, train_y)
test_ds = TensorDataset(test_x, test_y)

train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=True, drop_last=False)

# 3. 定义模型
model = nn.Sequential(
    nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1), # 卷积层，输出不变
    nn.ReLU(),
    ##nn.MaxPool2d(kernel_size=2, stride=2), # 输出减半

    nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1), # 卷积层，输出不变
    nn.ReLU(),
    ##nn.MaxPool2d(kernel_size=2, stride=2), # 输出减半 7*7

    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1), # 卷积层，输出不变
    nn.ReLU(),

    # 拍平
    nn.Flatten(),
    nn.ReLU(),

    #nn.Linear(32 * 7 * 7, 128),
    nn.Linear(32 * 28 * 28, 128),
    nn.ReLU(),

    nn.Linear(128, 10),
)
model.to(device) # 设置模型运行设备

# 4. 定义损失函数
loss_fn = nn.CrossEntropyLoss() # 交叉熵损失函数

# 5. 定义优化器
optimizer = torch.optim.SGD(model.parameters(), lr=lr) # 随机梯度下降优化器

# 6. 开始训练
for epoch in range(epochs):

  train_loss_total = 0
  train_acc_cnt = 0 # 准确率数量

  model.train() # 使用模型进入训练模式
  for inputs, target in train_dl:
    inputs, target = inputs.to(device), target.to(device)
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

    # 总损失
    train_loss_total += loss.item()
    # 预测的类别数
    y_pred_class = torch.argmax(y_pred, dim=-1) # 最大下标
    train_acc_cnt += (y_pred_class == target).sum().item()

  
  test_loss_total = 0
  test_acc_cnt = 0 # 准确率数量

  # 使用模型进入评估模式
  # 验证阶段只前向，不更新。
  model.eval() 
  for inputs, target in test_dl:
    inputs, target = inputs.to(device), target.to(device)
    # 1. 正向传播
    y_pred = model(inputs)

    # 2. 计算损失
    loss = loss_fn(y_pred, target)

    # 总损失
    test_loss_total += loss.item()
    # 预测的类别数
    y_pred_class = torch.argmax(y_pred, dim=-1) # 最大下标
    test_acc_cnt += (y_pred_class == target).sum().item()
  
  print(f"第{epoch+1}轮/{epochs}轮,训练损失: {train_loss_total / len(train_dl): .6f}", f"训练准确率: {train_acc_cnt / len(train_ds): .6f}", f"验证损失: {test_loss_total / len(test_dl): .6f}", f"验证准确率: {test_acc_cnt / len(test_ds): .6f}")

  
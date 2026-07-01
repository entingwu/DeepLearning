import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.common import get_device, get_digital_data
from torchvision import models

batch_size = 128
lr = 0.1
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
# 原来是三通道。我们的是单通道.28*28
model = models.resnet18(pretrained=False) # 预训练模型
model.conv1 = nn.Conv2d(in_channels=1, out_channels=model.conv1.out_channels, kernel_size=3, stride=1, padding=1)
model.maxpool = nn.Identity() # 恒等函数，去掉最大池化层
model.fc = nn.Linear(in_features=model.fc.in_features, out_features=10) # 输出类别数为10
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
  with torch.no_grad():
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

  
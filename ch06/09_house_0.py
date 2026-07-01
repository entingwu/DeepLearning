import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset # 数据集和数据加载器
import matplotlib.pyplot as plt

from common.common import get_house_data, get_device

batch_size = 128
lr = 0.9
epochs = 100

device = get_device()

# 1. 读取数据
train_x, train_y, test_x, test_y = get_house_data()
num_features = train_x.shape[1] # 特征值数量

# 2. 构建数据集和数据加载器
train_ds = TensorDataset(train_x, train_y)
test_ds = TensorDataset(test_x, test_y)

train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=True, drop_last=False)
# print(num_features)

# 3. 搭建神经网络模型
model = nn.Sequential(
  nn.Linear(num_features, 128),
  nn.BatchNorm1d(128), # 批量一维标准化，BN层
  nn.ReLU(),
  nn.Dropout(0.2), # 随机失活Dropout层。关闭0.2神经元 
  nn.Linear(128, 1)
)

# 4. 定义损失函数
# 相对误差
def loss_fn(y_pred, y_target):
  y_pred.squeeze_() # 降维
  # 范围限制：确保y_pred > 0, 才能求对数
  y_pred = torch.clamp(y_pred, min = 1.0, max = float('inf')) 
  mse = nn.MSELoss()
  return torch.sqrt(mse(torch.log(y_pred), torch.log(y_target)))

# 5. 单独定义权重初始化函数
def init_weight(m):
  if isinstance(m, nn.Linear):
    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')

# 6. 模型训练和测试
def train_test(model, train_dataset, test_dataset, lr, n_epochs, batch_size, device):
  # 1. 初始化
  model.apply(init_weight)
  model.to(device)

  # 2. 定义优化器
  optimizer = optim.Adam(model.parameters(), lr=lr)

  train_loss_list = [] # 记录每个epoch训练误差
  test_loss_list = []  # 记录每个epoch测试误差

  # 3. 按照epoch进行训练和测试
  for epoch in range(epochs):
    # 3.1 训练
    model.train() # 启用正则化，防止过拟合
    train_loss_total = 0
    # 通过loader遍历每个mini-batch数据
    for batch_count, (X, target) in enumerate(train_dl):
      X, target = X.to(device), target.to(device)
      # 前向传播
      y_pred = model(X)
      # 计算损失
      loss = loss_fn(y_pred, target)
      # 反向传播, 计算梯度
      loss.backward()
      # 更新参数
      optimizer.step()
      # 梯度清零
      optimizer.zero_grad()
      train_loss_total += loss.item() # 累加损失, 标量
    
    # 每轮epoch训练结束，计算平均训练误差
    train_loss_avg = train_loss_total / len(train_dl)
    train_loss_list.append(train_loss_avg)

    # 3.2 测试
    model.eval()
    test_loss_total = 0
    with torch.no_grad():
      for X, target in train_dl:
        X, target = X.to(device), target.to(device)
        # 前向传播
        y_pred = model(X)
        # 计算损失
        loss = loss_fn(y_pred, target)
        test_loss_total += loss.item() # 累加损失, 标量
    
    # 每轮epoch训练结束，计算平均训练误差
    test_loss_avg = test_loss_total / len(train_dl)
    test_loss_list.append(test_loss_avg)

    # 打印输出
    print(f"train loss: {train_loss_avg: .6f}, test loss: {test_loss_avg: .6f}")
  # 所有epoch训练结束，返回误差列表
  return train_loss_list, test_loss_list

# train_loss, test_loss同时减少，没有过拟合
train_loss_list, test_loss_list = train_test(model, train_ds, test_ds, lr=lr, n_epochs=epochs, batch_size=batch_size, device=device)
plt.plot(train_loss_list, 'r-', label='train_loss', linewidth=3)
plt.plot(test_loss_list, 'k--', label='test loss', linewidth=2)
plt.legend()
plt.show()

print(model(test_x[:10].to(device)), test_y[:10])
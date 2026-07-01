import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn

import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from common.common import get_house_data, get_device

batch_size = 128
lr = 0.9
epochs = 100

dev = get_device()

# 1. 读取数据
train_x, train_y, test_x, test_y = get_house_data()

# 2. 构建数据集和数据加载器
train_ds = TensorDataset(train_x, train_y)
test_ds = TensorDataset(test_x, test_y)

train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=True, drop_last=False)

# 3. 定义模型
num_features = train_x.shape[1]
model = nn.Sequential(
    nn.Linear(num_features, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(p=0.2),

    nn.Linear(128, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Dropout(p=0.2),

    nn.Linear(64, 1),
)

model.to(dev)


# 4. 给模型初始化参数
def fn(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')


model.apply(fn)


# 5. 定义损失函数
def loss_fn(y_pred, y_target):
    mse = nn.MSELoss()

    y_pred = torch.clamp(y_pred, min=1.0, max=float('inf')).squeeze()
    return torch.sqrt(mse(torch.log(y_pred), torch.log(y_target)))


optimizer = optim.Adam(model.parameters(), lr=lr)

for epoch in range(epochs):

    train_loss_total = 0
    model.train()
    for inputs, target in train_dl:
        inputs, target = inputs.to(dev), target.to(dev)

        y_pred = model(inputs)

        loss = loss_fn(y_pred, target)

        loss.backward()

        optimizer.step()

        optimizer.zero_grad()

        train_loss_total += loss.item()

    train_loss = train_loss_total / len(train_dl)

    test_loss_total = 0
    model.eval()
    for inputs, target in test_dl:
        inputs, target = inputs.to(dev), target.to(dev)

        y_pred = model(inputs)

        loss = loss_fn(y_pred, target)

        test_loss_total += loss.item()

    test_loss = test_loss_total / len(test_dl)

    print(f" train_loss:{train_loss:.6f}, test_loss:{test_loss:.6f}")

print(model(test_x[:10].to(dev)), test_y[:10])

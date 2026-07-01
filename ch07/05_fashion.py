import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from common.common import get_digital_data, get_device, get_fashion_data
from torchvision import models

batch_size = 128
lr = 0.1
epochs = 50

device = get_device()
print(device)

# 1. 读取数据
train_x, train_y, test_x, test_y = get_fashion_data()

# 2. 构建数据集和数据加载器
train_ds = TensorDataset(train_x, train_y)
test_ds = TensorDataset(test_x, test_y)

train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=True, drop_last=False)

# 3. 定义模型
model = models.resnet18(pretrained=False)
model.conv1 = nn.Conv2d(1, model.conv1.out_channels, kernel_size=3, stride=1, padding=1)
model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 10)
model.to(device)  # 设置模型运行的设备

# 4. 定义损失函数
loss_fn = nn.CrossEntropyLoss()

# 5. 定义优化器
optimizer = optim.SGD(model.parameters(), lr=lr)

# 6. 开始训练
for epoch in range(epochs):

    train_loss_total = 0
    train_acc_cnt = 0
    model.train()  # 使用模型进入训练模式
    for inputs, target in train_dl:
        inputs, target = inputs.to(device), target.to(device)
        # 正向传播
        y_pred = model(inputs)
        # 计算损失
        loss = loss_fn(y_pred, target)
        # 反向传播
        loss.backward()
        # 更新参数
        optimizer.step()
        # 梯度清零
        optimizer.zero_grad()

        # 总损失
        train_loss_total += loss.item()

        # 预测的类别数
        y_pred_class = torch.argmax(y_pred, dim=-1)
        train_acc_cnt += (y_pred_class == target).sum().item()

    test_loss_total = 0
    test_acc_cnt = 0
    model.eval()  # 使用模型进入验证模式
    for inputs, target in test_dl:
        inputs, target = inputs.to(device), target.to(device)
        # 正向传播
        y_pred = model(inputs)
        # 计算损失
        loss = loss_fn(y_pred, target)

        # 总损失
        test_loss_total += loss.item()

        # 预测的类别数
        y_pred_class = torch.argmax(y_pred, dim=-1)
        test_acc_cnt += (y_pred_class == target).sum().item()

    print(
        f"第{epoch + 1:02}/{epochs}轮,"
        f"训练损失: {train_loss_total / len(train_dl):.6f}, 训练准确率: {train_acc_cnt / len(train_ds):.6f}, "
        f"验证损失: {test_loss_total / len(test_dl):.6f}, 验证准确率: {test_acc_cnt / len(test_ds):.6f}")

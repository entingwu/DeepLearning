import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from common.common import get_digital_data

batch_size = 128
lr = 0.01
epochs = 30

# 1. 读取数据
train_x, train_y, test_x, test_y = get_digital_data()

# 2. 构建数据集和数据加载器
train_ds = TensorDataset(train_x, train_y)
test_ds = TensorDataset(test_x, test_y)

train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=True, drop_last=False)

# 3. 定义模型
model = nn.Sequential(
    nn.Linear(784, 200),
    nn.ReLU(),
    nn.Linear(200, 100),
    nn.ReLU(),
    nn.Linear(100, 10),
)

# 4. 定义损失函数
# 新手最常见的 bug:在模型最后加了一层 softmax,然后又用 nn.CrossEntropyLoss,结果相当于做了两次 softmax → 训练得极慢甚至发散。记住:用 CrossEntropyLoss 就传 logits,千万别 softmax!
loss_fn = nn.CrossEntropyLoss() # 交叉熵损失函数

# 5. 定义优化器
optimizer = optim.SGD(model.parameters(), lr=lr) # 随机梯度下降优化器

# 6. 开始训练
for epoch in range(epochs):

  train_loss_total = 0
  train_acc_cnt = 0 # 准确率数量

  model.train() # 使用模型进入训练模式
  for inputs, target in train_dl:
    # 1. 正向传播, logits(softmax 前的原始分数)
    # 这里把 softmax+CE 合在一起算 ŷ 和 L
    y_pred = model(inputs)

    # 2. 计算损失, SoftmaxWithLoss
    # 这里在内部直接用 ŷ−y 反传回去
    loss = loss_fn(y_pred, target)

    # 3. 反向传播(计算梯度)
    # y^​−y 在这里被使用
    loss.backward()

    # 4. 更新参数
    optimizer.step()

    # 5. 清空梯度(清除叶子节点的梯度)
    optimizer.zero_grad()

    # 总损失
    # 损失:每个 batch 加一次
    train_loss_total += loss.item() # 这一批的平均损失（标量）
    # 预测的类别数
    y_pred_class = torch.argmax(y_pred, dim=-1) # 最大下标
    # 准确率:每个 batch 加的是"这批答对的样本数"
    train_acc_cnt += (y_pred_class == target).sum().item() # 这批答对几个,加几

  # len(train_ds), 样本总数，比如 33600 条
  # len(train_dl), 批次总数， 批次总数 = ceil(33600 / 128) = 263 批
  # 每一批的平均损失: train_loss_total / len(train_dl)   # 263 个批损失 / 263 批 = 平均每批损失
  # 循环结束后,train_acc_cnt = 整个训练集答对的样本总数(比如 31500)。要算准确率 = 答对样本数 / 样本总数,所以除以样本数:
  # train_acc_cnt / len(train_ds)   # 31500 / 33600 = 0.9375
  print(f"第{epoch+1}轮/{epochs}轮,训练损失: {train_loss_total / len(train_dl): .6f}", f"训练准确率: {train_acc_cnt / len(train_ds): .6f}")

  
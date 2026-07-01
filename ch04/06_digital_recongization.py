import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from common.common import get_digital_data

# 1.. 读取数据

train_x,train_y,test_x,test_y = get_digital_data()

# 2. 定义模型
model = nn.Sequential(
    nn.Linear(784, 50),
    nn.ReLU(),

    nn.Linear(50, 100),
    nn.ReLU(),

    nn.Linear(100, 10),
    #nn.Softmax(dim= -1) # 不需要添加: 训练时Softmax已经和损失函数整合到了一起
)

# 3. 加载模型参数
state_dic = torch.load("../data/nn_example.pt", map_location="cpu")
model.load_state_dict(state_dic)

#4. 预测
y_pred = model(train_x)

print(y_pred)

#5. 计算准确率
y_class = torch.argmax(y_pred, dim=-1) # 预测的类别
print(y_class)
acc_cnt = (y_class == train_y).sum().item()

acc = acc_cnt / len(train_y)
print(acc)

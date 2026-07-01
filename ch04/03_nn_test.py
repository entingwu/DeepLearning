import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()

        # 定义层级结构
        self.linear1 = nn.Linear(3, 4)
        self.linear2 = nn.Linear(4, 4)
        self.out = nn.Linear(4, 2)

    def forward(self, x):
        x = self.linear1(x)
        x = x.tanh()

        x = self.linear2(x)
        x = torch.relu(x)

        x = self.out(x)
        y = nn.Softmax(dim=-1)(x)

        return y

if __name__ == '__main__':
    # 1. 定义输入数据
    x = torch.randn(10, 3)

    # 2. 创建模型
    model = MyModel()

    # 3. 向前传播
    y = model(x)

    print(y)
import torch
import torch.nn as nn


class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()

        # 定义层级结构
        self.linear1 = nn.Linear(3, 4)
        self.linear1_act_fn = nn.Tanh()

        self.linear2 = nn.Linear(4, 4)
        self.linear2_act_fn = nn.ReLU()

        self.out = nn.Linear(4, 2)
        self.out_act_fn = nn.Softmax(dim=-1)

    def forward(self, x):
        for m in self.modules():
            if not isinstance(m, MyModel):
                x = m(x)
        return x


if __name__ == '__main__':
    # 1. 定义输入数据
    x = torch.randn(10, 3)

    # 2. 创建模型
    model = MyModel()

    # 3. 向前传播
    y = model(x)

    print(y)


    # 查看模型参数
    print(model.linear1.weight)
    print(model.linear1.bias)

    # 遍历所有参数
    print("====================")
    for p in model.parameters():
        print(p)

    print("========带名字的参数============")
    for name, p in model.named_parameters():
        print(name)
        print(p)
        print("-------------------")

    print("状态字典")
    dict  = model.state_dict()
    print(dict)

    print("第三方查看参数  pip install torchsummary")
    from torchsummary import summary
    summary(model, input_size=(3,), batch_size=10, device='cpu')


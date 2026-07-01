import torch
import torch.nn as nn

x = torch.randn(10, 3)

model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),

    nn.Linear(4, 4),
    nn.ReLU(),

    nn.Linear(4, 2),
    nn.Softmax(dim=-1)
)

y = model(x)

print(y)

print("========带名字的参数============")
for name, p in model.named_parameters():
    print(name)
    print(p)
    print("-------------------")
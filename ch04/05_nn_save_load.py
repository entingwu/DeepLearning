import torch
import torch.nn as nn

x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]).float()

model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),

    nn.Linear(4, 4),
    nn.ReLU(),

    nn.Linear(4, 2),
    nn.Softmax(dim=-1)
)

# 加载模型的参数
state_dic = torch.load("model.pth")
model.load_state_dict(state_dic)


y = model(x)

print(y)

# 保存模型
#torch.save(model.state_dict(), 'model.pth')


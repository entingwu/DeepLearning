import torch
import torch.nn as nn

batch_size = 10

# 1. 构造数据
x = torch.tensor([10.0], requires_grad=True)
y = torch.tensor([5.0], requires_grad=True)

# 2. 定义w 和 b
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# 3. 定义损失函数
loss_fn = nn.MSELoss()

# 4. 正向传播
z = w * x + b # 1*10+1
z.retain_grad() # 非叶子节点不要自动清零

# 5. 计算损失
loss = loss_fn(z, y)
loss.retain_grad() # 非叶子节点不要自动清零

# 6. 反向传播: 一定是从损失开始
loss.backward()

# 7. 验证各个节点的梯度
print(f"loss.grad: {loss.grad}") # 对自己求导 = 1
# (y^ - y)^2 对 y^ 求导 = 2 * (y^ - y) * 1
# 2*(w*x+b-y)= 2*(1*10+1-5)=12
print(f"z: {z.grad}")
print(f"y: {y.grad}")  

# w.grad = 12*x = 12*10 = 120
print(f"w: {w.grad}") 
print(f"b: {b.grad}") 

print(f"x: {x.grad}") #12

# 4. 正向传播
z = w * x + b
z.retain_grad() # 非叶子节点不要自动清零

# 5. 计算损失
loss = loss_fn(z, y)
loss.retain_grad()

# 6. 反向传播: 一定是从损失开始
loss.backward()

print("--------------")

# 7 验证各个节点的梯度
print(f"loss: {loss.grad}")
print(f"z: {z.grad}")
print(f"y: {y.grad}")

print(f"w: {w.grad}")
print(f"b: {b.grad}")

print(f"x: {x.grad}")

print(x.is_leaf)
print(y.is_leaf)
print(z.is_leaf)
print(w.is_leaf)
print(b.is_leaf)
print(loss.is_leaf) # loss 非叶子节点
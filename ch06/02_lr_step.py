import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.optim.lr_scheduler import StepLR

# 定义目标函数（模拟损失函数）
def f(w):
  return (w ** 2).dot(torch.tensor([0.05, 1]))

def grad_desc(w, optimizer, lr_scheduler, iter_num):
  w0_list = []
  w1_list = []
  lr_list = []
  for epoch in range(iter_num):
    w0_list.append(w[0].item()) # w是tensor
    w1_list.append(w[1].item())
    lr_list.append(optimizer.param_groups[0]['lr']) # 获取当前学习率

    # 1. 计算损失
    loss = f(w)

    # 2. 反向传播(计算梯度)
    loss.backward()

    # 3. 更新参数
    optimizer.step() 

    # 4. 清空梯度(清除叶子节点的梯度)
    optimizer.zero_grad() 

    # 5. 更新学习率
    lr_scheduler.step()
    # lr_scheduler.optimizer = optimizer

    # w0横轴， w1纵轴，loss颜色深浅
  return w0_list, w1_list, lr_list

if __name__ == "__main__":
  # 初始化参数
  w = torch.tensor([-7, 2.0]) # 初始化参数

  # 定义超参数
  lr = 0.9 # 学习率
  iter_num = 1000 # 迭代次数

  # 定义优化器

  ### SGD
  # w is tensor, so we need to wrap it in a list to pass to the optimizer
  # lr 学习率
  w_clone = w.clone().requires_grad_(True) # 复制一份 w, 并设置 requires_grad=True
  optimizer = torch.optim.SGD([w_clone], lr=lr) # 随机梯度下降优化器
  
  # gamma 学习率衰减到原来多少倍
  lr_scheduler = StepLR(optimizer, step_size=30, gamma=0.7) # 学习率衰减
  w0_list, w1_list, lr_list = grad_desc(w_clone, optimizer, lr_scheduler, iter_num)
  
  fig, ax = plt.subplots(1, 2, figsize = (10, 5))
  ax[0].plot(w0_list, w1_list, label = "SGD", color='c')
  ax[1].plot(lr_list, label = "Lr_step")

  # 绘制等高线    
  ## 生成网格采样点    
  w0_grid, w1_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))    
  y_grid = 0.05 * w0_grid ** 2 + w1_grid ** 2  # 计算y    
  plt.contour(w0_grid, w1_grid, y_grid, levels=30, colors='gray')  # levels 等高线的数量
  
  plt.legend()
  plt.show()

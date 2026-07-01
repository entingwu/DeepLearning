import torch
import matplotlib.pyplot as plt
import numpy as np

# 定义目标函数（模拟损失函数）
def f(w):
  return (w ** 2).dot(torch.tensor([0.05, 1]))

def grad_desc(w, optimizer, iter_num):
  w0_list = []
  w1_list = []
  for i in range(iter_num):
    w0_list.append(w[0].item()) # w是tensor
    w1_list.append(w[1].item())
    # 1. 计算损失
    loss = f(w)

    # 2. 反向传播(计算梯度)
    loss.backward()

    # 3. 更新参数
    optimizer.step() 

    # 4. 清空梯度(清除叶子节点的梯度)
    optimizer.zero_grad() 

    # w0横轴， w1纵轴，loss颜色深浅
  return w0_list, w1_list

if __name__ == "__main__":
  # 初始化参数
  w = torch.tensor([-7, 2.0]) # 初始化参数

  # 定义超参数
  lr = 0.05 # 学习率
  iter_num = 1000 # 迭代次数

  # 定义优化器

  ### SGD
  # w is tensor, so we need to wrap it in a list to pass to the optimizer
  # lr 学习率
  w_clone = w.clone().requires_grad_(True) # 复制一份 w, 并设置 requires_grad=True
  optimizer = torch.optim.SGD([w_clone], lr=lr) # 随机梯度下降优化器
  w0_list, w1_list = grad_desc(w_clone, optimizer, iter_num)
  plt.plot(w0_list, w1_list, label = "SGD")

  ### Momentum 动量法
  w_clone = w.clone().requires_grad_(True) # 复制一份 w, 并设置 requires_grad=True
  optimizer = torch.optim.SGD([w_clone], lr=lr, momentum=0.9) # 动量法优化器
  w0_list, w1_list = grad_desc(w_clone, optimizer, iter_num)
  plt.plot(w0_list, w1_list, label = "Momentum")

  # 绘制等高线    
  ## 生成网格采样点    
  w0_grid, w1_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))    
  y_grid = 0.05 * w0_grid ** 2 + w1_grid ** 2  # 计算y    
  plt.contour(w0_grid, w1_grid, y_grid, levels=30, colors='gray')  # levels 等高线的数量
  
  plt.legend()
  plt.show()

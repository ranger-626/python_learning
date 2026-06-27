import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =====================================================================

# =====================================================================
try:
    import torch_directml
    device = torch_directml.device()
    
except ImportError:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  

# =====================================================================
# 2. 搭建卷积神经网络 (CNN) 架构
# =====================================================================
class MNISTCNN(nn.Module):
    def __init__(self):
        super(MNISTCNN, self).__init__()
        # 第一层卷积：输入 1 个通道（灰度图），输出 16 个特征通道，卷积核大小 3x3，外圈补一圈 0 (padding=1)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        
        # 最大池化层：窗口 2x2，步长 2。作用是将图片的高和宽各缩减一半
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 第二层卷积：输入 16 个通道，输出 32 个通道，卷积核 3x3，padding=1
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        # 维度推导：
        # 输入: 1x28x28 -> conv1 -> 16x28x28 -> pool -> 16x14x14
        # 16x14x14 -> conv2 -> 32x14x14 -> pool -> 32x7x7
        # 展平后大小：32 * 7 * 7 = 1568
        
        # 全连接层
        self.fc1 = nn.Linear(32 * 7 * 7, 128)  # 隐层：1568 -> 128
        self.fc2 = nn.Linear(128, 10)          # 输出层：128 -> 10 (对应数字 0-9)

    def forward(self, x):
        # 数据在网络中的前向流动路线
        x = self.pool(F.relu(self.conv1(x)))  # 卷积 -> 激活 -> 池化
        x = self.pool(F.relu(self.conv2(x)))  # 卷积 -> 激活 -> 池化
        
        # 展平操作：将三维特征图拉伸成一维向量，以便输入全连接层
        x = x.view(-1, 32 * 7 * 7)
        
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# =====================================================================
# 3. 训练与验证循环
# =====================================================================
def train_model(model, train_loader, criterion, optimizer, device, epoch):
    model.train()  # 切换到训练模式
    running_loss = 0.0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        # 将数据迁移到指定设备
        data, target = data.to(device), target.to(device)
        
        # 核心五步法
        optimizer.zero_grad()               # 1. 梯度清零
        output = model(data)                # 2. 前向传播
        loss = criterion(output, target)    # 3. 计算误差
        loss.backward()                     # 4. 反向传播
        optimizer.step()                    # 5. 更新参数
        
        running_loss += loss.item()
        if batch_idx % 200 == 199:  # 每 200 个批次打印一次进度
            print(f"训练轮次: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} "
                  f"({100. * batch_idx / len(train_loader):.0f}%)]\t当前误差(Loss): {running_loss / 200:.6f}")
            running_loss = 0.0

def test_model(model, test_loader, criterion, device):
    model.eval()  # 切换到评估考试模式
    test_loss = 0
    correct = 0
    
    with torch.no_grad():  # 考试阶段关闭梯度计算
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)     # 预测概率最大的数字
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f"\n【测试集表现】 平均 Loss: {test_loss:.4f}, 准确率: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n")
    return accuracy

# =====================================================================
# 4. 主程序入口
# =====================================================================
if __name__ == '__main__':
    # 准备手写数字数据集并进行标准化预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    print("正在加载/下载 MNIST 数据集")
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # 实例化模型、损失函数和优化器
    model = MNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()                     # 分类任务经典交叉熵
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # 自动调整学习率的 Adam

    # 开始训练 5 轮
    epochs = 5
    print("--- 启动训练循环 ---")
    for epoch in range(1, epochs + 1):
        train_model(model, train_loader, criterion, optimizer, device, epoch)
        test_model(model, test_loader, criterion, device)

    # =====================================================================
    # 5. 跨语言导出
    # =====================================================================
    print("--- 正在保存与导出模型 ---")
    
    model.eval()
    model.to('cpu') 
    
    dummy_input = torch.rand(1, 1, 28, 28) 
    traced_cell = torch.jit.trace(model, dummy_input) 
    
    # 核心产物：直接导出为跨语言的 .pt 文件
    traced_cell.save("mnist_cnn_model.pt") 
    
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms

# 1. 声明 CNN 架构（必须与训练保持一致）
class MNISTCNN(nn.Module):
    def __init__(self):
        super(MNISTCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 2. 高级预处理函数（裁剪、缩放、居中、加粗）
def preprocess_custom_image(image_path):
    img = Image.open(image_path).convert('L')
    
    # 自动识别底色，防止黑白反转
    edge_pixels = [img.getpixel((0,0)), img.getpixel((img.width-1, 0)), 
                   img.getpixel((0, img.height-1)), img.getpixel((img.width-1, img.height-1))]
    if sum(edge_pixels) / 4 > 127:
        img = ImageOps.invert(img)
    
    # 裁剪边界
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    
    # 缩放到 20x20
    w, h = img.size
    max_dim = max(w, h)
    scale = 20.0 / max_dim
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # 贴到 28x28 黑底正中央
    container = Image.new('L', (28, 28), 0)
    offset_x = (28 - new_w) // 2
    offset_y = (28 - new_h) // 2
    container.paste(img, (offset_x, offset_y))
    
    # 高斯模糊加粗线条
    container = container.filter(ImageFilter.SMOOTH_MORE)
    container = container.filter(ImageFilter.GaussianBlur(radius=0.8))
    
    return container

# 3. 初始化模型
device = torch.device("cpu")
model = torch.jit.load("mnist_cnn_model.pt")
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 4. 生成 1 到 9 的文件名列表（没有前导零）
file_names = [f"{i}.png" for i in range(1, 10)]  # 生成 ['1.png', '2.png', ..., '9.png']

print("\n" + "="*45)
print(" 🚀  MNIST 卷积神经网络 - 1到9张图片批量推理程序 ")
print("="*45)
print(f"{'图片文件名':<15} | {'AI 识别预测结果':<15}")
print("-"*45)

# 5. 循环遍历预测
missing_count = 0
for file_name in file_names:
    if not os.path.exists(file_name):
        print(f"{file_name:<17} | ❌ 找不到该文件")
        missing_count += 1
        continue
        
    try:
        # 预处理与预测
        processed_img = preprocess_custom_image(file_name)
        img_tensor = transform(processed_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            prediction = output.argmax(dim=1, keepdim=True).item()
            
        print(f"{file_name:<17} | 🔮 【 {prediction} 】")
        
    except Exception as e:
        print(f"{file_name:<17} | 💥 出错了: {str(e)}")

print("="*45)
if missing_count > 0:
    print(f"💡 提示：有 {missing_count} 张图片未找到，请确认它们已放入项目文件夹中。")
print("\n批量推理结束啦！")
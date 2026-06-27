import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms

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

def preprocess_custom_image(image_path):
    """
    高级预处理：自动裁剪数字边界、加粗笔画并居中，对齐 MNIST 数据集分布
    """
    # 1. 读取并转为灰度图
    img = Image.open(image_path).convert('L')
    
    # 【防止黑白反转】MNIST 是黑底白字。如果用户传了白底黑字，自动反转
    # 我们通过计算边缘像素的均值来判断底色
    edge_pixels = [img.getpixel((0,0)), img.getpixel((img.width-1, 0)), 
                   img.getpixel((0, img.height-1)), img.getpixel((img.width-1, img.height-1))]
    if sum(edge_pixels) / 4 > 127:
        img = ImageOps.invert(img)
    
    # 2. 自动寻找数字的边界 (Bounding Box) 并裁剪出来
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    
    # 3. 将裁剪出来的数字等比例缩放到 20x20 大小（MNIST 标准：数字占中心 20x20，四周留白到 28x28）
    w, h = img.size
    max_dim = max(w, h)
    scale = 20.0 / max_dim
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # 4. 把 20x20 的数字粘贴到一个 28x28 的纯黑底板正中央（实现完美居中）
    container = Image.new('L', (28, 28), 0)
    offset_x = (28 - new_w) // 2
    offset_y = (28 - new_h) // 2
    container.paste(img, (offset_x, offset_y))
    
    # 5. 
    container = container.filter(ImageFilter.SMOOTH_MORE)
    container = container.filter(ImageFilter.GaussianBlur(radius=0.8))
    
    return container

# 准备阅卷
device = torch.device("cpu")
model = torch.jit.load("mnist_cnn_model.pt")
model.eval()

image_path = "test_num.png"
try:
    # 使用高级预处理函数
    processed_img = preprocess_custom_image(image_path)
    
    processed_img.save("ai_vision_debug.png")
except FileNotFoundError:
    print(f"❌ 找不到图片：{image_path}")
    exit()

# 标准化并送入网络
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
img_tensor = transform(processed_img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(img_tensor)
    prediction = output.argmax(dim=1, keepdim=True).item()
    
print("\n" + "="*30)
print(f" 识别结果: 【 {prediction} 】")
print("="*30 + "\n")
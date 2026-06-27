import os
import glob  # 专门用来匹配文件名的利器
from PIL import Image, ImageOps, ImageFilter

def save_preview_steps(image_path, base_out_dir="debug_steps"):
    """
    接收一张图片，执行 6 步预处理，并将每一步的高清快照保存在专属的整洁文件夹中。
    """
    # =======================================================
    # 0. 自动建立极其整洁的专属文件夹
    # =======================================================
    # 提取纯文件名（比如把 "test_num_01.png" 变成 "test_num_01"）
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # 拼接出保存目录： debug_steps/test_num_01/
    save_dir = os.path.join(base_out_dir, base_name)
    os.makedirs(save_dir, exist_ok=True) 

    print(f"📁 正在处理图片: {image_path}")
    print(f"📂 它的中间步骤将被整齐收纳在: {save_dir}/\n")

    # =======================================================
    # 开始流水线处理与步步存档
    # =======================================================
    
    # Step 0: 读取原图并转为灰度
    img = Image.open(image_path).convert('L')
    img.save(os.path.join(save_dir, "00_original_grayscale.png"))
    print("  ✅ [Step 0] 原始手写图已读取并灰度化")

    # Step 1: 初步缩放至 28x28
    small = img.resize((28, 28), Image.Resampling.LANCZOS)
    small.save(os.path.join(save_dir, "01_scaled_28x28.png"))
    print("  ✅ [Step 1] 画布被初步压缩至 28x28")

    # Step 2: 自动反色（防止白底黑字干扰 AI）
    edge_sum = small.getpixel((0,0)) + small.getpixel((27,0)) + small.getpixel((0,27)) + small.getpixel((27,27))
    if edge_sum / 4 > 127:
        small = ImageOps.invert(small)
        print("  ✅ [Step 2] 检测到白底，已翻转为标准的【黑底白字】")
    else:
        print("  ✅ [Step 2] 已经是黑底，保持不变")
    small.save(os.path.join(save_dir, "02_color_corrected.png"))

    # Step 3: 寻找数字的极限边界并裁剪（去除多余留白）
    bbox = small.getbbox()
    if bbox:
        cropped = small.crop(bbox)
        print(f"  ✅ [Step 3] 提取出数字核心边界 {bbox} 并成功裁剪")
    else:
        cropped = small
        print("  ⚠️ [Step 3] 图片可能是纯黑的，未找到边界")
    cropped.save(os.path.join(save_dir, "03_cropped_bbox.png"))

    # Step 4: 等比例缩放至最长边 20px（对齐 MNIST 官方规格）
    w, h = cropped.size
    max_dim = max(w, h)
    scale = 20.0 / max_dim if max_dim > 0 else 1
    new_w, new_h = int(w * scale), int(h * scale)
    scaled = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    scaled.save(os.path.join(save_dir, "04_scaled_20x20.png"))
    print(f"  ✅ [Step 4] 主体等比例缩放至 {new_w}x{new_h}")

    # Step 5: 居中贴到 28x28 纯黑底板（完美居中）
    container = Image.new('L', (28, 28), 0)
    offset_x = (28 - new_w) // 2
    offset_y = (28 - new_h) // 2
    container.paste(scaled, (offset_x, offset_y))
    container.save(os.path.join(save_dir, "05_final_centered_28x28.png"))
    print("  ✅ [Step 5] 已重新居中对齐至 28x28 纯黑底板")

    # Step 6: 高斯模糊加粗（模拟真实考卷的毛笔/马克笔边缘，大幅提升准确率）
    blurred = container.filter(ImageFilter.SMOOTH_MORE)
    blurred = blurred.filter(ImageFilter.GaussianBlur(radius=0.8))
    blurred.save(os.path.join(save_dir, "06_gaussian_blurred.png"))
    print("  ✅ [Step 6] 注入高斯模糊，补全笔锋边缘特征")

    print("-" * 60)

# =======================================================
# 主程序入口：一键自动抓取所有带 test_num 的图片
# =======================================================
if __name__ == '__main__':
    print("\n🚀 启动【test_num 格式】答辩素材批量生成系统...\n")
    
    # 【智能匹配】：这行代码会把当前目录下所有以 test_num 开头的 png 或 jpg 图片全部找出来
    # 比如 test_num.png, test_num_1.png, test_num_02.jpg 都会被一网打尽
    target_files = glob.glob("test_num*.*")
    
    if not target_files:
        print("❌ 未在当前目录下找到任何以 'test_num' 开头的文件！")
        print("💡 瑾的温馨提示：请确认你的手写图片已经改名为类似 'test_num_01.png' 并放在了这个脚本的同级目录下哦。")
    else:
        print(f"🔍 成功扫描到 {len(target_files)} 个匹配文件，开始批量生成...\n")
        for file_path in target_files:
            save_preview_steps(file_path)
            
        print("🎉 属于你的 test_num 系列快照已全部整齐入库！快去 debug_steps 文件夹看看吧！\n")
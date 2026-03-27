import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

def compute_sobel_gradients(region: np.ndarray):
    """
    对输入的二维图像区域计算 Sobel 梯度，返回水平和垂直梯度绝对值之和。
    """
    # 如果区域太小（比如边界处不足 3x3），无法卷积，直接返回 0
    if region.shape[0] < 3 or region.shape[1] < 3:
        return 0.0, 0.0

    # 定义 Sobel 算子
    # sobel_x 检测水平方向的变化（即垂直边缘）
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])
    
    # sobel_y 检测垂直方向的变化（即水平边缘）
    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]])

    # 进行 2D 卷积运算 (mode='valid' 去除卷积边界效应)
    grad_x = convolve2d(region, sobel_x, mode='valid')
    grad_y = convolve2d(region, sobel_y, mode='valid')

    # 计算梯度绝对值之和
    sum_Gx = np.sum(np.abs(grad_x))
    sum_Gy = np.sum(np.abs(grad_y))

    return sum_Gx, sum_Gy


def derive_mode_and_transform(recon_image: np.ndarray, block_y: int, block_x: int, W: int = 8, T: int = 3):
    """
    利用当前块相邻的 L 形模板推断纹理方向，直接决定预测模式和变换核。
    
    参数:
        recon_image: 已经解码重建的整张图像矩阵
        block_y, block_x: 当前需要预测的块的左上角坐标
        W: 块大小 (默认 8x8)
        T: L 形模板的厚度 (默认取周围 3 行 3 列，以满足 Sobel 的 3x3 需求)
    """
    
    img_h, img_w = recon_image.shape
    total_Gx = 0.0
    total_Gy = 0.0
    
    # =======================================================
    # 步骤 1：提取 L 形模板并计算梯度
    # =======================================================
    
    # 提取 Top 区域 (当前块正上方，厚度为 T，宽度为 W + T，覆盖左上角)
    if block_y >= T:
        start_x = max(0, block_x - T)
        top_region = recon_image[block_y - T : block_y, start_x : block_x + W]
        Gx, Gy = compute_sobel_gradients(top_region)
        total_Gx += Gx
        total_Gy += Gy
        
    # 提取 Left 区域 (当前块正左方，宽度为 T，高度为 W)
    if block_x >= T:
        left_region = recon_image[block_y : min(img_h, block_y + W), block_x - T : block_x]
        Gx, Gy = compute_sobel_gradients(left_region)
        total_Gx += Gx
        total_Gy += Gy

    # =======================================================
    # 步骤 2：方向性判决逻辑 (核心契约)
    # =======================================================
    # 注意：
    # Gx (Sobel X) 提取的是纵向的线条（即水平方向跨度剧烈，形成垂直纹理）
    # Gy (Sobel Y) 提取的是横向的线条（即垂直方向跨度剧烈，形成水平纹理）
    
    # 设定一个阈值比例（比如 2.0，意味着某方向特征必须是另一个方向的两倍以上才算显著）
    THRESHOLD_RATIO = 2.0
    
    # 情况 A：毫无边缘，平滑区域
    if total_Gx == 0 and total_Gy == 0:
        prediction_mode = "DC_Predict"
        transform_core = "DCT"
        texture_type = "Smooth / Border"
        
    # 情况 B：垂直纹理显著
    elif total_Gx > THRESHOLD_RATIO * total_Gy:
        prediction_mode = "Vertical_Predict"
        transform_core = "Vertical_KLT"
        texture_type = "Vertical Texture"
        
    # 情况 C：水平纹理显著
    elif total_Gy > THRESHOLD_RATIO * total_Gx:
        prediction_mode = "Horizontal_Predict"
        transform_core = "Horizontal_KLT"
        texture_type = "Horizontal Texture"
        
    # 情况 D：梯度差不多，说明杂乱无章或者是 45 度斜向纹理
    else:
        prediction_mode = "DC_Predict"
        transform_core = "DCT"
        texture_type = "Complex / Random Texture"

    return prediction_mode, transform_core, texture_type, (total_Gx, total_Gy)


# ==========================================
# 测试演示代码
# ==========================================
if __name__ == "__main__":
    
    # 1. 构造一个 64x64 的测试图像（左半边水平条纹，右半边垂直条纹）
    img_size = 64
    test_img = np.zeros((img_size, img_size))
    for i in range(img_size):
        if (i // 4) % 2 == 0:
            test_img[i, :img_size//2] = 255  # 左半边水平
    for j in range(img_size//2, img_size):
        if (j // 4) % 2 == 0:
            test_img[:, j] = 255             # 右半边垂直


    # 2. 调用未修改的原始函数，测试一个位于左半边(水平纹理)的块
    # 比如选坐标 (y=32, x=16) 这个块
    pred, trans, tex_type, grads = derive_mode_and_transform(test_img, block_y=32, block_x=16)
    
    print("--- 原始核心逻辑推导结果 (以左侧局部块为例) ---")
    print(f"环境纹理分析结果: {tex_type}")
    print(f"水平梯度和 (Gx, 测垂直边): {grads[0]}")
    print(f"垂直梯度和 (Gy, 测水平边): {grads[1]}")
    print(f"--> 选定预测模式: {pred}")
    print(f"--> 选定变换核: {trans}\n")


    # 3. 主程序内部专门为“画图”重新算一次全图的 2D 卷积
    # 这里使用 mode='same' 是为了让画出来的结果和原图尺寸一样大
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [ 0,  0,  0], [ 1,  2,  1]])
    
    full_grad_x = convolve2d(test_img, sobel_x, mode='same', boundary='symm')
    full_grad_y = convolve2d(test_img, sobel_y, mode='same', boundary='symm')

    # 4. 使用 matplotlib 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(test_img, cmap='gray')
    axes[0].set_title('Original Input Image\n(Left: Horizontal, Right: Vertical)')
    axes[0].axis('off')

    axes[1].imshow(np.abs(full_grad_x), cmap='hot')
    axes[1].set_title('Sobel X Response (Gx)\n[Detects Vertical Edges]')
    axes[1].axis('off')

    axes[2].imshow(np.abs(full_grad_y), cmap='hot')
    axes[2].set_title('Sobel Y Response (Gy)\n[Detects Horizontal Edges]')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('sobel_edges.png', dpi=150)
    print("图像已保存为: sobel_edges.png")
    
    # 本地运行可以取消注释弹窗显示
    # plt.show()
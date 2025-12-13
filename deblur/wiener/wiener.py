import os
import cv2
import numpy as np
from scipy.signal import fftconvolve
# 引入 img_as_float 方便统一数据类型
from skimage import io, color, img_as_ubyte, img_as_float

# ==========================================
# 1. 核心算法函数定义 (保持不变)
# ==========================================

def estimate_kernel_blind_lr(img_blurred, init_kernel, max_iterations=20):
    """
    使用 Blind Richardson-Lucy 算法迭代估计模糊核 (针对单通道)
    """
    # 确保输入是 float32
    latent_img = img_blurred.astype(np.float32)
    kernel = init_kernel.astype(np.float32)
    eps = 1e-8 

    for i in range(max_iterations):
        # --- Update Image ---
        est_blur = fftconvolve(latent_img, kernel, mode='same')
        est_blur[est_blur < eps] = eps 
        relative_blur = img_blurred / est_blur
        kernel_flip = np.flip(kernel)
        error_backprop = fftconvolve(relative_blur, kernel_flip, mode='same')
        latent_img = latent_img * error_backprop
        
        # --- Update Kernel ---
        est_blur = fftconvolve(latent_img, kernel, mode='same')
        est_blur[est_blur < eps] = eps
        relative_blur = img_blurred / est_blur
        latent_flip = np.flip(latent_img)
        
        # 为了简化和稳健，这里使用 fftconvolve full 模式并截取中心
        update_factor_full = fftconvolve(relative_blur, latent_flip, mode='same')
        
        # 截取与 kernel 大小对应的中心部分
        cy, cx = update_factor_full.shape[0]//2, update_factor_full.shape[1]//2
        ky, kx = kernel.shape
        k_update = update_factor_full[cy - ky//2 : cy + ky//2 + (ky%2), 
                                      cx - kx//2 : cx + kx//2 + (kx%2)]
        
        if k_update.shape != kernel.shape:
             k_update = np.ones_like(kernel)

        kernel = kernel * k_update
        
        # 约束: 非负 + 归一化
        kernel[kernel < 0] = 0
        k_sum = np.sum(kernel)
        if k_sum > 0:
            kernel /= k_sum
            
    return kernel

def wiener_filter_deconvolution(img_channel, kernel, K):
    """
    对单通道图像应用维纳滤波
    img_channel: 单通道 float 图像 [0, 1]
    """
    dummy_img = img_channel.astype(np.float32)
    Y = np.fft.fft2(dummy_img)
    
    # Pad kernel to image size
    kernel_padded = np.zeros_like(img_channel, dtype=np.float32)
    kh, kw = kernel.shape
    # 将核放在左上角以处理相位
    kernel_padded[:kh, :kw] = kernel
    
    H = np.fft.fft2(kernel_padded)
    H_conj = np.conj(H)
    H_mag_sq = np.abs(H) ** 2
    
    # 维纳公式
    Wiener_G = H_conj / (H_mag_sq + K)
    Restored_Freq = Y * Wiener_G
    restored_img = np.fft.ifft2(Restored_Freq)
    
    # 取实部并截断到合理范围
    restored_img = np.abs(restored_img)
    return np.clip(restored_img, 0, 1)

# ==========================================
# 2. 批处理主程序 (核心修改部分)
# ==========================================

def batch_process_images():
    # 配置路径
    input_dir = 'input'
    output_dir = 'output'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出文件夹: {output_dir}")

    supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(supported_extensions)]
    
    if not files:
        print(f"在 '{input_dir}' 中未找到图片文件。")
        return

    print(f"找到 {len(files)} 张图片，开始处理 (彩色模式)...\n")

    # --- 参数设置 (根据需要调整) ---
    INITIAL_K_SIZE = 15  # 估计核的大小
    NSR_K = 0.03         # 维纳滤波信噪比参数 (建议 0.01 - 0.05)
    ITERATIONS = 50      # 盲核估计迭代次数

    for idx, filename in enumerate(files):
        img_path = os.path.join(input_dir, filename)
        save_path = os.path.join(output_dir, filename)
        
        print(f"[{idx+1}/{len(files)}] 正在处理: {filename} ...", end="\r")

        try:
            # 1. 读取图片并统一转换为 float [0.0, 1.0] 格式
            img_rgb_uint8 = io.imread(img_path)
            img_float = img_as_float(img_rgb_uint8)

            # 2. 准备用于核估计的图像
            # 如果是彩色图，转换为灰度图来估计核 (物理上模糊在各通道是一致的)
            if img_float.ndim == 3:
                img_gray_for_kernel = color.rgb2gray(img_float)
            else:
                # 如果原图就是灰度图
                img_gray_for_kernel = img_float

            # 3. 初始化核
            initial_kernel = np.ones((INITIAL_K_SIZE, INITIAL_K_SIZE))
            initial_kernel /= initial_kernel.sum()

            # 4. 执行盲核估计 (Step 1: 仅使用灰度信息)
            k_hat = estimate_kernel_blind_lr(img_gray_for_kernel, initial_kernel, max_iterations=ITERATIONS)

            # 5. 对各通道执行维纳滤波 (Step 2-4)
            if img_float.ndim == 3:
                # --- 彩色图像处理 ---
                # 创建一个空的数组来存放恢复后的彩色结果
                restored_float = np.zeros_like(img_float)
                # 遍历 R, G, B 三个通道分别处理
                for i in range(3):
                    # 提取单通道
                    channel_input = img_float[:, :, i]
                    # 应用维纳滤波
                    channel_output = wiener_filter_deconvolution(channel_input, k_hat, NSR_K)
                    # 放回结果数组
                    restored_float[:, :, i] = channel_output
            else:
                # --- 灰度图像处理 ---
                restored_float = wiener_filter_deconvolution(img_float, k_hat, NSR_K)

            # 6. 保存结果
            # 将 float [0,1] 转换回 uint8 [0,255]
            restored_uint8 = img_as_ubyte(restored_float)
            
            # 使用 cv2 保存前需要注意颜色空间
            # skimage 读取的是 RGB，cv2 保存需要 BGR
            if restored_uint8.ndim == 3:
                img_to_save = cv2.cvtColor(restored_uint8, cv2.COLOR_RGB2BGR)
            else:
                img_to_save = restored_uint8
                
            cv2.imwrite(save_path, img_to_save)

        except Exception as e:
            print(f"\n❌ 处理 {filename} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n\n--- 处理完成！所有彩色结果已保存至 '{output_dir}' 文件夹 ---")

if __name__ == "__main__":
    batch_process_images()
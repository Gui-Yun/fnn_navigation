# %% fnn基础使用的演示例子
# -*- coding: utf-8 -*-
"""
FNN Development Example - 最小使用示例
展示如何使用FNN模型进行神经活动预测
桂沄 2025-10-21
"""
# %% 导入需要的库
import os
from unittest import result
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fnn import microns

# %% 函数定义
# ======== 下载模型数据 ========
def download_model_data(data_dir=None):
    """下载预训练模型数据"""
    if data_dir is None:
        data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)
    # 检查数据是否已经下载过
    if os.path.exists(os.path.join(data_dir, "params_core.pt")):
        return True
    try:
        microns.download_data(directory=data_dir)
        return True
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        return None

# ======== 加载模型 ========
def load_model(session=8, scan_idx=5, data_dir="./data"):
    """加载预训练模型"""
    try:
        model, ids = microns.scan(
            session=session,
            scan_idx=scan_idx,
            directory=data_dir
        )
        return model, ids
    except Exception as e:
        print(f"[ERROR] 模型加载失败: {e}")
        return None, None

# ======== 创建测试刺激 ========
def create_test_stimulus():
    """创建测试刺激"""
    print("创建测试刺激...")
    
    # 创建3秒视频：1秒黑屏 + 1秒灰屏 + 1秒白屏
    frames = np.concatenate([
        np.full(shape=[30, 144, 256], dtype="uint8", fill_value=0),   # 1秒黑屏
        np.full(shape=[30, 144, 256], dtype="uint8", fill_value=128), # 1秒灰屏  
        np.full(shape=[30, 144, 256], dtype="uint8", fill_value=255), # 1秒白屏
    ])
    return frames

# ======== 预测神经响应 ========
def predict_neural_response(model, frames):
    """预测神经响应"""
    try:
        model.eval()  # 设置为评估模式
        responses = model.predict(stimuli=frames)
        return responses
    except Exception as e:
        print(f"[ERROR] 预测失败: {e}")
        return None
# %% 可视化函数
def visualize_results(frames, responses, save_path=None):
    """可视化结果"""    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 显示刺激帧 - 修复显示问题
    axes[0, 0].imshow(frames[0], cmap='gray', vmin=0, vmax=255)
    axes[0, 0].set_title('Frame 0 (Black)')
    axes[0, 0].axis('off')
    print(f"Frame 0 values: min={frames[0].min()}, max={frames[0].max()}")
    
    axes[0, 1].imshow(frames[30], cmap='gray', vmin=0, vmax=255)
    axes[0, 1].set_title('Frame 30 (Gray)')
    axes[0, 1].axis('off')
    print(f"Frame 30 values: min={frames[30].min()}, max={frames[30].max()}")
    
    axes[0, 2].imshow(frames[60], cmap='gray', vmin=0, vmax=255)
    axes[0, 2].set_title('Frame 60 (White)')
    axes[0, 2].axis('off')
    print(f"Frame 60 values: min={frames[60].min()}, max={frames[60].max()}")
    
    # 显示神经响应
    axes[1, 0].plot(responses[:, :10])  # 显示前10个神经元的响应
    axes[1, 0].set_title('Neural Responses (first 10 neurons)')
    axes[1, 0].set_xlabel('Time (frames)')
    axes[1, 0].set_ylabel('Response')
    
    # 显示响应统计
    axes[1, 1].hist(responses.flatten(), bins=50, alpha=0.7)
    axes[1, 1].set_title('Response Distribution')
    axes[1, 1].set_xlabel('Response Value')
    axes[1, 1].set_ylabel('Count')
    
    # 显示平均响应随时间变化
    mean_response = responses.mean(axis=1)
    axes[1, 2].plot(mean_response)
    axes[1, 2].set_title('Mean Response Over Time')
    axes[1, 2].set_xlabel('Time (frames)')
    axes[1, 2].set_ylabel('Mean Response')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] 可视化结果已保存到: {save_path}")
    else:
        plt.show()         
    return True
# %% ========== 主函数 ================
if __name__ == "__main__":
    print("=" * 60)
    print("FNN 开发示例 - 神经活动预测")
    print("=" * 60)
    # =================================================================
    data_dir = "C:/Users/76629/OneDrive/brain/dreamer/fnn_navigation/fnn/data"
    result_dir = "C:/Users/76629/OneDrive/brain/dreamer/fnn_navigation/results" 
    # %%  下载模型数据
    download_model_data(data_dir=data_dir)
    # %% 加载模型
    model, ids = load_model(session=8, scan_idx=5, data_dir=data_dir)
    # %% 创建测试刺激
    frames = create_test_stimulus()
    # %% 预测神经响应
    responses = predict_neural_response(model, frames)
    # %% 可视化结果
    visualize_results(frames, responses, save_path=result_dir + "/demo_response.png")
# %% 测试

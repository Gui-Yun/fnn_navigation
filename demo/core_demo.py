# %%  -*- coding: utf-8 -*-
"""
core_demo.py
提取并测试 FNN 模型的 core（不包含 readout），用于编码特征导出。
桂沄 2025-10-21（重构版）
"""
# %% 导入需要的库
import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fnn_demo import create_test_stimulus, download_model_data, load_model
from fnn.model.networks import Visual

# %% 定义只包含 core 的编码器
class FnnCoreEncoder(nn.Module):
    """只保留 perspective / modulation / core 的编码器。"""

    def __init__(self, visual_model: Visual, default_periphery: str = "dark") -> None:
        super().__init__()
        # 输入Viusal类型
        if not isinstance(visual_model, Visual):
            raise TypeError("visual_model 必须是 fnn.model.networks.Visual 实例。")
        device = visual_model.device or torch.device("cpu")

        self.streams = visual_model.streams
        self.default_periphery = default_periphery

        # 共享原模型的子模块，从而复用预训练权重。
        self.core = visual_model.core
        self.perspective = visual_model.perspective
        self.modulation = visual_model.modulation

        self.register_buffer(
            "default_perspective",
            torch.tensor(
                visual_model.default_perspective,
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0),
        )
        self.register_buffer(
            "default_modulation",
            torch.tensor(
                visual_model.default_modulation,
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0),
        )

    @property
    def device(self) -> torch.device:
        param = next(self.parameters(), None)
        if param is None:
            return torch.device("cpu")
        return param.device

    def to_tensor(
        self,
        stimulus: np.ndarray,
        perspective: Optional[np.ndarray] = None,
        modulation: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        if not isinstance(stimulus, np.ndarray):
            raise TypeError("stimulus 需要是 numpy.ndarray。")
        if stimulus.dtype != np.uint8:
            raise TypeError("stimulus dtype 必须是 uint8。")

        squeeze = False
        frames = stimulus.astype(np.float32) / 255.0

        if frames.ndim == 2:  # [H, W]
            frames = frames[None, None]
            squeeze = True
        elif frames.ndim == 3:
            if frames.shape[-1] <= 4:  # [H, W, C]
                frames = np.einsum("H W C -> C H W", frames)[None]
                squeeze = True
            else:  # [N, H, W]
                frames = frames[:, None]
                squeeze = frames.shape[0] == 1
        elif frames.ndim == 4:
            if frames.shape[-1] <= 4:  # [N, H, W, C]
                frames = np.einsum("N H W C -> N C H W", frames)
            squeeze = frames.shape[0] == 1
        else:
            raise ValueError(f"不支持的 stimulus 维度: {frames.shape}")

        batch = frames.shape[0]
        device = self.device
        stimulus_tensor = torch.tensor(frames, dtype=torch.float32, device=device)
        perspective_tensor = self._condition_tensor(
            perspective, self.default_perspective, batch, device
        )
        modulation_tensor = self._condition_tensor(
            modulation, self.default_modulation, batch, device
        )

        return stimulus_tensor, perspective_tensor, modulation_tensor, squeeze

    @staticmethod
    def _as_tensor(
        value: Optional[np.ndarray], device: torch.device
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=torch.float32)
        array = np.asarray(value, dtype=np.float32)
        return torch.tensor(array, dtype=torch.float32, device=device)

    def _condition_tensor(
        self,
        value: Optional[np.ndarray],
        default: torch.Tensor,
        batch: int,
        device: torch.device,
    ) -> torch.Tensor:
        tensor = self._as_tensor(value, device)
        if tensor is None:
            tensor = default
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        return tensor.expand(batch, -1)

    def forward(
        self,
        stimulus,
        perspective: Optional[np.ndarray] = None,
        modulation: Optional[np.ndarray] = None,
        stream: Optional[int] = None,
        periphery: Optional[str] = None,
    ):
        squeeze = False

        if isinstance(stimulus, np.ndarray):
            stimulus, perspective, modulation, squeeze = self.to_tensor(
                stimulus, perspective, modulation
            )
        elif isinstance(stimulus, torch.Tensor):
            if stimulus.ndim != 4:
                raise ValueError("tensor stimulus 必须是 [N, C, H, W] 形状。")
            if stimulus.dtype != torch.float32:
                stimulus = stimulus.float()
            squeeze = stimulus.shape[0] == 1
            device = stimulus.device
            perspective = self._condition_tensor(
                perspective, self.default_perspective, stimulus.shape[0], device
            )
            modulation = self._condition_tensor(
                modulation, self.default_modulation, stimulus.shape[0], device
            )
        else:
            raise TypeError("stimulus 需要是 numpy.ndarray 或 torch.Tensor。")

        periphery = periphery or self.default_periphery
        if periphery == "dark":
            perspective_map = self.perspective(
                stimulus=stimulus,
                perspective=perspective,
                pad_mode="zeros",
            )
        elif periphery == "extend":
            perspective_map = self.perspective(
                stimulus=stimulus,
                perspective=perspective,
                pad_mode="replicate",
            )
        else:
            raise ValueError(f"未知的 periphery 选项: {periphery}")

        if stream is None:
            perspective_map = perspective_map.repeat(1, self.streams, 1, 1)
            modulation = modulation.repeat(1, self.streams)

        modulation_state = self.modulation(
            modulation=modulation,
            stream=stream,
        )

        features = self.core(
            perspective=perspective_map,
            modulation=modulation_state,
            stream=stream,
        )

        if squeeze:
            features = features.squeeze(0)
        return features

# %% 函数定义
# ========== 从fnn模型中构建 core encoder ==========
def build_core_encoder(model: Visual) -> FnnCoreEncoder:
    model.eval()
    encoder = FnnCoreEncoder(model)
    encoder.eval()
    return encoder

# ========== 保存 core encoder 权重 ==========
def save_core_encoder(encoder: FnnCoreEncoder, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(encoder.state_dict(), path)

# ========== 测试 encoder 前向传播 ==========
def smoke_test_encoder(encoder: FnnCoreEncoder, frames: np.ndarray) -> torch.Tensor:
    encoder.eval()
    with torch.no_grad():
        features = encoder(frames)
    print("[OK] Encoder 前向传播成功")
    if isinstance(features, torch.Tensor):
        feat = features
    else:
        feat = torch.tensor(features)
    print(f"    - 输出类型: {type(features)}")
    print(f"    - 输出形状: {tuple(feat.shape)}")
    print(f"    - 数值范围: [{feat.min().item():.4f}, {feat.max().item():.4f}]")
    return features

# %% 主程序
if __name__ == "__main__":
    print("=" * 60)
    print("core_demo.py - 提取模型 core 并导出编码特征")
    print("=" * 60)
    # %% 路径设置
    data_dir = os.path.join(
        "C:/Users/76629/OneDrive/brain/dreamer/fnn_navigation", "fnn", "data"
    )
    result_dir = os.path.join(
        "C:/Users/76629/OneDrive/brain/dreamer/fnn_navigation", "results"
    )
    model_path = os.path.join(
        "C:/Users/76629/OneDrive/brain/dreamer/fnn_navigation",
        "models",
        "fnn_core_encoder.pth",
    )
    # %% 前置使用
    download_model_data(data_dir=data_dir)
    model, ids = load_model(session=8, scan_idx=5, data_dir=data_dir)
    # %% 构造 core encoder
    encoder = build_core_encoder(model)
    print(encoder.core)
    # %% 测试
    frames = create_test_stimulus()
    features = smoke_test_encoder(encoder, frames)
    print(features.shape) # 查看输出特征形状
    # %% 保存权重
    save_core_encoder(encoder, model_path)




"""
小波变换工具模块（使用 straight-through estimator 保持梯度）
"""
import torch
import torch.nn as nn
import pywt
import numpy as np
from typing import List


class WaveletDecomposeFunction(torch.autograd.Function):
    """
    自定义反向传播函数：前向使用精确小波，反向直接传递梯度
    """
    @staticmethod
    def forward(ctx, x, wavelet, level, mode):
        """
        前向：使用 PyWavelets 进行精确分解
        """
        B, L, C = x.shape
        device = x.device
        dtype = x.dtype
        
        # 转换为 NumPy
        x_np = x.detach().cpu().numpy()
        
        # 存储所有频带
        all_bands = [[] for _ in range(level + 1)]
        
        # 逐样本、逐通道分解
        for b in range(B):
            for c in range(C):
                signal = x_np[b, :, c]
                
                # 小波分解
                coeffs = pywt.wavedec(signal, wavelet, level=level, mode=mode)
                
                for i, coeff in enumerate(coeffs):
                    all_bands[i].append(coeff)
        
        # 转换回 PyTorch
        bands = []
        for band_coeffs in all_bands:
            band_array = np.array(band_coeffs).reshape(B, C, -1)
            band_tensor = torch.from_numpy(
                band_array.transpose(0, 2, 1)
            ).to(dtype).to(device)
            bands.append(band_tensor)
        
        # 保存形状信息用于反向传播
        ctx.save_for_backward(*bands)
        ctx.input_shape = x.shape
        ctx.band_shapes = [b.shape for b in bands]
        
        return tuple(bands)
    
    @staticmethod
    def backward(ctx, *grad_bands):
        """
        反向：使用插值将梯度上采样回原始尺寸
        """
        input_shape = ctx.input_shape
        B, L, C = input_shape
        device = grad_bands[0].device
        dtype = grad_bands[0].dtype
        
        # 初始化梯度
        grad_x = torch.zeros(B, L, C, device=device, dtype=dtype)
        
        # 将所有频带的梯度上采样并累加
        for i, grad_band in enumerate(grad_bands):
            if grad_band is None:
                continue
            
            # 上采样到原始长度
            grad_upsampled = torch.nn.functional.interpolate(
                grad_band.permute(0, 2, 1),  # (B, C, L_band)
                size=L,
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)  # (B, L, C)
            
            grad_x += grad_upsampled
        
        return grad_x, None, None, None


class WaveletReconstructFunction(torch.autograd.Function):
    """
    自定义重构函数：前向使用精确小波，反向分发梯度
    """
    @staticmethod
    def forward(ctx, *bands_and_args):
        """
        前向：使用 PyWavelets 进行精确重构
        """
        # 解析参数
        *bands, wavelet, level, mode, target_length = bands_and_args
        
        B = bands[0].shape[0]
        C = bands[0].shape[2]
        device = bands[0].device
        dtype = bands[0].dtype
        
        # 转换为 NumPy
        bands_np = [band.detach().cpu().numpy() for band in bands]
        
        # 逐样本、逐通道重构
        x_recon_list = []
        for b in range(B):
            for c in range(C):
                coeffs = [band_np[b, :, c] for band_np in bands_np]
                signal_recon = pywt.waverec(coeffs, wavelet, mode=mode)
                
                # 处理长度
                if len(signal_recon) > target_length:
                    signal_recon = signal_recon[:target_length]
                elif len(signal_recon) < target_length:
                    signal_recon = np.pad(
                        signal_recon,
                        (0, target_length - len(signal_recon)),
                        mode='edge'
                    )
                
                x_recon_list.append(signal_recon)
        
        # 重塑为 (B, L, C)
        x_recon = np.array(x_recon_list).reshape(B, C, target_length)
        x_recon = torch.from_numpy(x_recon.transpose(0, 2, 1)).to(dtype).to(device)
        
        # 保存信息用于反向传播
        ctx.save_for_backward(*bands)
        ctx.band_shapes = [b.shape for b in bands]
        
        return x_recon
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        反向：将梯度分发到各个频带
        """
        bands = ctx.saved_tensors
        band_shapes = ctx.band_shapes
        
        # 为每个频带下采样梯度
        grad_bands = []
        for i, (band, shape) in enumerate(zip(bands, band_shapes)):
            _, L_band, _ = shape
            
            # 下采样梯度
            grad_band = torch.nn.functional.interpolate(
                grad_output.permute(0, 2, 1),  # (B, C, L)
                size=L_band,
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)  # (B, L_band, C)
            
            grad_bands.append(grad_band)
        
        # 返回梯度（加上额外参数的 None）
        return (*grad_bands, None, None, None, None)


class WaveletTransform:
    """
    小波变换包装类（使用自定义梯度保持可微性）
    """
    def __init__(self, wavelet='db4', level=3, mode='periodization'):
        self.wavelet = wavelet
        self.level = level
        self.mode = mode
        
        if wavelet not in pywt.wavelist():
            raise ValueError(f"Wavelet '{wavelet}' not supported.")
    
    def decompose(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        分解（使用自定义函数保持梯度）
        """
        bands = WaveletDecomposeFunction.apply(x, self.wavelet, self.level, self.mode)
        return list(bands)
    
    def reconstruct(self, bands: List[torch.Tensor], target_length: int) -> torch.Tensor:
        """
        重构（使用自定义函数保持梯度）
        """
        return WaveletReconstructFunction.apply(
            *bands, self.wavelet, self.level, self.mode, target_length
        )
    
    def sanity_check(self, x: torch.Tensor, verbose=True) -> float:
        """验证分解-重构"""
        bands = self.decompose(x)
        x_recon = self.reconstruct(bands, x.shape[1])
        
        mse = torch.mean((x - x_recon) ** 2).item()
        
        if verbose:
            print(f"[Wavelet Sanity Check]")
            print(f"  Wavelet: {self.wavelet}, Level: {self.level}")
            print(f"  Input shape: {x.shape}")
            print(f"  Num bands: {len(bands)}")
            print(f"  Band shapes: {[b.shape for b in bands]}")
            print(f"  Reconstruction MSE: {mse:.2e}")
            
            if mse > 1e-4:
                print(f"  ⚠️  WARNING: High reconstruction error!")
            else:
                print(f"  ✅  Reconstruction quality: Good")
        
        return mse


def get_band_statistics(bands: List[torch.Tensor]) -> dict:
    """分析频带统计"""
    stats = {}
    band_names = ['Approximation'] + [f'Detail_L{i}' for i in range(len(bands)-1, 0, -1)]
    
    for i, (band, name) in enumerate(zip(bands, band_names)):
        stats[name] = {
            'shape': band.shape,
            'mean': band.mean().item(),
            'std': band.std().item(),
            'energy': (band ** 2).sum().item(),
            'sparsity': (band.abs() < 0.01).float().mean().item()
        }
    
    return stats
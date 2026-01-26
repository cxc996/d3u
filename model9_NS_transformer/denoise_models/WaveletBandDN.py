"""
基于小波频带分解的去噪网络
方案1强化版：添加数值稳定措施
"""
import torch
import torch.nn as nn
from typing import Optional
import math
import sys
from pathlib import Path
from .wavelet_utils import WaveletTransform


class SinusoidalPositionEmbeddings(nn.Module):
    """时间步的正弦位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class SimpleBandDenoiser(nn.Module):
    """单个频带的去噪模块（数值稳定版）"""
    def __init__(
        self,
        c_in: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        band_name: str = "band"
    ):
        super().__init__()
        self.band_name = band_name
        self.c_in = c_in
        self.d_model = d_model
        self.seq_len = seq_len
        
        # 输入投影（✅ 添加小初始化）
        self.input_projection = nn.Linear(c_in, d_model)
        nn.init.xavier_uniform_(self.input_projection.weight, gain=0.01)
        
        # 位置编码（✅ 改为更小的初始化）
        self.pos_encoder = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.01)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 输出投影（✅ 添加小初始化）
        self.output_projection = nn.Linear(d_model, c_in)
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.01)
        
        # Layer norm
        self.norm = nn.LayerNorm(d_model)
        
        # ✅ 残差缩放改为 0.1（不要 1.0）
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        
    def forward(
        self, 
        x: torch.Tensor,
        timestep_emb: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, L, C = x.shape
        
        # 保存输入用于残差连接
        x_input = x
        
        # === 1. 输入投影 ===
        x = self.input_projection(x)
        
        # === 2. 添加位置编码 ===
        if L <= self.seq_len:
            pos_emb = self.pos_encoder[:, :L, :]
        else:
            pos_emb = torch.nn.functional.interpolate(
                self.pos_encoder.permute(0, 2, 1),
                size=L,
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)
        
        x = x + pos_emb
        
        # === 3. 注入时间步信息 ===
        timestep_emb = timestep_emb.unsqueeze(1).expand(-1, L, -1)
        x = x + timestep_emb
        
        # === 4. 注入条件信息 ===
        if condition is not None:
            condition = condition.unsqueeze(1).expand(-1, L, -1)
            x = x + condition
        
        # === 5. Transformer编码 ===
        x = self.norm(x)
        x = self.transformer(x)
        
        # === 6. 输出投影 ===
        x = self.output_projection(x)
        
        # === 7. 残差连接 ===
        x = x_input + x * self.residual_scale
        
        return x


class WaveletBandDN(nn.Module):
    """基于小波频带分解的去噪网络（数值稳定版）"""
    def __init__(
        self,
        c_in: int,
        context_window: int,
        target_window: int,
        wavelet: str = 'db4',
        level: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        shared_params: bool = False
    ):
        super().__init__()
        
        self.c_in = c_in
        self.context_window = context_window
        self.target_window = target_window
        self.level = level
        self.num_bands = level + 1
        self.d_model = d_model
        
        # === 1. 小波变换模块 ===
        self.wavelet_transform = WaveletTransform(
            wavelet=wavelet,
            level=level,
            mode='periodization'
        )
        
        # === 2. 时间步嵌入（✅ 添加权重初始化）===
        self.time_embedder = nn.Sequential(
            SinusoidalPositionEmbeddings(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        # ✅ 初始化时间步嵌入的权重
        for module in self.time_embedder.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.01)
        
        # === 3. 条件适配器（延迟初始化）===
        self.condition_adapter = None
        
        # === 4. 频带去噪器 ===
        band_names = ['Approximation'] + [f'Detail_L{i}' for i in range(level, 0, -1)]
        
        if shared_params:
            base_denoiser = SimpleBandDenoiser(
                c_in=c_in,
                seq_len=context_window,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=d_ff,
                dropout=dropout,
                band_name="shared"
            )
            self.band_denoisers = nn.ModuleList([base_denoiser] * self.num_bands)
            self.shared = True
        else:
            self.band_denoisers = nn.ModuleList([
                SimpleBandDenoiser(
                    c_in=c_in,
                    seq_len=context_window // (2 ** i) if i > 0 else context_window // (2 ** level),
                    d_model=d_model,
                    n_heads=max(2, n_heads // (2 ** (i // 2))),
                    n_layers=n_layers,
                    d_ff=d_ff,
                    dropout=dropout,
                    band_name=band_names[i]
                )
                for i in range(self.num_bands)
            ])
            self.shared = False
        
        # ✅ 输出缩放改为 0.1
        self.output_scale = nn.Parameter(torch.tensor(0.1))
        
        # === 5. 验证小波变换的可逆性 ===
        dummy_input = torch.randn(2, target_window, c_in)
        bands = self.wavelet_transform.decompose(dummy_input)
        reconstructed = self.wavelet_transform.reconstruct(bands, target_window)
        recon_error = torch.mean((dummy_input - reconstructed) ** 2).item()
        
        print(f"\n[WaveletBandDN - 方案1强化版] Initialized:")
        print(f"  Wavelet: {wavelet}, Level: {level}, Bands: {self.num_bands}")
        print(f"  Shared params: {shared_params}")
        print(f"  d_model: {d_model}, n_layers: {n_layers}")
        print(f"  Band names: {band_names}")
        print(f"  Wavelet reconstruction error: {recon_error:.2e}")
        print(f"  ✅ 数值稳定措施:")
        print(f"     - 权重小初始化 (gain=0.01)")
        print(f"     - 残差缩放 = 0.1")
        print(f"     - 输出缩放 = 0.1")
        print(f"     - 关键位置 clamp 保护")
        if recon_error > 1e-6:
            print(f"  ⚠️  Warning: High reconstruction error!")
        print()
    
    def _adapt_condition(self, condition: torch.Tensor) -> torch.Tensor:
        """将条件投影到 (B, d_model) 格式"""
        if condition.dim() == 4:
            B, C_cond, L_cond, D_cond = condition.shape
            
            if self.condition_adapter is None:
                self.condition_adapter = nn.Sequential(
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(start_dim=1),
                    nn.Linear(C_cond, self.d_model * 2),
                    nn.LayerNorm(self.d_model * 2),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(self.d_model * 2, self.d_model),
                    nn.Tanh()
                ).to(condition.device)
                
                # ✅ 初始化条件适配器权重
                for module in self.condition_adapter.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight, gain=0.01)
                
                print(f"[WaveletBandDN] Initialized condition adapter: "
                      f"({C_cond}, {L_cond}, {D_cond}) -> {self.d_model}")
            
            condition = self.condition_adapter(condition)
        
        elif condition.dim() == 3:
            condition = condition.mean(dim=1)
            
            if condition.shape[-1] != self.d_model:
                D_in = condition.shape[-1]
                if not hasattr(self, f'_proj_3d_{D_in}'):
                    proj = nn.Linear(D_in, self.d_model).to(condition.device)
                    nn.init.xavier_uniform_(proj.weight, gain=0.01)
                    setattr(self, f'_proj_3d_{D_in}', proj)
                condition = getattr(self, f'_proj_3d_{D_in}')(condition)
        
        elif condition.dim() == 2:
            if condition.shape[-1] != self.d_model:
                D_in = condition.shape[-1]
                if not hasattr(self, f'_proj_2d_{D_in}'):
                    proj = nn.Linear(D_in, self.d_model).to(condition.device)
                    nn.init.xavier_uniform_(proj.weight, gain=0.01)
                    setattr(self, f'_proj_2d_{D_in}', proj)
                condition = getattr(self, f'_proj_2d_{D_in}')(condition)
        
        else:
            raise ValueError(f"Unsupported condition shape: {condition.shape}")
        
        return condition
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, L, C = x.shape
        
        # ✅ 输入保护
        x = torch.clamp(x, -50, 50)
        
        # === 1. 时间步嵌入 ===
        t_emb = self.time_embedder(timesteps.float())
        # ✅ 时间步保护
        t_emb = torch.clamp(t_emb, -10, 10)
        
        # === 2. 条件适配 ===
        band_condition = None
        if condition is not None:
            band_condition = self._adapt_condition(condition)
            # ✅ 条件保护
            band_condition = torch.clamp(band_condition, -10, 10)
        
        # === 3. 小波分解 ===
        bands = self.wavelet_transform.decompose(x)
        
        # ✅ 频带保护（关键！防止小波分解产生异常值）
        bands = [torch.clamp(band, -50, 50) for band in bands]
        
        # === 4. 逐频带去噪 ===
        denoised_bands = []
        for i, band in enumerate(bands):
            if self.shared:
                denoised = self.band_denoisers[0](band, t_emb, band_condition)
            else:
                denoised = self.band_denoisers[i](band, t_emb, band_condition)
            
            # ✅ 去噪结果保护
            denoised = torch.clamp(denoised, -50, 50)
            denoised_bands.append(denoised)
        
        # === 5. 小波重构 ===
        predicted_noise = self.wavelet_transform.reconstruct(denoised_bands, L)
        
        # ✅ 重构后保护
        predicted_noise = torch.clamp(predicted_noise, -50, 50)
        
        # ✅ 输出缩放
        predicted_noise = predicted_noise * self.output_scale
        
        # ✅ 安全检查
        if torch.isnan(predicted_noise).any() or torch.isinf(predicted_noise).any():
            print("⚠️ Warning: NaN/Inf detected, returning zeros")
            return torch.zeros_like(x)
        
        return predicted_noise
    
    def get_band_info(self, x: torch.Tensor) -> dict:
        from .wavelet_utils import get_band_statistics
        
        bands = self.wavelet_transform.decompose(x)
        stats = get_band_statistics(bands)
        
        x_recon = self.wavelet_transform.reconstruct(bands, x.shape[1])
        recon_mse = torch.mean((x - x_recon) ** 2).item()
        stats['reconstruction_mse'] = recon_mse
        
        return stats


if __name__ == "__main__":
    print("Testing WaveletBandDN - 方案1强化版...")
    
    model = WaveletBandDN(
        c_in=7,
        context_window=96,
        target_window=96,
        wavelet='db4',
        level=2,
        d_model=64,
        n_layers=2,
        shared_params=False
    )
    
    x = torch.randn(2, 96, 7)
    timesteps = torch.randint(0, 1000, (2,))
    condition = torch.randn(2, 7, 12, 512)
    
    output = model(x, timesteps, condition)
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"Output mean: {output.mean():.6f}")
    print(f"Output std: {output.std():.6f}")
    
    # 检查是否有异常值
    if torch.isnan(output).any():
        print("❌ 发现 NaN!")
    elif torch.isinf(output).any():
        print("❌ 发现 Inf!")
    else:
        print("✅ 方案1强化版测试通过!")
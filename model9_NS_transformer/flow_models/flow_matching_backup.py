import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ConditionalFlowMatching(nn.Module):
    """
    改进的条件流匹配模型 - 支持概率预测
    改进点：
    1. 温和的噪声调度（平方根衰减）
    2. 简化的线性插值（移除 sigmoid）
    3. 【提升】更大的噪声范围支持概率预测 (sigma_min=0.02, sigma_max=1.0)
    4. 【新增】多样本采样 (sample_multiple) 用于生成预测分布
    5. 【新增】可选的 CRPS loss 用于训练优化
    """
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        
        # 速度预测网络
        if configs.denoise_model == 'PatchDN':
            from model9_NS_transformer.denoise_models.PatchDN import PatchDN
            self.velocity_net = PatchDN(configs)
        elif configs.denoise_model == 'CNN':
            from model9_NS_transformer.denoise_models.CNN import CNN
            self.velocity_net = CNN(configs)
        elif configs.denoise_model == 'MLP':
            from model9_NS_transformer.denoise_models.MLP import MLP
            self.velocity_net = MLP(configs)
        else:
            raise ValueError(f"Unsupported denoise_model: {configs.denoise_model}")
        
        # 噪声调度参数 - 平衡概率预测和数值稳定性
        self.sigma_min = getattr(configs, 'fm_sigma_min', 0.02)  # 从0.001提高到0.02
        self.sigma_max = getattr(configs, 'fm_sigma_max', 0.5)   # 从1.0降低到0.5以提高稳定性
        
        # 重建损失权重
        self.recon_weight = getattr(configs, 'fm_recon_weight', 0.01)
        
        # ODE参数
        self.ode_steps = getattr(configs, 'fm_ode_steps', 50)
        
        # 采样噪声控制
        self.add_noise = getattr(configs, 'fm_add_noise', True)
        self.init_noise_scale = getattr(configs, 'fm_init_noise_scale', 0.1)
        self.step_noise_scale = getattr(configs, 'fm_step_noise_scale', 0.5)
        
        # 概率预测参数
        self.num_samples = getattr(configs, 'fm_num_samples', 50)  # 概率预测时的采样数量
        self.compute_crps = getattr(configs, 'fm_compute_crps', False)  # 是否计算CRPS loss
        self.crps_weight = getattr(configs, 'fm_crps_weight', 0.1)  # CRPS loss权重
        
        # SDE参数（参考TimeFlow实现）
        self.use_sde = getattr(configs, 'fm_use_sde', False)  # 是否使用SDE而非ODE
        self.sde_noise = getattr(configs, 'fm_sde_noise', 0.1)  # SDE扩散噪声强度（TimeFlow默认值）
        
        print(f'[ConditionalFlowMatching] Configuration:')
        print(f'  - Sigma range: [{self.sigma_min:.4f}, {self.sigma_max:.4f}]')
        print(f'  - Reconstruction weight: {self.recon_weight}')
        print(f'  - ODE steps: {self.ode_steps}')
        print(f'  - Num samples (probabilistic): {self.num_samples}')
        print(f'  - Compute CRPS loss: {self.compute_crps}')
        print(f'  - Use SDE: {self.use_sde} (noise strength={self.sde_noise})')
    
    def get_sigma(self, t):
        """平方根噪声调度"""
        alpha = (1 - t) ** 2
        return self.sigma_min + (self.sigma_max - self.sigma_min) * alpha
    
    def compute_conditional_flow(self, x0, x1, t):
        """计算条件流"""
        t_expanded = t.view(-1, 1, 1)
        
        # 时间依赖的噪声
        sigma_t = self.get_sigma(t)
        sigma_t_expanded = sigma_t.view(-1, 1, 1)
        
        # 线性插值路径
        mu_t = (1 - t_expanded) * x0 + t_expanded * x1
        
        # 添加噪声
        noise = torch.randn_like(x0)
        x_t = mu_t + sigma_t_expanded * noise
        
        # 简单线性速度
        base_velocity = x1 - x0
        time_scale = torch.clamp(1.0 - 0.5 * sigma_t_expanded, min=0.5)
        target_velocity = base_velocity / time_scale
        
        return x_t, target_velocity, sigma_t
    
    def _compute_crps_loss(self, samples, target):
        """
        计算 CRPS loss (简化版本，用于训练)
        samples: [n_samples, B, T, D]
        target: [B, T, D]
        """
        n_samples = samples.shape[0]
        
        # 展平
        samples_flat = samples.reshape(n_samples, -1)  # [n_samples, B*T*D]
        target_flat = target.reshape(-1)  # [B*T*D]
        
        # E|X - Y|
        term1 = torch.abs(samples_flat - target_flat.unsqueeze(0)).mean(dim=0).mean()
        
        # E|X - X'|
        term2 = 0.0
        count = 0
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                term2 += torch.abs(samples_flat[i] - samples_flat[j]).mean()
                count += 1
        
        if count > 0:
            term2 = term2 / count
        
        crps = term1 - 0.5 * term2
        return crps
    
    def forward(self, x1, x0, t_batch, cond):
        """训练前向传播"""
        batch_size = x1.shape[0]
        
        # 均匀时间采样
        if t_batch is None:
            t = torch.rand(batch_size, device=x1.device)
        else:
            t = t_batch
        
        # 计算条件流
        x_t, target_velocity, sigma_t = self.compute_conditional_flow(x0, x1, t)
        
        # 预测速度
        pred_velocity = self.velocity_net(x_t, t, cond)
        
        # 数值稳定性检查
        if torch.isnan(pred_velocity).any() or torch.isinf(pred_velocity).any():
            print("[WARNING] NaN/Inf in pred_velocity, clipping...")
            pred_velocity = torch.nan_to_num(pred_velocity, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 速度损失
        velocity_loss = F.mse_loss(pred_velocity, target_velocity)
        
        # 重建损失
        sigma_t_expanded = sigma_t.view(-1, 1, 1)
        time_scale = torch.clamp(1.0 - 0.5 * sigma_t_expanded, min=0.5)
        x1_reconstructed = x0 + pred_velocity * time_scale
        reconstruction_loss = F.mse_loss(x1_reconstructed, x1)
        
        # 可选：CRPS loss (每N步计算一次以节省时间)
        crps_loss_value = 0.0
        if self.compute_crps and torch.rand(1).item() < 0.1:  # 10%概率计算
            with torch.no_grad():
                # 少量采样
                samples = self.sample_multiple(x0, cond, n_samples=10, add_noise=True)
            crps_loss_value = self._compute_crps_loss(samples, x1)
            crps_loss_tensor = crps_loss_value
        else:
            crps_loss_tensor = torch.tensor(0.0, device=x1.device)
        
        # 总损失
        total_loss = velocity_loss + self.recon_weight * reconstruction_loss
        if self.compute_crps:
            total_loss = total_loss + self.crps_weight * crps_loss_tensor
        
        loss_dict = {
            'total_loss': total_loss,
            'velocity_loss': velocity_loss.item(),
            'recon_loss': reconstruction_loss.item(),
            'crps_loss': crps_loss_value if isinstance(crps_loss_value, float) else crps_loss_value.item(),
            'avg_sigma': sigma_t.mean().item()
        }
        
        return pred_velocity, target_velocity, loss_dict
    
    @torch.no_grad()
    def sample_multiple(self, x0, cond, n_samples=None, method='euler', add_noise=True):
        """
        多次采样用于概率预测
        
        Args:
            x0: [B, T, D] - 初始状态模板
            cond: 条件信息
            n_samples: 采样次数 (None则使用self.num_samples)
            method: 采样方法 ('euler' 或 'rk4')
            add_noise: 是否添加随机噪声
        
        Returns:
            samples: [n_samples, B, T, D] - 多个采样轨迹
        """
        if n_samples is None:
            n_samples = self.num_samples
        
        all_samples = []
        
        for _ in range(n_samples):
            # 关键：每次使用不同的随机初始化（控制噪声强度）
            x0_noisy = x0.clone()
            if add_noise:
                # 使用适中的噪声：0.2-0.5倍的sigma_max（避免过大）
                noise_scale = self.sigma_min + torch.rand(1).item() * (self.sigma_max - self.sigma_min) * 0.3
                x0_noisy = x0_noisy + torch.randn_like(x0) * noise_scale
            
            # 采样时关闭额外噪声（避免噪声累积导致CRPS过大）
            if method == 'euler':
                sample, _ = self.sample_euler(x0_noisy, cond, n_steps=self.ode_steps, add_noise=False)
            elif method == 'rk4':
                sample, _ = self.sample_rk4(x0_noisy, cond, n_steps=self.ode_steps, add_noise=False)
            else:
                raise ValueError(f"Unknown method: {method}")
            
            all_samples.append(sample)
        
        # [n_samples, B, T, D]
        return torch.stack(all_samples, dim=0)

    @torch.no_grad()
    def sample_euler(self, x0, cond, n_steps=None, add_noise=True):
        """Euler 采样"""
        if n_steps is None:
            n_steps = self.ode_steps
        
        x_t = x0.clone()
        time_points = torch.linspace(0, 1, n_steps + 1, device=x0.device)
        
        # 添加初始噪声
        if add_noise:
            init_noise = torch.randn_like(x0) * self.init_noise_scale
            x_t = x_t + init_noise
        
        trajectory = [x_t.cpu()]
        
        for i in range(n_steps):
            t_current = time_points[i]
            dt = time_points[i+1] - time_points[i]
            
            t_tensor = torch.ones(x_t.shape[0], device=x_t.device) * t_current
            
            # 预测速度
            velocity = self.velocity_net(x_t, t_tensor, cond)
            
            # 时间缩放
            sigma_t = self.get_sigma(t_tensor)
            time_scale = torch.clamp(1.0 - 0.5 * sigma_t.view(-1, 1, 1), min=0.5)
            
            # 更新状态
            if add_noise and i < n_steps - 1:
                noise_scale = (1 - t_current) * sigma_t.view(-1, 1, 1) * dt * self.step_noise_scale * 0.3
                step_noise = torch.randn_like(x_t) * noise_scale
                x_t = x_t + velocity * time_scale * dt + step_noise
            else:
                x_t = x_t + velocity * time_scale * dt
            
            # SDE扩散项（参考TimeFlow）
            if self.use_sde:
                diffusion = torch.ones_like(t_current) * self.sde_noise
                sde_noise = torch.randn_like(x_t) * torch.sqrt(dt)
                x_t = x_t + diffusion * sde_noise
            
            trajectory.append(x_t.cpu())
        
        return x_t, trajectory

    @torch.no_grad()
    def sample_rk4(self, x0, cond, n_steps=None, add_noise=True):
        """RK4 采样"""
        if n_steps is None:
            n_steps = self.ode_steps
        
        x_t = x0.clone()
        time_points = torch.linspace(0, 1, n_steps + 1, device=x0.device)
        
        if add_noise:
            init_noise = torch.randn_like(x0) * self.init_noise_scale
            x_t = x_t + init_noise
        
        trajectory = [x_t.cpu()]
        
        for i in range(n_steps):
            t_current = time_points[i]
            dt = time_points[i+1] - time_points[i]
            
            t_tensor = torch.ones(x_t.shape[0], device=x_t.device) * t_current
            
            # RK4 四阶段
            sigma_t = self.get_sigma(t_tensor)
            scale_t = torch.clamp(1.0 - 0.5 * sigma_t.view(-1, 1, 1), min=0.5)
            k1 = self.velocity_net(x_t, t_tensor, cond)
            
            t_mid = time_points[i] + 0.5 * dt
            t_mid_tensor = torch.ones(x_t.shape[0], device=x_t.device) * t_mid
            sigma_mid = self.get_sigma(t_mid_tensor)
            scale_mid = torch.clamp(1.0 - 0.5 * sigma_mid.view(-1, 1, 1), min=0.5)
            k2 = self.velocity_net(x_t + 0.5 * dt * scale_t * k1, t_mid_tensor, cond)
            
            k3 = self.velocity_net(x_t + 0.5 * dt * scale_mid * k2, t_mid_tensor, cond)
            
            t_next = time_points[i+1]
            t_next_tensor = torch.ones(x_t.shape[0], device=x_t.device) * t_next
            sigma_next = self.get_sigma(t_next_tensor)
            scale_next = torch.clamp(1.0 - 0.5 * sigma_next.view(-1, 1, 1), min=0.5)
            k4 = self.velocity_net(x_t + dt * scale_mid * k3, t_next_tensor, cond)
            
            avg_scale = (scale_t + 2*scale_mid + scale_next) / 4.0
            x_t_new = x_t + (dt * avg_scale / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            if add_noise and i < n_steps - 1:
                noise_scale = (1 - t_current) * sigma_t.view(-1, 1, 1) * dt * self.step_noise_scale * 0.2
                step_noise = torch.randn_like(x_t) * noise_scale
                x_t = x_t_new + step_noise
            else:
                x_t = x_t_new
            
            # SDE扩散项（参考TimeFlow）
            if self.use_sde:
                diffusion = torch.ones_like(t_current) * self.sde_noise
                sde_noise = torch.randn_like(x_t) * torch.sqrt(dt)
                x_t = x_t + diffusion * sde_noise
            
            trajectory.append(x_t.cpu())
        
        return x_t, trajectory

    def sample(self, x0, cond, n_steps=None, method='euler', add_noise=True):
        """单次采样（保持向后兼容）"""
        if method == 'euler':
            return self.sample_euler(x0, cond, n_steps, add_noise)
        elif method == 'rk4':
            return self.sample_rk4(x0, cond, n_steps, add_noise)
        else:
            raise ValueError(f"Unknown method: {method}")


class FlowMatchingWrapper(nn.Module):
    """包装器（保持接口兼容）"""
    def __init__(self, configs):
        super().__init__()
        self.flow_model = ConditionalFlowMatching(configs)
        self.args = configs
        self.num_timesteps = 1
        self.ode_steps = getattr(configs, 'fm_ode_steps', 50)
        
    def forward(self, x, t, cond):
        return self.flow_model.velocity_net(x, t, cond)
    
    def sample(self, x0, cond, n_steps=None, method='euler', add_noise=True):
        return self.flow_model.sample(x0, cond, n_steps, method, add_noise)
    
    def sample_multiple(self, x0, cond, n_samples=None, method='euler', add_noise=True):
        """多样本采样（新增）"""
        return self.flow_model.sample_multiple(x0, cond, n_samples, method, add_noise)

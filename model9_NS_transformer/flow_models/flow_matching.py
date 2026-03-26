import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ConditionalFlowMatching(nn.Module):
    """
    修复版条件流匹配模型
    关键改进：
    1. fm_sigma_min/max 真正接入 noise schedule
    2. 训练时不加 velocity 噪声（只在采样时加 SDE）
    3. 修复 t_scaled 和 variance 广播问题
    4. 训练/采样一致的时间尺度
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
        
        # ===== 核心参数：noise schedule =====
        # 使用 sigma_min/max 定义从噪声到数据的路径
        self.sigma_min = getattr(configs, 'fm_sigma_min', 0.001)
        self.sigma_max = getattr(configs, 'fm_sigma_max', 1.0)
        
        # 是否使用 sigma schedule（True=使用 sigma_min/max，False=使用固定 base_sigma）
        self.use_sigma_schedule = getattr(configs, 'fm_use_sigma_schedule', True)
        self.base_sigma = getattr(configs, 'fm_base_sigma', 1.0)  # 备用固定值
        
        # 重建损失权重（在线性路径下效果有限，建议保持较小）
        self.recon_weight = getattr(configs, 'fm_recon_weight', 0.0)
        
        # ODE 参数
        self.ode_steps = getattr(configs, 'fm_ode_steps', 50)
        
        # TimeFlow t-shifting 参数
        self.alpha = getattr(configs, 'fm_alpha', 3.0)
        self.time_scalar = getattr(configs, 'fm_time_scalar', 1000)
        
        # 概率预测参数
        self.num_samples = getattr(configs, 'fm_num_samples', 50)

        # ===== ODE 额外噪声参数（与 SDE 解耦）=====
        self.add_noise = getattr(configs, 'fm_add_noise', False)
        self.init_noise_scale = getattr(configs, 'fm_init_noise_scale', 0.0)
        self.step_noise_scale = getattr(configs, 'fm_step_noise_scale', 1.0)
        
        # ===== SDE 参数（路径级随机性）=====
        self.use_sde = getattr(configs, 'fm_use_sde', False)
        self.sde_noise = getattr(configs, 'fm_sde_noise', 0.1)
        
        print(f'[ConditionalFlowMatching - Fixed Version] Configuration:')
        print(f'  - Use sigma schedule: {self.use_sigma_schedule}')
        if self.use_sigma_schedule:
            print(f'  - Sigma min: {self.sigma_min}')
            print(f'  - Sigma max: {self.sigma_max}')
        else:
            print(f'  - Base sigma (fixed): {self.base_sigma}')
        print(f'  - Use SDE (sampling only): {self.use_sde}')
        if self.use_sde:
            print(f'  - SDE noise (sampling): {self.sde_noise}')
        print(f'  - Reconstruction weight: {self.recon_weight}')
        print(f'  - ODE steps: {self.ode_steps}')
        print(f'  - Num samples: {self.num_samples}')
        print(f'  - Add ODE noise: {self.add_noise}')
        print(f'  - Init noise scale: {self.init_noise_scale}')
        print(f'  - Step noise scale: {self.step_noise_scale}')
        print(f'  - TimeFlow alpha: {self.alpha}')
        print(f'  - Time scalar: {self.time_scalar}')
    
    def get_sigma(self, t):
        """
        计算 sigma(t) - 从 sigma_max 到 sigma_min 的指数插值
        t=0 时 sigma=sigma_max（高噪声）
        t=1 时 sigma=sigma_min（低噪声）
        """
        # 指数插值：sigma(t) = sigma_max * (sigma_min/sigma_max)^t
        return self.sigma_max * (self.sigma_min / self.sigma_max) ** t
    
    def compute_conditional_flow_schedule(self, x0, x1, t):
        """
        使用 sigma schedule 的条件流
        
        路径：x_t = (1 - sigma(t)) * x1 + sigma(t) * z
        其中 z ~ N(0, I)
        
        这样 t=0 时 x_0 ≈ z（纯噪声）
             t=1 时 x_1 ≈ x1（纯数据）
        """
        t_expanded = t.view(-1, 1, 1)
        
        # 采样噪声
        z = torch.randn_like(x1)
        
        # 计算 sigma(t)
        sigma_t = self.get_sigma(t)  # [B]
        sigma_t_expanded = sigma_t.view(-1, 1, 1)  # [B, 1, 1]
        
        # 插值路径
        x_t = (1 - sigma_t_expanded) * x1 + sigma_t_expanded * z
        
        # 计算 target velocity = dx_t/dt
        # d/dt[(1-sigma)*x1 + sigma*z] = -sigma'*x1 + sigma'*z = sigma'*(z - x1)
        # sigma' = d/dt[sigma_max * (sigma_min/sigma_max)^t]
        #        = sigma_max * (sigma_min/sigma_max)^t * log(sigma_min/sigma_max)
        #        = sigma(t) * log(sigma_min/sigma_max)
        log_ratio = math.log(self.sigma_min / self.sigma_max)
        sigma_dot = sigma_t_expanded * log_ratio  # [B, 1, 1]
        
        target_velocity = sigma_dot * (z - x1)
        
        return x_t, target_velocity, z, sigma_t
    
    def compute_conditional_flow_fixed(self, x0, x1, t):
        """
        固定 base_sigma 的简单线性路径（备用）
        
        路径：x_t = (1-t)*z0 + t*x1
        其中 z0 = x0 + base_sigma * noise
        target: v* = x1 - z0
        """
        # 采样起点
        z0 = x0 + self.base_sigma * torch.randn_like(x0)
        
        t_expanded = t.view(-1, 1, 1)
        
        # 线性插值
        x_t = (1 - t_expanded) * z0 + t_expanded * x1
        
        # 线性速度
        target_velocity = x1 - z0
        
        return x_t, target_velocity, z0, None
    
    def forward(self, x1, x0, t_batch, cond):
        """
        训练前向传播
        
        关键修复：
        1. 统一处理 t_scaled
        2. 不在训练时加 velocity 噪声
        3. 正确使用 sigma schedule
        """
        batch_size = x1.shape[0]
        
        # ===== 修复：统一计算 t 和 t_scaled =====
        if t_batch is None:
            t = torch.rand(batch_size, device=x1.device)
        else:
            t = t_batch
        t_scaled = t * self.time_scalar  # 始终计算
        
        # ===== 选择路径类型 =====
        if self.use_sigma_schedule:
            x_t, target_velocity, z, sigma_t = self.compute_conditional_flow_schedule(x0, x1, t)
            avg_sigma = sigma_t.mean().item() if sigma_t is not None else 0.0
        else:
            x_t, target_velocity, z0, _ = self.compute_conditional_flow_fixed(x0, x1, t)
            avg_sigma = self.base_sigma
        
        # ===== 预测速度（不加噪声）=====
        pred_velocity = self.velocity_net(x_t, t_scaled, cond)
        
        # ===== 主损失：velocity matching =====
        velocity_loss = F.mse_loss(pred_velocity, target_velocity)
        
        # ===== 可选：重建损失 =====
        if self.recon_weight > 0:
            t_expanded = t.view(-1, 1, 1)
            x1_reconstructed = x_t + (1 - t_expanded) * pred_velocity
            reconstruction_loss = F.mse_loss(x1_reconstructed, x1)
        else:
            reconstruction_loss = torch.tensor(0.0, device=x1.device)
        
        total_loss = velocity_loss + self.recon_weight * reconstruction_loss
        
        loss_dict = {
            'total_loss': total_loss,
            'velocity_loss': velocity_loss.item(),
            'recon_loss': reconstruction_loss.item() if self.recon_weight > 0 else 0.0,
            'crps_loss': 0.0,
            'avg_sigma': avg_sigma
        }
        
        return pred_velocity, target_velocity, loss_dict
    
    @torch.no_grad()
    def sample_multiple(self, x0, cond, n_samples=None, method='euler', add_noise=None):
        """
        多次采样用于概率预测
        多样性来源：每次重新采样不同的起点 z0
        """
        if n_samples is None:
            n_samples = self.num_samples
        
        if add_noise is None:
            add_noise = self.add_noise
        
        all_samples = []
        for _ in range(n_samples):
            # ===== 每次采样不同的起点 =====
            if self.use_sigma_schedule:
                # sigma schedule 模式：从 N(0, sigma_max^2) 开始
                z0 = self.sigma_max * torch.randn_like(x0)
                # 因为 x_t = (1-sigma)*x1 + sigma*z，t=0 时 sigma=sigma_max
                # 所以 x_0 = (1-sigma_max)*x1 + sigma_max*z ≈ sigma_max*z (当 sigma_max≈1)
            else:
                # 固定 sigma 模式
                z0 = x0 + self.base_sigma * torch.randn_like(x0)

            # ODE 额外初始噪声（与 SDE 独立）
            if add_noise and self.init_noise_scale > 0:
                z0 = z0 + torch.randn_like(z0) * self.init_noise_scale
            
            if method == 'euler':
                sample, _ = self._sample_euler_internal(z0, cond, add_noise=add_noise)
            elif method == 'rk4':
                sample, _ = self._sample_rk4_internal(z0, cond, add_noise=add_noise)
            else:
                raise ValueError(f"Unknown method: {method}")
            all_samples.append(sample)
        
        return torch.stack(all_samples, dim=0)
    
    @torch.no_grad()
    def _sample_euler_internal(self, z0, cond, add_noise=False):
        """内部 Euler 采样（从给定起点 z0 开始）"""
        n_steps = self.ode_steps
        x_t = z0
        
        # TimeFlow t-shifting
        timesteps = torch.linspace(0, 1, n_steps + 1, device=z0.device)
        t_shifted = 1 - (self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)  # 从 t≈0 到 t=1
        
        trajectory = [x_t.cpu()]
        
        for i in range(len(t_shifted) - 1):
            t_curr = t_shifted[i]
            t_next = t_shifted[i + 1]
            dt = t_next - t_curr
            
            t_tensor = torch.full((x_t.shape[0],), t_curr.item() * self.time_scalar, device=x_t.device)
            
            velocity = self.velocity_net(x_t, t_tensor, cond)
            x_t = x_t + dt * velocity
            
            # ===== ODE 额外路径噪声（与 SDE 独立）=====
            if add_noise and self.step_noise_scale > 0 and i < len(t_shifted) - 2:
                ode_noise = torch.randn_like(x_t) * self.step_noise_scale * torch.sqrt(torch.abs(dt))
                x_t = x_t + ode_noise

            # ===== SDE 路径级噪声（与 add_noise 解耦）=====
            if self.use_sde:
                sde_noise = torch.randn_like(x_t) * self.sde_noise * torch.sqrt(torch.abs(dt))
                x_t = x_t + sde_noise
            
            trajectory.append(x_t.cpu())
        
        return x_t, trajectory
    
    @torch.no_grad()
    def _sample_rk4_internal(self, z0, cond, add_noise=False):
        """内部 RK4 采样（从给定起点 z0 开始）"""
        n_steps = self.ode_steps
        x_t = z0
        
        timesteps = torch.linspace(0, 1, n_steps + 1, device=z0.device)
        t_shifted = 1 - (self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)
        
        trajectory = [x_t.cpu()]
        
        for i in range(len(t_shifted) - 1):
            t_curr = t_shifted[i]
            t_next = t_shifted[i + 1]
            dt = t_next - t_curr
            t_mid = (t_curr + t_next) / 2
            
            t_curr_scaled = torch.full((x_t.shape[0],), t_curr.item() * self.time_scalar, device=x_t.device)
            t_mid_scaled = torch.full((x_t.shape[0],), t_mid.item() * self.time_scalar, device=x_t.device)
            t_next_scaled = torch.full((x_t.shape[0],), t_next.item() * self.time_scalar, device=x_t.device)
            
            k1 = self.velocity_net(x_t, t_curr_scaled, cond)
            k2 = self.velocity_net(x_t + 0.5 * dt * k1, t_mid_scaled, cond)
            k3 = self.velocity_net(x_t + 0.5 * dt * k2, t_mid_scaled, cond)
            k4 = self.velocity_net(x_t + dt * k3, t_next_scaled, cond)
            
            x_t = x_t + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            if add_noise and self.step_noise_scale > 0 and i < len(t_shifted) - 2:
                ode_noise = torch.randn_like(x_t) * self.step_noise_scale * torch.sqrt(torch.abs(dt))
                x_t = x_t + ode_noise

            if self.use_sde:
                sde_noise = torch.randn_like(x_t) * self.sde_noise * torch.sqrt(torch.abs(dt))
                x_t = x_t + sde_noise
            
            trajectory.append(x_t.cpu())
        
        return x_t, trajectory
    
    @torch.no_grad()
    def sample_euler(self, x0, cond, n_steps=None, add_noise=None):
        """Euler 采样（兼容旧接口）"""
        if add_noise is None:
            add_noise = self.add_noise
        
        if self.use_sigma_schedule:
            z0 = self.sigma_max * torch.randn_like(x0)
        else:
            z0 = x0 + self.base_sigma * torch.randn_like(x0)
        
        return self._sample_euler_internal(z0, cond, add_noise)
    
    @torch.no_grad()
    def sample_rk4(self, x0, cond, n_steps=None, add_noise=None):
        """RK4 采样（兼容旧接口）"""
        if add_noise is None:
            add_noise = self.add_noise
        
        if self.use_sigma_schedule:
            z0 = self.sigma_max * torch.randn_like(x0)
        else:
            z0 = x0 + self.base_sigma * torch.randn_like(x0)
        
        return self._sample_rk4_internal(z0, cond, add_noise)
    
    def sample(self, x0, cond, n_steps=None, method='euler', add_noise=None):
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
    
    def sample(self, x0, cond, n_steps=None, method='euler', add_noise=None):
        return self.flow_model.sample(x0, cond, n_steps, method, add_noise)
    
    def sample_multiple(self, x0, cond, n_samples=None, method='euler', add_noise=None):
        return self.flow_model.sample_multiple(x0, cond, n_samples, method, add_noise)
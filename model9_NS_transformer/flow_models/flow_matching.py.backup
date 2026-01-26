import torch
import torch.nn as nn
import torch.nn.functional as F

class ConditionalFlowMatching(nn.Module):
    """
    保守改进的条件流匹配模型
    改进点：
    1. 温和的噪声调度（平方根衰减）
    2. 简化的线性插值（移除 sigmoid）
    3. 降低采样噪声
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
        
        # 噪声调度参数
        self.sigma_min = getattr(configs, 'fm_sigma_min', 0.001)
        self.sigma_max = getattr(configs, 'fm_sigma_max', 0.1)
        
        # 重建损失权重
        self.recon_weight = getattr(configs, 'fm_recon_weight', 0.01)
        
        # ODE参数
        self.ode_steps = getattr(configs, 'fm_ode_steps', 50)
        
        # 采样噪声控制
        self.add_noise = getattr(configs, 'fm_add_noise', True)
        self.init_noise_scale = getattr(configs, 'fm_init_noise_scale', 0.1)
        self.step_noise_scale = getattr(configs, 'fm_step_noise_scale', 0.5)
        
        print(f'[ConservativeFlowMatching] Configuration:')
        print(f'  - Sigma range: [{self.sigma_min:.6f}, {self.sigma_max:.4f}]')
        print(f'  - Reconstruction weight: {self.recon_weight}')
        print(f'  - ODE steps: {self.ode_steps}')
    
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
        
        # 速度损失
        velocity_loss = F.mse_loss(pred_velocity, target_velocity)
        
        # 重建损失
        sigma_t_expanded = sigma_t.view(-1, 1, 1)
        time_scale = torch.clamp(1.0 - 0.5 * sigma_t_expanded, min=0.5)
        x1_reconstructed = x0 + pred_velocity * time_scale
        reconstruction_loss = F.mse_loss(x1_reconstructed, x1)
        
        # 总损失（移除速度正则化）
        total_loss = velocity_loss + self.recon_weight * reconstruction_loss
        
        loss_dict = {
            'total_loss': total_loss,
            'velocity_loss': velocity_loss.item(),
            'recon_loss': reconstruction_loss.item(),
            'avg_sigma': sigma_t.mean().item()
        }
        
        return pred_velocity, target_velocity, loss_dict
    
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
            
            trajectory.append(x_t.cpu())
        
        return x_t, trajectory

    def sample(self, x0, cond, n_steps=None, method='euler', add_noise=True):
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
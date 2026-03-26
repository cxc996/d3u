import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorScaleHead(nn.Module):
    """Predicts a diagonal conditional residual scale sigma(h, var)."""

    def __init__(self, pred_len, enc_in, d_model_c, hidden_size, sigma_floor=0.03, sigma_ceiling=5.0):
        super().__init__()
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.sigma_floor = sigma_floor
        self.sigma_ceiling = sigma_ceiling

        # cond: [B, N, P, D] -> pooled [B, N, D] -> [B, N, L] -> [B, L, N]
        self.patch_head = nn.Sequential(
            nn.Linear(d_model_c, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, pred_len),
        )
        # cond: [B, L, N] -> [B, L, N]
        self.seq_head = nn.Sequential(
            nn.Linear(enc_in, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, enc_in),
        )

    def forward(self, cond):
        if cond.dim() == 4:
            pooled = cond.mean(dim=2)
            raw_sigma = self.patch_head(pooled).permute(0, 2, 1)
        elif cond.dim() == 3:
            raw_sigma = self.seq_head(cond)
        else:
            raise ValueError(f"Unsupported cond shape: {tuple(cond.shape)}")

        sigma = F.softplus(raw_sigma) + self.sigma_floor
        if self.sigma_ceiling > 0:
            sigma = torch.clamp(sigma, max=self.sigma_ceiling)
        return sigma


class ConditionalFlowMatching(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs

        # velocity predictor
        if configs.denoise_model == "PatchDN":
            from model9_NS_transformer.denoise_models.PatchDN import PatchDN

            self.velocity_net = PatchDN(configs)
        elif configs.denoise_model == "CNN":
            from model9_NS_transformer.denoise_models.CNN import CNN

            self.velocity_net = CNN(configs)
        elif configs.denoise_model == "MLP":
            from model9_NS_transformer.denoise_models.MLP import MLP

            self.velocity_net = MLP(configs)
        else:
            raise ValueError(f"Unsupported denoise_model: {configs.denoise_model}")

        # original FM path params
        self.sigma_min = getattr(configs, "fm_sigma_min", 0.001)
        self.sigma_max = getattr(configs, "fm_sigma_max", 1.0)
        self.use_sigma_schedule = getattr(configs, "fm_use_sigma_schedule", True)
        self.base_sigma = getattr(configs, "fm_base_sigma", 1.0)
        self.recon_weight = getattr(configs, "fm_recon_weight", 0.0)

        # sampling params
        self.ode_steps = getattr(configs, "fm_ode_steps", 50)
        self.alpha = getattr(configs, "fm_alpha", 3.0)
        self.time_scalar = getattr(configs, "fm_time_scalar", 1000)
        self.num_samples = getattr(configs, "fm_n_samples", getattr(configs, "fm_num_samples", 50))
        self.add_noise = getattr(configs, "fm_add_noise", False)
        self.init_noise_scale = getattr(configs, "fm_init_noise_scale", 0.0)
        self.step_noise_scale = getattr(configs, "fm_step_noise_scale", 1.0)
        self.use_sde = getattr(configs, "fm_use_sde", False)
        self.sde_noise = getattr(configs, "fm_sde_noise", 0.1)

        # CP-WRFM params
        self.use_cond_prior_flow = getattr(configs, "use_cond_prior_flow", False)
        self.prior_loss_weight = getattr(configs, "prior_loss_weight", 0.05)
        self.use_weighted_loss = getattr(configs, "fm_use_weighted_loss", False)
        self.horizon_weight_lambda = getattr(configs, "fm_horizon_weight_lambda", 0.0)
        self.prior_scale_head = None
        if self.use_cond_prior_flow:
            self.prior_scale_head = PriorScaleHead(
                pred_len=configs.pred_len,
                enc_in=configs.enc_in,
                d_model_c=configs.d_model_c,
                hidden_size=getattr(configs, "prior_hidden", 128),
                sigma_floor=getattr(configs, "prior_sigma_floor", 0.03),
                sigma_ceiling=getattr(configs, "prior_sigma_ceiling", 5.0),
            )

        print("[ConditionalFlowMatching] Configuration:")
        print(f"  - Use cond prior flow: {self.use_cond_prior_flow}")
        print(f"  - Use sigma schedule: {self.use_sigma_schedule}")
        print(f"  - Sigma min/max: {self.sigma_min}/{self.sigma_max}")
        print(f"  - Recon weight: {self.recon_weight}")
        print(f"  - Prior loss weight: {self.prior_loss_weight}")
        print(f"  - Weighted loss: {self.use_weighted_loss}, lambda={self.horizon_weight_lambda}")
        print(f"  - ODE steps: {self.ode_steps}, method shift alpha: {self.alpha}")
        print(f"  - Add ODE noise: {self.add_noise}, use SDE: {self.use_sde}")

    def get_sigma(self, t):
        return self.sigma_max * (self.sigma_min / self.sigma_max) ** t

    def _horizon_weights(self, length, device, dtype):
        if (not self.use_weighted_loss) or self.horizon_weight_lambda <= 0.0 or length <= 1:
            return None
        pos = torch.linspace(0.0, 1.0, length, device=device, dtype=dtype)
        weights = 1.0 + self.horizon_weight_lambda * pos
        return weights.view(1, length, 1)

    def _weighted_mse(self, pred, target, weights=None):
        if weights is None:
            return F.mse_loss(pred, target)
        err = (pred - target) ** 2
        denom = weights.sum() * err.shape[0] * err.shape[2]
        return (err * weights).sum() / (denom + 1e-8)

    def _weighted_mean(self, value, weights=None):
        if weights is None:
            return value.mean()
        denom = weights.sum() * value.shape[0] * value.shape[2]
        return (value * weights).sum() / (denom + 1e-8)

    def _compute_conditional_flow_schedule(self, x1, t):
        z = torch.randn_like(x1)
        sigma_t = self.get_sigma(t)
        sigma_t_expanded = sigma_t.view(-1, 1, 1)
        x_t = (1 - sigma_t_expanded) * x1 + sigma_t_expanded * z
        log_ratio = math.log(self.sigma_min / self.sigma_max)
        sigma_dot = sigma_t_expanded * log_ratio
        target_velocity = sigma_dot * (z - x1)
        return x_t, target_velocity, sigma_t

    def _compute_conditional_flow_fixed(self, x0, x1, t):
        z0 = x0 + self.base_sigma * torch.randn_like(x0)
        t_expanded = t.view(-1, 1, 1)
        x_t = (1 - t_expanded) * z0 + t_expanded * x1
        target_velocity = x1 - z0
        return x_t, target_velocity

    def _forward_cond_prior_whitened(self, residual, t, cond, t_scaled):
        sigma = self.prior_scale_head(cond)
        z_target = residual / sigma
        z0 = torch.randn_like(z_target)
        t_expanded = t.view(-1, 1, 1)
        z_t = (1.0 - t_expanded) * z0 + t_expanded * z_target
        target_velocity = z_target - z0
        pred_velocity = self.velocity_net(z_t, t_scaled, cond)

        weights = self._horizon_weights(residual.shape[1], residual.device, residual.dtype)
        velocity_loss = self._weighted_mse(pred_velocity, target_velocity, weights)

        if self.recon_weight > 0.0:
            z_reconstructed = z_t + (1.0 - t_expanded) * pred_velocity
            residual_reconstructed = z_reconstructed * sigma
            reconstruction_loss = self._weighted_mse(residual_reconstructed, residual, weights)
        else:
            reconstruction_loss = torch.tensor(0.0, device=residual.device)

        z_norm = residual / sigma
        prior_nll = z_norm.pow(2) + 2.0 * torch.log(sigma)
        prior_nll_loss = self._weighted_mean(prior_nll, weights)

        total_loss = (
            velocity_loss
            + self.recon_weight * reconstruction_loss
            + self.prior_loss_weight * prior_nll_loss
        )

        loss_dict = {
            "total_loss": total_loss,
            "velocity_loss": velocity_loss.item(),
            "recon_loss": reconstruction_loss.item() if self.recon_weight > 0.0 else 0.0,
            "prior_nll_loss": prior_nll_loss.item(),
            "avg_sigma": sigma.mean().item(),
        }
        return pred_velocity, target_velocity, loss_dict

    def forward(self, x1, x0, t_batch, cond):
        batch_size = x1.shape[0]
        if t_batch is None:
            t = torch.rand(batch_size, device=x1.device)
        else:
            t = t_batch
        t_scaled = t * self.time_scalar

        if self.use_cond_prior_flow:
            return self._forward_cond_prior_whitened(x1, t, cond, t_scaled)

        if self.use_sigma_schedule:
            x_t, target_velocity, sigma_t = self._compute_conditional_flow_schedule(x1, t)
            avg_sigma = sigma_t.mean().item()
        else:
            x_t, target_velocity = self._compute_conditional_flow_fixed(x0, x1, t)
            avg_sigma = self.base_sigma

        pred_velocity = self.velocity_net(x_t, t_scaled, cond)
        weights = self._horizon_weights(x1.shape[1], x1.device, x1.dtype)
        velocity_loss = self._weighted_mse(pred_velocity, target_velocity, weights)

        if self.recon_weight > 0.0:
            t_expanded = t.view(-1, 1, 1)
            x1_reconstructed = x_t + (1.0 - t_expanded) * pred_velocity
            reconstruction_loss = self._weighted_mse(x1_reconstructed, x1, weights)
        else:
            reconstruction_loss = torch.tensor(0.0, device=x1.device)

        total_loss = velocity_loss + self.recon_weight * reconstruction_loss
        loss_dict = {
            "total_loss": total_loss,
            "velocity_loss": velocity_loss.item(),
            "recon_loss": reconstruction_loss.item() if self.recon_weight > 0.0 else 0.0,
            "prior_nll_loss": 0.0,
            "avg_sigma": avg_sigma,
        }
        return pred_velocity, target_velocity, loss_dict

    @torch.no_grad()
    def _sample_euler_internal(self, z0, cond, add_noise=False):
        x_t = z0
        timesteps = torch.linspace(0, 1, self.ode_steps + 1, device=z0.device)
        t_shifted = 1 - (self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)
        trajectory = [x_t.cpu()]

        for i in range(len(t_shifted) - 1):
            t_curr = t_shifted[i]
            t_next = t_shifted[i + 1]
            dt = t_next - t_curr
            t_tensor = torch.full((x_t.shape[0],), t_curr.item() * self.time_scalar, device=x_t.device)
            velocity = self.velocity_net(x_t, t_tensor, cond)
            x_t = x_t + dt * velocity

            if add_noise and self.step_noise_scale > 0 and i < len(t_shifted) - 2:
                ode_noise = torch.randn_like(x_t) * self.step_noise_scale * torch.sqrt(torch.abs(dt))
                x_t = x_t + ode_noise
            if self.use_sde:
                sde_noise = torch.randn_like(x_t) * self.sde_noise * torch.sqrt(torch.abs(dt))
                x_t = x_t + sde_noise

            trajectory.append(x_t.cpu())

        return x_t, trajectory

    @torch.no_grad()
    def _sample_rk4_internal(self, z0, cond, add_noise=False):
        x_t = z0
        timesteps = torch.linspace(0, 1, self.ode_steps + 1, device=z0.device)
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
            x_t = x_t + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            if add_noise and self.step_noise_scale > 0 and i < len(t_shifted) - 2:
                ode_noise = torch.randn_like(x_t) * self.step_noise_scale * torch.sqrt(torch.abs(dt))
                x_t = x_t + ode_noise
            if self.use_sde:
                sde_noise = torch.randn_like(x_t) * self.sde_noise * torch.sqrt(torch.abs(dt))
                x_t = x_t + sde_noise

            trajectory.append(x_t.cpu())

        return x_t, trajectory

    @torch.no_grad()
    def sample_multiple(self, x0, cond, n_samples=None, method="euler", add_noise=None):
        if n_samples is None:
            n_samples = self.num_samples
        if add_noise is None:
            add_noise = self.add_noise

        sigma = None
        if self.use_cond_prior_flow:
            sigma = self.prior_scale_head(cond)

        all_samples = []
        for _ in range(n_samples):
            if self.use_cond_prior_flow:
                z0 = torch.randn_like(x0)
            elif self.use_sigma_schedule:
                z0 = self.sigma_max * torch.randn_like(x0)
            else:
                z0 = x0 + self.base_sigma * torch.randn_like(x0)

            if add_noise and self.init_noise_scale > 0:
                z0 = z0 + torch.randn_like(z0) * self.init_noise_scale

            if method == "euler":
                sample, _ = self._sample_euler_internal(z0, cond, add_noise=add_noise)
            elif method == "rk4":
                sample, _ = self._sample_rk4_internal(z0, cond, add_noise=add_noise)
            else:
                raise ValueError(f"Unknown method: {method}")

            if self.use_cond_prior_flow:
                sample = sample * sigma
            all_samples.append(sample)

        return torch.stack(all_samples, dim=0)

    def sample(self, x0, cond, n_steps=None, method="euler", add_noise=None):
        # Kept for backward compatibility.
        samples = self.sample_multiple(x0, cond, n_samples=1, method=method, add_noise=add_noise)
        return samples[0], None


class FlowMatchingWrapper(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.flow_model = ConditionalFlowMatching(configs)
        self.args = configs
        self.num_timesteps = 1
        self.ode_steps = getattr(configs, "fm_ode_steps", 50)

    def forward(self, x, t, cond):
        return self.flow_model.velocity_net(x, t, cond)

    def sample(self, x0, cond, n_steps=None, method="euler", add_noise=None):
        return self.flow_model.sample(x0, cond, n_steps, method, add_noise)

    def sample_multiple(self, x0, cond, n_samples=None, method="euler", add_noise=None):
        return self.flow_model.sample_multiple(x0, cond, n_samples, method, add_noise)

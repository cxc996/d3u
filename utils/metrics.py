# import numpy as np


# def RSE(pred, true):
#     return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


# def CORR(pred, true):
#     u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
#     d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
#     return (u / d).mean(-1)


# def MAE(pred, true):
#     return np.mean(np.abs(pred - true))


# def MSE(pred, true):
#     return np.mean((pred - true) ** 2)


# def RMSE(pred, true):
#     return np.sqrt(MSE(pred, true))


# def MAPE(pred, true):
#     return np.mean(np.abs((pred - true) / true))


# def MSPE(pred, true):
#     return np.mean(np.square((pred - true) / true))


# def metric(pred, true):
#     mae = MAE(pred, true)
#     mse = MSE(pred, true)
#     rmse = RMSE(pred, true)
#     mape = MAPE(pred, true)
#     mspe = MSPE(pred, true)

#     return mae, mse, rmse, mape, mspe

# def quantile_loss(target, forecast, q: float) -> float:
#     return 2 * np.sum(
#         np.abs((forecast - target) * ((target <= forecast) * 1.0 - q))
#     )

# def calc_quantile_CRPS(all_preds, true): 

#     target = true
#     forecast = all_preds

#     quantiles = np.arange(0.05, 1.0, 0.05)
#     denom = np.sum(np.abs(target))
#     CRPS = 0
#     for i in range(len(quantiles)):
#         q_pred = []
#         for j in range(len(forecast)):
#             q_pred.append(np.quantile(forecast[j : j + 1], quantiles[i], axis=1))
#         q_pred = np.concatenate(q_pred, axis=0)
#         q_loss = quantile_loss(target, q_pred, quantiles[i])
#         CRPS += q_loss / denom
#     return CRPS / len(quantiles)

# def quantile_loss(target, forecast, q: float) -> float:
#     return 2 * np.sum(
#         np.abs((forecast - target) * ((target <= forecast) * 1.0 - q))
#     )


# def calc_quantile_CRPS_sum(all_preds, true): 

#     target = true.sum(-1)
#     forecast = all_preds

#     quantiles = np.arange(0.05, 1.0, 0.05)
#     denom = np.sum(np.abs(target))
#     CRPS = 0
#     for i in range(len(quantiles)):
#         #targer(b,seq_len)
#         #forecast(b,sampe,seq_len)
#         q_pred = np.quantile(forecast.sum(-1),quantiles[i], axis=1)
#       #   print(q_pred.shape)
#       #   print(target.shape)
#         q_loss = quantile_loss(target, q_pred, quantiles[i])
#         CRPS += q_loss /denom
#     return CRPS / len(quantiles)









import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    finite_mask = np.isfinite(pred) & np.isfinite(true)
    if not finite_mask.all():
        pred = np.where(finite_mask, pred, np.nan)
        true = np.where(finite_mask, true, np.nan)
        mae = np.nanmean(np.abs(pred - true))
        mse = np.nanmean((pred - true) ** 2)
        rmse = np.sqrt(mse)
        mape = np.nanmean(np.abs((pred - true) / true))
        mspe = np.nanmean(np.square((pred - true) / true))
        return mae, mse, rmse, mape, mspe

    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe

def quantile_loss(target, forecast, q: float) -> float:
    return 2 * np.sum(
        np.abs((forecast - target) * ((target <= forecast) * 1.0 - q))
    )

def calc_quantile_CRPS(all_preds, true): 

    target = true
    forecast = all_preds

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = np.sum(np.abs(target))
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = []
        for j in range(len(forecast)):
            q_pred.append(np.quantile(forecast[j : j + 1], quantiles[i], axis=1))
        q_pred = np.concatenate(q_pred, axis=0)
        q_loss = quantile_loss(target, q_pred, quantiles[i])
        CRPS += q_loss / denom
    return CRPS / len(quantiles)


def calc_quantile_CRPS_sum(all_preds, true): 
    """
    根据论文定义计算 CRPS_sum:
    1. 先对每个样本计算分位数 (across samples dimension)
    2. 然后对时间维度求和 (sum over time)
    3. 最后计算 CRPS
    
    Args:
        all_preds: [batch, n_samples, pred_len] - 已经sum over features
        true: [batch, pred_len] - 已经sum over features
    """
    # target: [batch, pred_len]
    target = true
    # forecast: [batch, n_samples, pred_len]
    forecast = all_preds
    
    quantiles = np.arange(0.05, 1.0, 0.05)
    
    # 关键修改：先计算 quantile，再 sum over time
    # 对每个时间步计算 quantile，然后 sum
    CRPS_list = []
    
    for b in range(target.shape[0]):  # 对每个样本
        target_sample = target[b]  # [pred_len]
        forecast_sample = forecast[b]  # [n_samples, pred_len]
        
        # 计算这个样本在时间维度上的 sum
        target_sum = np.sum(target_sample)  # scalar
        
        # 对每个采样样本在时间维度上求和
        forecast_sum = np.sum(forecast_sample, axis=-1)  # [n_samples]
        
        denom = np.abs(target_sum) + 1e-8  # 避免除零
        
        sample_CRPS = 0
        for i in range(len(quantiles)):
            # 计算分位数 (across samples)
            q_pred = np.quantile(forecast_sum, quantiles[i])  # scalar
            q_loss = 2 * np.abs((q_pred - target_sum) * ((target_sum <= q_pred) * 1.0 - quantiles[i]))
            sample_CRPS += q_loss / denom
        
        CRPS_list.append(sample_CRPS / len(quantiles))
    
    return np.mean(CRPS_list)


def calc_quantile_CRPS_sum_v2(all_preds, true): 
    """
    另一种实现：按照论文公式更严格的实现
    E_t[CRPS(F_sum^-1, sum_i r_t^i)]
    
    Args:
        all_preds: [batch, n_samples, pred_len] - 已经sum over features
        true: [batch, pred_len] - 已经sum over features
    """
    # target: [batch, pred_len]
    target = true
    # forecast: [batch, n_samples, pred_len]
    forecast = all_preds
    
    quantiles = np.arange(0.05, 1.0, 0.05)
    
    # 对每个时间步单独计算 CRPS
    CRPS_per_timestep = []
    
    for t in range(target.shape[1]):  # 对每个时间步
        target_t = target[:, t]  # [batch]
        forecast_t = forecast[:, :, t]  # [batch, n_samples]
        
        denom = np.sum(np.abs(target_t)) + 1e-8
        
        CRPS_t = 0
        for i in range(len(quantiles)):
            # 对每个样本计算分位数
            q_pred = np.quantile(forecast_t, quantiles[i], axis=1)  # [batch]
            q_loss = quantile_loss(target_t, q_pred, quantiles[i])
            CRPS_t += q_loss / denom
        
        CRPS_per_timestep.append(CRPS_t / len(quantiles))
    
    # 返回时间维度的平均 (期望)
    return np.mean(CRPS_per_timestep)

def compute_crps_torch(samples, targets):
    """
    使用torch计算CRPS (更快，支持GPU)
    
    Args:
        samples: torch.Tensor [n_samples, B, T, D] 或 [n_samples, N]
        targets: torch.Tensor [B, T, D] 或 [N]
    
    Returns:
        crps: float
    """
    import torch
    
    # 展平
    if samples.dim() == 4:
        n_samples, B, T, D = samples.shape
        samples = samples.reshape(n_samples, -1)
        targets = targets.reshape(-1)
    
    n_samples = samples.shape[0]
    
    # E|X - Y|
    term1 = torch.abs(samples - targets.unsqueeze(0)).mean(dim=0).mean()
    
    # E|X - X'|
    term2 = 0.0
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            term2 += torch.abs(samples[i] - samples[j]).mean()
    term2 = term2 / (n_samples * (n_samples - 1) / 2) if n_samples > 1 else 0.0
    
    crps = term1 - 0.5 * term2
    
    return crps.item()


def compute_crps_sum_torch(samples, targets):
    """
    使用torch计算CRPS_sum (更快，支持GPU)
    
    Args:
        samples: torch.Tensor [n_samples, B, T, D]
        targets: torch.Tensor [B, T, D]
    
    Returns:
        crps_sum: float
    """
    import torch
    
    n_samples, B, T, D = samples.shape
    
    # 对每个batch样本计算
    crps_list = []
    
    for b in range(B):
        samples_b = samples[:, b, :, :]  # [n_samples, T, D]
        target_b = targets[b, :, :]  # [T, D]
        
        # 求和 over features
        samples_sum = samples_b.sum(dim=-1)  # [n_samples, T]
        target_sum = target_b.sum(dim=-1)  # [T]
        
        # 再求和 over time
        samples_total = samples_sum.sum(dim=-1)  # [n_samples]
        target_total = target_sum.sum()  # scalar
        
        # 计算这个样本的CRPS
        term1 = torch.abs(samples_total - target_total).mean()
        
        term2 = 0.0
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                term2 += torch.abs(samples_total[i] - samples_total[j])
        term2 = term2 / (n_samples * (n_samples - 1) / 2) if n_samples > 1 else 0.0
        
        crps_b = term1 - 0.5 * term2
        crps_list.append(crps_b.item())
    
    return sum(crps_list) / len(crps_list)


def compute_coverage(samples, targets, alpha=0.1):
    """
    计算预测区间覆盖率
    
    Args:
        samples: np.array [n_samples, B, T, D] 或 torch.Tensor
        targets: np.array [B, T, D] 或 torch.Tensor
        alpha: 置信水平 (计算 (1-alpha) 覆盖率)
    
    Returns:
        coverage: float (理想值应接近 1-alpha)
    """
    import torch
    import numpy as np
    
    if isinstance(samples, np.ndarray):
        samples = torch.from_numpy(samples)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)
    
    if samples.dim() == 4:
        n_samples, B, T, D = samples.shape
        samples = samples.reshape(n_samples, -1)
        targets = targets.reshape(-1)
    
    # 计算分位数
    lower = torch.quantile(samples, alpha / 2, dim=0)
    upper = torch.quantile(samples, 1 - alpha / 2, dim=0)
    
    # 检查有多少真实值在区间内
    in_interval = (targets >= lower) & (targets <= upper)
    coverage = in_interval.float().mean().item()
    
    return coverage


def print_probabilistic_metrics(samples, targets, prefix=""):
    """
    打印完整的概率预测指标
    
    Args:
        samples: [n_samples, B, T, D] 
        targets: [B, T, D]
        prefix: 打印前缀
    """
    import torch
    import numpy as np
    
    if isinstance(samples, np.ndarray):
        samples = torch.from_numpy(samples)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)
    
    print(f"\n{prefix}概率预测指标:")
    print("=" * 60)
    
    # CRPS
    crps = compute_crps_torch(samples, targets)
    crps_sum = compute_crps_sum_torch(samples, targets)
    print(f"CRPS:          {crps:.6f}")
    print(f"CRPS_sum:      {crps_sum:.6f}")
    
    # Coverage
    coverage_90 = compute_coverage(samples, targets, alpha=0.1)
    coverage_80 = compute_coverage(samples, targets, alpha=0.2)
    print(f"\n覆盖率:")
    print(f"  90% 区间: {coverage_90:.4f} (目标: 0.90)")
    print(f"  80% 区间: {coverage_80:.4f} (目标: 0.80)")
    
    # 点预测 (中位数)
    pred_median = torch.median(samples, dim=0)[0]
    mae_median = torch.abs(pred_median - targets).mean().item()
    mse_median = ((pred_median - targets) ** 2).mean().item()
    rmse_median = np.sqrt(mse_median)
    
    print(f"\n点预测 (中位数):")
    print(f"  MAE:  {mae_median:.6f}")
    print(f"  MSE:  {mse_median:.6f}")
    print(f"  RMSE: {rmse_median:.6f}")
    
    # 样本统计
    sample_std = samples.std(dim=0).mean().item()
    print(f"\n样本统计:")
    print(f"  平均标准差: {sample_std:.6f}")
    
    if sample_std < 0.01:
        print(f"  ⚠️  警告: 样本分散性很小，可能退化成点预测")
    elif sample_std > 1.0:
        print(f"  ⚠️  警告: 样本过度分散，可能噪声过大")
    else:
        print(f"  ✓ 样本分散性合理")
    
    print("=" * 60)

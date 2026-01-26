# TimeFlow 对齐版本 - 参数对比

## 修改说明

已将 Flow Matching 改为 **TimeFlow 对齐的残差模式**，解决训练-采样不一致问题。

---

## 📊 参数对比表

| 参数类别 | 旧参数（已废弃） | 新参数（TimeFlow 对齐） | 说明 |
|---------|----------------|---------------------|------|
| **Base Distribution** | 无 | `--fm_base_sigma 1.0` | z0 ~ N(0, sigma²)，训练采样一致 |
| **噪声调度** | `--fm_sigma_min 0.01`<br>`--fm_sigma_max 0.2` | **已删除** | 改用无噪线性路径 |
| **额外噪声** | `--fm_add_noise`<br>`--fm_init_noise_scale 0.2`<br>`--fm_step_noise_scale 0.8` | **已删除** | 多余随机性，导致分布过宽 |
| **重建损失** | `--fm_recon_weight 0.01` | `--fm_recon_weight 0.0` | 先关闭，等基础版稳定 |
| **TimeFlow 参数** | 无 | `--fm_alpha 3.0`<br>`--fm_time_scalar 1000` | t-shifting 时间调度 |
| **SDE 参数** | 无 | `--fm_use_sde`<br>`--fm_sde_noise 0.1` | TimeFlow 风格 SDE |

---

## 🚀 两个版本对比

### 1️⃣ **ODE 版本**（先跑这个）
**脚本**: `ettm2_timeflow.sh`

```bash
--use_flow_matching \
--fm_ode_steps 30 \
--fm_ode_method 'rk4' \
--fm_base_sigma 1.0 \           # 核心：统一base分布
--fm_recon_weight 0.0 \          # 先关闭重建
--fm_alpha 3.0 \                 # TimeFlow t-shifting
--fm_time_scalar 1000 \          # 时间缩放
```

**预期效果**:
- ✅ 训练稳定（无复杂噪声）
- ✅ CRPS 不会突然爆炸
- ✅ 采样多样性来源明确

---

### 2️⃣ **SDE 版本**（ODE 跑通后再试）
**脚本**: `ettm2_SDE.sh`（已修改）

```bash
--use_flow_matching \
--fm_use_sde \                   # 开启 SDE
--fm_sde_noise 0.1 \             # TimeFlow 扩散强度
--fm_ode_steps 30 \
--fm_ode_method 'rk4' \
--fm_base_sigma 1.0 \
--fm_recon_weight 0.0 \
--fm_alpha 3.0 \
--fm_time_scalar 1000 \
```

**预期效果**:
- ✅ 在 ODE 基础上增加随机性
- ✅ 理论上 CRPS 更好（概率校准）
- ⚠️ 需要先确保 ODE 版本稳定

---

## 📝 运行步骤

### Step 1: 先跑 ODE 版本（baseline）
```bash
cd /home/admin/D3U/scripts/SVQ/exp_study
bash ettm2_timeflow.sh
```

**观察指标**:
- 训练 loss 是否平稳下降
- CRPS 是否稳定（不会暴涨/暴跌）
- 记录最终 CRPS 值作为 baseline

---

### Step 2: 再跑 SDE 版本（提升）
```bash
bash ettm2_SDE.sh
```

**对比**:
- SDE 的 CRPS 是否 < ODE 的 CRPS
- 点预测 MSE/MAE 是否相近

---

## 🔧 调优建议

### 如果你知道残差的标准差：
假设 `residual_std ≈ X`，建议设置：
```bash
--fm_base_sigma X
```

**示例**:
- 残差 std ≈ 0.5 → `--fm_base_sigma 0.5`
- 残差 std ≈ 2.0 → `--fm_base_sigma 2.0`

### 如果 CRPS 还是不稳定：
1. 降低 `fm_base_sigma`（如 0.5）
2. 减少 `fm_n_samples`（如 10）
3. 检查数据预处理（归一化是否正确）

---

## 📂 文件位置

| 文件 | 路径 |
|------|------|
| **新代码** | `/home/admin/D3U/model9_NS_transformer/flow_models/flow_matching.py` |
| **备份** | `/home/admin/D3U/model9_NS_transformer/flow_models/flow_matching_backup.py` |
| **ODE 脚本** | `/home/admin/D3U/scripts/SVQ/exp_study/ettm2_timeflow.sh` |
| **SDE 脚本** | `/home/admin/D3U/scripts/SVQ/exp_study/ettm2_SDE.sh` |

---

## ⚠️ 重要提醒

1. **不要同时开 ODE + 旧的噪声参数**
   - `fm_add_noise`, `fm_init_noise_scale`, `fm_step_noise_scale` 已废弃
   
2. **CRPS loss 已移除**
   - 原来的 `--fm_compute_crps` 不再有效
   - 先用 velocity loss 训练稳定

3. **旧参数会被忽略**
   - `fm_sigma_min`, `fm_sigma_max` 不再使用
   - 代码会自动忽略这些参数

---

## 🎯 预期训练日志

**成功的 ODE 训练应该看到**:
```
[ConditionalFlowMatching - TimeFlow Aligned] Configuration:
  - Base sigma (z0 ~ N(0, sigma^2)): 1.0
  - Use SDE: False
  - Reconstruction weight: 0.0
  - ODE steps: 30
  - Num samples (probabilistic): 20
  - TimeFlow alpha: 3.0
  - Time scalar: 1000
```

**成功的 SDE 训练应该看到**:
```
[ConditionalFlowMatching - TimeFlow Aligned] Configuration:
  - Base sigma (z0 ~ N(0, sigma^2)): 1.0
  - Use SDE: True
  - SDE noise: 0.1
  - ...
```

---

## 📧 遇到问题？

检查清单：
- [ ] 确认使用新的 `flow_matching.py`
- [ ] 删除旧的噪声参数
- [ ] 添加 `--fm_base_sigma 1.0`
- [ ] 添加 `--fm_alpha 3.0` 和 `--fm_time_scalar 1000`
- [ ] 设置 `--fm_recon_weight 0.0`

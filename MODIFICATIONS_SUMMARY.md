# D3U Flow Matching 代码修改总结

## 修改日期
2025-12-10

## 修改目标
实现清晰的"点模型预测确定性部分，FM预测残差"框架，并支持与纯点预测模型公平对比。

## 修改内容

### 1. 统一残差定义 (`exp_main.py`)

**位置**: `vali()` 和 `train()` 函数中的残差定义部分

**修改前**:
- 使用复杂的 `bias` 和 `bias_y_0` 参数控制残差定义
- 多层嵌套的条件判断，不够清晰

**修改后**:
```python
# ===== 统一残差定义 =====
# 1. 点预测：y_T_mean (来自条件模型)
# 2. 定义残差：residual = batch_y - y_T_mean
# 3. FM只学习这个残差分布
if self.use_residual:
    # 可选：使用分解版残差 (D3U-DCP变体，需要调参，可能不稳定)
    if getattr(self.args, 'use_decomp_residual', False):
        res, trend = self.decomp(batch_y)
        seasonal = self.seasonal(res)
        y_0 = res - seasonal  # 显式分解后的残差
    else:
        # 推荐：简单残差 = 预测误差
        y_0 = batch_y - y_T_mean
else:
    # 不使用残差：直接预测完整y
    y_0 = batch_y
```

**优点**:
- 默认使用简单残差 `y - ŷ`，更稳定
- 保留分解版残差选项用于实验
- 注释清晰，易于理解

---

### 2. 优化采样逻辑 (`exp_main.py - test()`)

**位置**: `test()` 函数中的Flow Matching采样部分

**修改前**:
- 注释不够清晰
- 残差模式和完整模式的区别不明显

**修改后**:
```python
# ===== Flow Matching 采样：点预测 + 残差生成 =====
if self.use_flow_matching:
    n_samples = getattr(self.args, 'fm_n_samples', 50)
    
    # 准备初始状态 x0
    if self.use_residual:
        # 残差模式：从0开始采样（残差的base分布）
        x0_base = torch.zeros_like(y_T_mean)
    else:
        # 完整预测模式：从点预测开始
        x0_base = y_T_mean
    
    # ... 采样代码 ...
    
    if self.use_residual:
        # 残差模式：all_samples是残差，需要加回点预测
        y_bias = all_samples  # 残差样本
        y_final = all_samples + y_T_mean.unsqueeze(1)  # 最终预测 = 点预测 + 残差
    else:
        # 完整预测模式：all_samples就是最终预测
        y_bias = all_samples
        y_final = all_samples
```

**优点**:
- 明确说明残差模式和完整模式的区别
- 注释清楚地解释了每一步在做什么

---

### 3. 添加配置参数 (`runner9_NS_transformer.py`)

**新增参数**:

```python
parser.add_argument('--use_decomp_residual', type=int, default=0,
                   help='use decomposed residual (D3U-DCP variant): 1=res-seasonal, 0=simple y-ŷ (recommended)')
parser.add_argument('--eval_point_only', type=int, default=0,
                   help='evaluate point model only (baseline): 1=only point model, 0=full D3U+FM')
```

**说明**:
- `use_decomp_residual=0`: 默认使用简单残差（推荐）
- `use_decomp_residual=1`: 使用分解版残差（D3U-DCP，需要调参）
- `eval_point_only=0`: 完整的D3U+FM评估
- `eval_point_only=1`: 只评估点模型，用于baseline对比

---

### 4. 添加点模型Baseline评估 (`exp_main.py - test()`)

**位置**: `test()` 函数中，`y_T_mean` 生成之后

**新增代码**:
```python
# ===== 点模型Baseline评估 =====
# 如果启用eval_point_only，只评估点模型性能作为baseline对比
if getattr(self.args, 'eval_point_only', 0) == 1:
    # 只使用点预测，不使用FM/Diffusion
    f_dim = -1 if self.args.features == 'MS' else 0
    pred_point = y_T_mean[:, :, f_dim:].detach().cpu().numpy()  # [B, L, D]
    true = batch_y[:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
    
    # 计算点预测的MSE/MAE
    mae, mse, rmse, mape, mspe = metric(pred_point, true)
    total_mse += mse * pred_point.shape[0]
    total_mae += mae * pred_point.shape[0]
    total_samples += pred_point.shape[0]
    
    # 点模型没有CRPS（概率指标），跳过
    # CRPS可以理解为退化到单点的MAE，所以不单独计算
    
    preds.append(pred_point.sum(-1))
    trues.append(true.sum(-1))
    
    if i % 20 == 0:
        print(f'[Point Model Only] Batch {i}/{len(test_loader)}: MSE={mse:.4f}, MAE={mae:.4f}')
    
    continue  # 跳过后面的FM/Diffusion采样
# ===== 点模型评估结束 =====
```

**结果输出修改**:
```python
# 输出结果
if getattr(self.args, 'eval_point_only', 0) == 1:
    print('=' * 60)
    print('Model Type: Point Model Only (Baseline)')
    print('Point Model MSE: {:.4f}, MAE: {:.4f}'.format(mse_total, mae_total))
    print('Note: CRPS not computed for point model (deterministic prediction)')
    print('=' * 60)
else:
    print('Model Type: {}'.format('Flow Matching' if self.use_flow_matching else 'Diffusion'))
    print('NT metrc: CRPS:{:.4f}'.format(avg_crps))
    print('NT metrc: mse:{:.4f}, mae:{:.4f} '.format(mse_total, mae_total))
```

**优点**:
- 可以直接评估点模型性能作为baseline
- MSE/MAE的计算方式与D3U+FM完全一致，确保公平对比
- 清楚地说明点模型不计算CRPS

---

## 使用方法

### 1. 标准D3U+FM训练和评估（推荐）
```bash
bash ettm1.sh  # 使用默认参数
# 默认：use_residual=1, use_decomp_residual=0
# 即：使用简单残差 y - ŷ
```

### 2. 尝试分解版残差（D3U-DCP变体）
```bash
# 在训练脚本中添加参数
--use_residual 1 --use_decomp_residual 1
```

### 3. 评估点模型Baseline
```bash
# 在测试脚本中添加参数
--eval_point_only 1
```

### 4. 完整的对比实验
```bash
# Step 1: 评估点模型
python test_script.py --eval_point_only 1 --data ETTm1 --pred_len 96

# Step 2: 评估D3U+FM
python test_script.py --eval_point_only 0 --use_flow_matching --data ETTm1 --pred_len 96

# 对比两者的MSE/MAE即可
```

---

## 关键改进点

1. **残差定义清晰**: 默认使用 `residual = y - y_point`，简单稳定
2. **采样逻辑明确**: 残差模式从0开始采样，加回点预测；完整模式从点预测开始采样
3. **公平对比**: 点模型和D3U+FM使用相同的metric函数计算MSE/MAE
4. **灵活配置**: 保留分解版残差选项，可用于消融实验

---

## 理论依据

根据之前的讨论：

1. **MSE/MAE对比是公平的**：
   - 点模型：直接输出 `ŷ`
   - D3U+FM：输出多个样本，取均值 `mean(ŷ^(k))`
   - 两者都用同一个metric函数计算MSE/MAE

2. **残差建模是合理的**：
   - 点模型预测确定性部分（趋势+周期）
   - FM预测不确定性部分（残差）
   - 最终预测 = 点预测 + 残差均值

3. **CRPS只适用于概率模型**：
   - D3U+FM：有多个样本，可以计算CRPS
   - 点模型：只有一个预测，CRPS退化为MAE，不单独计算

---

## 文件修改清单

- ✅ `model9_NS_transformer/exp/exp_main.py`: 核心逻辑修改
- ✅ `runner9_NS_transformer.py`: 添加配置参数
- ✅ 创建备份文件 `exp_main.py.backup_*`

---

## 验证建议

1. 先运行点模型评估，记录MSE/MAE
2. 再运行完整D3U+FM，对比MSE/MAE和CRPS
3. 确认残差模式下 `y_final = y_point + residual_mean` 的逻辑正确
4. 检查日志输出，确保采样流程符合预期


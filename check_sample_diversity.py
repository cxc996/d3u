import torch
import numpy as np

# 模拟你当前的设置
sigma_max = 0.3
n_samples = 20

# 生成测试样本
samples = []
for _ in range(n_samples):
    noise = torch.randn(32, 96, 7) * sigma_max
    samples.append(noise)

samples = torch.stack(samples)  # [20, 32, 96, 7]

# 计算样本标准差
sample_std = samples.std(dim=0).mean().item()

print(f"当前设置:")
print(f"  sigma_max: {sigma_max}")
print(f"  n_samples: {n_samples}")
print(f"  样本平均标准差: {sample_std:.6f}")

if sample_std < 0.01:
    print(f"\n❌ 严重问题: 样本几乎没有分散性，退化成点预测")
elif sample_std < 0.1:
    print(f"\n⚠️  警告: 样本分散性太小，CRPS 会很差")
elif sample_std > 1.0:
    print(f"\n⚠️  警告: 样本过度分散")
else:
    print(f"\n✅ 样本分散性合理")

print(f"\n建议:")
print(f"  建议 sigma_max: 1.0 - 2.0")
print(f"  建议 n_samples: 50 - 100")

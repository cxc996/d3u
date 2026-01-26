import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.fft import fft, fftfreq
import pandas as pd
import os
from pathlib import Path

class ResidualAnalyzer:
    """D³U残差统计特性分析器"""
    
    def __init__(self, model, data_loader, device='cuda:0', output_dir='./results/residual_analysis'):
        """
        Args:
            model: 训练好的DiffuMTS模型
            data_loader: 数据加载器
            device: 计算设备
            output_dir: 结果输出目录
        """
        self.model = model.to(device)
        self.model.eval()
        self.data_loader = data_loader
        self.device = device
        
        # 创建输出目录
        self.output_dir = Path(output_dir)
        self.fig_dir = self.output_dir / 'figures'
        self.report_dir = self.output_dir / 'reports'
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据容器
        self.residuals = None
        self.ground_truth = None
        self.cond_predictions = None
        
    def extract_residuals(self, num_batches=50):
        """
        从D³U模型中提取残差
        residual = ground_truth - condition_prediction (SparseVQ输出)
        """
        print("\n" + "="*60)
        print("开始提取残差...")
        print("="*60)
        
        all_residuals = []
        all_gt = []
        all_cond_pred = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(self.data_loader):
                if i >= num_batches:
                    break
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                
                # ✅ 关键：从D³U中提取条件网络的预测
                # 你的代码中条件网络是 SVQ (SparseVQ)
                cond_output = self.model.condition_net(batch_x)  # [B, pred_len, d_model]
                cond_pred = self.model.output_projection(cond_output)  # [B, pred_len, n_vars]
                
                # 真实值（取decoder部分）
                gt = batch_y[:, -self.model.pred_len:, :]  # [B, pred_len, n_vars]
                
                # 计算残差
                residual = gt - cond_pred
                
                all_residuals.append(residual.cpu().numpy())
                all_gt.append(gt.cpu().numpy())
                all_cond_pred.append(cond_pred.cpu().numpy())
                
                if (i + 1) % 10 == 0:
                    print(f"已处理 {i+1}/{num_batches} 批次...")
        
        # 合并数据
        self.residuals = np.concatenate(all_residuals, axis=0)
        self.ground_truth = np.concatenate(all_gt, axis=0)
        self.cond_predictions = np.concatenate(all_cond_pred, axis=0)
        
        print(f"\n✅ 提取完成！")
        print(f"   样本数: {self.residuals.shape[0]}")
        print(f"   预测长度: {self.residuals.shape[1]}")
        print(f"   变量数: {self.residuals.shape[2]}")
        print(f"   残差形状: {self.residuals.shape}")
        
        return self.residuals
    
    def basic_statistics(self):
        """计算残差的基础统计量"""
        print("\n" + "="*60)
        print("1. 基础统计量分析")
        print("="*60)
        
        results = {}
        n_vars = self.residuals.shape[2]
        
        for var_idx in range(n_vars):
            var_residuals = self.residuals[:, :, var_idx].flatten()
            
            results[f'Var_{var_idx}'] = {
                'Mean': np.mean(var_residuals),
                'Std': np.std(var_residuals),
                'Skewness': stats.skew(var_residuals),
                'Kurtosis': stats.kurtosis(var_residuals),
                'Min': np.min(var_residuals),
                'Max': np.max(var_residuals),
            }
        
        # 生成DataFrame
        df = pd.DataFrame(results).T
        print(df.to_string())
        
        # 保存CSV
        df.to_csv(self.report_dir / 'basic_statistics.csv')
        
        # 可视化
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        vars_list = list(results.keys())
        
        # 均值
        means = [results[v]['Mean'] for v in vars_list]
        axes[0, 0].bar(range(len(means)), means, color='steelblue')
        axes[0, 0].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_title('Mean of Residuals by Variable', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Variable Index')
        axes[0, 0].set_ylabel('Mean')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 标准差
        stds = [results[v]['Std'] for v in vars_list]
        axes[0, 1].bar(range(len(stds)), stds, color='orange')
        axes[0, 1].set_title('Std of Residuals by Variable', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Variable Index')
        axes[0, 1].set_ylabel('Std')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 偏度
        skews = [results[v]['Skewness'] for v in vars_list]
        axes[1, 0].bar(range(len(skews)), skews, color='green')
        axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[1, 0].set_title('Skewness (0=Normal Distribution)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Variable Index')
        axes[1, 0].set_ylabel('Skewness')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 峰度
        kurts = [results[v]['Kurtosis'] for v in vars_list]
        axes[1, 1].bar(range(len(kurts)), kurts, color='purple')
        axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[1, 1].set_title('Kurtosis (0=Normal, >0=Heavy-tailed)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Variable Index')
        axes[1, 1].set_ylabel('Kurtosis')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.fig_dir / 'basic_statistics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 图表已保存: {self.fig_dir / 'basic_statistics.png'}")
        
        return results
    
    def temporal_analysis(self):
        """分析残差在时间维度上的变化"""
        print("\n" + "="*60)
        print("2. 时间特性分析")
        print("="*60)
        
        # 计算每个时间步的统计量
        mean_over_time = np.mean(self.residuals, axis=(0, 2))  # [pred_len]
        std_over_time = np.std(self.residuals, axis=(0, 2))
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # 均值随时间变化
        axes[0].plot(mean_over_time, marker='o', linewidth=2, markersize=6, color='steelblue')
        axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[0].set_title('Residual Mean Over Prediction Horizon', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Time Step')
        axes[0].set_ylabel('Mean Residual')
        axes[0].grid(True, alpha=0.3)
        axes[0].fill_between(range(len(mean_over_time)), mean_over_time, 0, alpha=0.3)
        
        # 标准差随时间变化（不确定性增长）
        axes[1].plot(std_over_time, marker='s', linewidth=2, markersize=6, color='darkorange')
        axes[1].set_title('Residual Std Over Prediction Horizon (Uncertainty Growth)', 
                         fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Time Step')
        axes[1].set_ylabel('Std Residual')
        axes[1].grid(True, alpha=0.3)
        axes[1].fill_between(range(len(std_over_time)), std_over_time, 0, alpha=0.3, color='orange')
        
        plt.tight_layout()
        plt.savefig(self.fig_dir / 'temporal_patterns.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 计算不确定性增长率
        uncertainty_growth = std_over_time[-1] / std_over_time[0]
        print(f"\n📊 关键指标:")
        print(f"   初始不确定性 (第1步): {std_over_time[0]:.4f}")
        print(f"   最终不确定性 (第{len(std_over_time)}步): {std_over_time[-1]:.4f}")
        print(f"   不确定性增长率: {uncertainty_growth:.2f}x")
        
        if uncertainty_growth > 1.5:
            print(f"\n✅ 结论: 不确定性显著增长 → 强烈支持使用GroupedFiLM!")
        else:
            print(f"\n⚠️  结论: 不确定性增长有限 → 全局FiLM可能足够")
        
        print(f"✅ 图表已保存: {self.fig_dir / 'temporal_patterns.png'}")
        
        return mean_over_time, std_over_time, uncertainty_growth
    
    def frequency_analysis(self, sample_rate=1.0):
        """频域特性分析"""
        print("\n" + "="*60)
        print("3. 频域特性分析")
        print("="*60)
        
        var_idx = 0  # 选择第一个变量进行分析
        sample_residuals = self.residuals[:100, :, var_idx]
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # 绘制多个样本的功率谱
        for i in range(min(10, len(sample_residuals))):
            residual_seq = sample_residuals[i]
            fft_vals = fft(residual_seq)
            freqs = fftfreq(len(residual_seq), d=1/sample_rate)
            power = np.abs(fft_vals)**2
            
            positive_freqs = freqs[:len(freqs)//2]
            positive_power = power[:len(power)//2]
            
            axes[0].plot(positive_freqs, positive_power, alpha=0.5, linewidth=1)
        
        axes[0].set_title('Power Spectrum of Residuals (Multiple Samples)', 
                         fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Frequency')
        axes[0].set_ylabel('Power')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3)
        
        # 平均功率谱
        avg_power = np.mean([np.abs(fft(sample_residuals[i]))**2 
                            for i in range(len(sample_residuals))], axis=0)
        avg_power = avg_power[:len(avg_power)//2]
        positive_freqs = fftfreq(sample_residuals.shape[1], d=1/sample_rate)[:len(avg_power)]
        
        axes[1].plot(positive_freqs, avg_power, color='red', linewidth=3)
        axes[1].set_title('Average Power Spectrum', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Frequency')
        axes[1].set_ylabel('Average Power')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3)
        axes[1].fill_between(positive_freqs, avg_power, alpha=0.3, color='red')
        
        plt.tight_layout()
        plt.savefig(self.fig_dir / 'frequency_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 计算高低频能量占比
        low_freq_power = np.sum(avg_power[:len(avg_power)//10])
        high_freq_power = np.sum(avg_power[len(avg_power)//10:])
        total_power = low_freq_power + high_freq_power
        
        print(f"\n📊 频域能量分布:")
        print(f"   低频能量占比: {low_freq_power/total_power:.2%}")
        print(f"   高频能量占比: {high_freq_power/total_power:.2%}")
        
        if high_freq_power / total_power > 0.3:
            print(f"\n✅ 结论: 高频能量显著 → 强烈支持引入卷积层!")
        else:
            print(f"\n⚠️  结论: 低频能量主导 → Transformer可能已经足够")
        
        print(f"✅ 图表已保存: {self.fig_dir / 'frequency_analysis.png'}")
        
        return avg_power
    
    def smoothness_analysis(self):
        """局部平滑性分析（自相关）"""
        print("\n" + "="*60)
        print("4. 局部平滑性分析")
        print("="*60)
        
        max_lag = min(20, self.residuals.shape[1] - 1)
        autocorr = []
        
        for lag in range(1, max_lag + 1):
            corr_values = []
            for var_idx in range(self.residuals.shape[2]):
                var_data = self.residuals[:, :, var_idx]
                
                # 计算lag步自相关
                x1 = var_data[:, :-lag].flatten()
                x2 = var_data[:, lag:].flatten()
                
                if len(x1) > 0 and len(x2) > 0:
                    corr = np.corrcoef(x1, x2)[0, 1]
                    corr_values.append(corr)
            
            autocorr.append(np.mean(corr_values))
        
        # 可视化
        plt.figure(figsize=(12, 6))
        plt.plot(range(1, len(autocorr)+1), autocorr, marker='o', linewidth=2.5, 
                markersize=8, color='green')
        plt.axhline(0, color='red', linestyle='--', linewidth=2)
        plt.axhline(0.5, color='orange', linestyle=':', linewidth=2, label='Strong Correlation (0.5)')
        plt.title('Autocorrelation of Residuals', fontsize=14, fontweight='bold')
        plt.xlabel('Lag (Time Steps)')
        plt.ylabel('Autocorrelation Coefficient')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.fig_dir / 'autocorrelation.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n📊 自相关系数:")
        print(f"   Lag-1: {autocorr[0]:.3f}")
        print(f"   Lag-5: {autocorr[min(4, len(autocorr)-1)]:.3f}")
        print(f"   Lag-10: {autocorr[min(9, len(autocorr)-1)]:.3f}")
        
        if autocorr[0] > 0.5:
            print(f"\n✅ 结论: 高局部相关性 → 强烈支持卷积层!")
        elif autocorr[0] > 0.2:
            print(f"\n⚠️  结论: 中等局部相关性 → 卷积可能有帮助")
        else:
            print(f"\n⚠️  结论: 弱局部相关性 → PatchDN可能已经足够")
        
        print(f"✅ 图表已保存: {self.fig_dir / 'autocorrelation.png'}")
        
        return autocorr
    
    def distribution_comparison(self):
        """对比分布"""
        print("\n" + "="*60)
        print("5. 分布对比分析")
        print("="*60)
        
        var_idx = 0
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 真实值
        axes[0].hist(self.ground_truth[:, :, var_idx].flatten(), bins=50, 
                    alpha=0.7, color='blue', edgecolor='black')
        axes[0].set_title('Ground Truth Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Value')
        axes[0].set_ylabel('Frequency')
        axes[0].grid(True, alpha=0.3)
        
        # 条件预测
        axes[1].hist(self.cond_predictions[:, :, var_idx].flatten(), bins=50, 
                    alpha=0.7, color='orange', edgecolor='black')
        axes[1].set_title('Condition Prediction (SVQ) Distribution', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Value')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        # 残差
        axes[2].hist(self.residuals[:, :, var_idx].flatten(), bins=50, 
                    alpha=0.7, color='green', edgecolor='black')
        axes[2].axvline(0, color='red', linestyle='--', linewidth=3, label='Zero Mean')
        axes[2].set_title('Residual Distribution', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('Residual Value')
        axes[2].set_ylabel('Frequency')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.fig_dir / 'distribution_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 图表已保存: {self.fig_dir / 'distribution_comparison.png'}")
    
    def generate_report(self):
        """生成完整的分析报告"""
        print("\n" + "="*70)
        print(" "*15 + "D³U 残差统计特性分析报告")
        print("="*70)
        
        # 执行所有分析
        basic_stats = self.basic_statistics()
        mean_t, std_t, uncertainty_growth = self.temporal_analysis()
        power_spectrum = self.frequency_analysis()
        autocorr = self.smoothness_analysis()
        self.distribution_comparison()
        
        # 生成综合建议
        print("\n" + "="*70)
        print(" "*20 + "🎯 设计建议总结")
        print("="*70)
        
        recommendations = []
        
        # 判断卷积必要性
        if autocorr[0] > 0.5:
            recommendations.append("✅ [强烈推荐] 引入卷积层 - 残差具有高局部相关性")
        elif autocorr[0] > 0.2:
            recommendations.append("⚠️  [建议尝试] 引入卷积层 - 残差有一定局部相关性")
        else:
            recommendations.append("❌ [不推荐] 卷积层 - 残差局部相关性弱")
        
        # 判断GroupedFiLM必要性
        if uncertainty_growth > 1.5:
            recommendations.append(f"✅ [强烈推荐] GroupedFiLM - 不确定性增长显著({uncertainty_growth:.2f}x)")
        elif uncertainty_growth > 1.2:
            recommendations.append(f"⚠️  [建议尝试] GroupedFiLM - 不确定性有所增长({uncertainty_growth:.2f}x)")
        else:
            recommendations.append(f"❌ [不推荐] GroupedFiLM - 不确定性增长有限({uncertainty_growth:.2f}x)")
        
        # 判断分布特性
        avg_kurtosis = np.mean([v['Kurtosis'] for v in basic_stats.values()])
        if avg_kurtosis > 3:
            recommendations.append(f"✅ [需要] 更强表达能力 - 残差呈现重尾分布(峰度={avg_kurtosis:.2f})")
        
        print("\n" + "\n".join(recommendations))
        
        # 保存文本报告
        report_path = self.report_dir / 'analysis_summary.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("D³U 残差统计特性分析报告\n")
            f.write("="*70 + "\n\n")
            f.write(f"数据集信息:\n")
            f.write(f"  - 样本数: {self.residuals.shape[0]}\n")
            f.write(f"  - 预测长度: {self.residuals.shape[1]}\n")
            f.write(f"  - 变量数: {self.residuals.shape[2]}\n\n")
            f.write("关键指标:\n")
            f.write(f"  - Lag-1自相关: {autocorr[0]:.3f}\n")
            f.write(f"  - 不确定性增长率: {uncertainty_growth:.2f}x\n")
            f.write(f"  - 平均峰度: {avg_kurtosis:.2f}\n\n")
            f.write("设计建议:\n")
            f.write("\n".join(recommendations))
        
        print(f"\n✅ 完整报告已保存: {report_path}")
        print("="*70)
import sys
import os
from pathlib import Path

# ✅ 修正路径：添加项目根目录到Python路径
project_root = Path(__file__).resolve().parent.parent  # 向上两级到D3U/
sys.path.insert(0, str(project_root))

import torch
import argparse
from residual_analyzer import ResidualAnalyzer
from model9_NS_transformer.exp.exp_main import Exp_Main
from data_provider.data_factory import data_provider

def main():
    parser = argparse.ArgumentParser(description='D³U Residual Analysis')
    
    # 基础配置（从runner9_NS_transformer.py复制必要的参数）
    parser.add_argument('--model', type=str, default='SVQ', help='model name')
    parser.add_argument('--data', type=str, default='ETTm1', help='dataset name')
    parser.add_argument('--data_name', type=str, default='ETTm1', help='dataset name')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path')
    parser.add_argument('--data_path', type=str, default='ETTm1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M', help='forecasting task: M/S/MS')
    parser.add_argument('--target', type=str, default='OT', help='target feature')
    parser.add_argument('--freq', type=str, default='h', help='freq for time features')
    
    # 序列参数
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    
    # 模型架构参数（必须与训练时一致！）
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model_c', type=int, default=512, help='dimension of condition model')
    parser.add_argument('--n_heads_c', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers_c', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers_c', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=512, help='dimension of fcn')
    parser.add_argument('--factor_c', type=int, default=3, help='attn factor')
    parser.add_argument('--embed', type=str, default='timeF', help='time features encoding')
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    
    # 去噪模型参数
    parser.add_argument('--denoise_model', type=str, default='PatchDN', help='denoise model type')
    parser.add_argument('--patch_size', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='padding strategy')
    parser.add_argument('--d_model_d', type=int, default=512, help='dimension of denoise model')
    parser.add_argument('--n_heads_d', type=int, default=8, help='num of heads')
    parser.add_argument('--depth', type=int, default=1, help='depth')
    
    # SVQ参数
    parser.add_argument('--svq', type=int, default=1, help='use sparse vector quantized')
    parser.add_argument('--codebook_size', type=int, default=128, help='codebook size')
    parser.add_argument('--num_codebook', type=int, default=4, help='number of codebooks')
    parser.add_argument('--wFFN', type=int, default=1, help='use FFN layer')
    parser.add_argument('--sout', type=int, default=0, help='sparse linear for output')
    parser.add_argument('--individual', type=int, default=0, help='individual head')
    parser.add_argument('--revin', type=int, default=1, help='RevIN')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine')
    parser.add_argument('--subtract_last', type=int, default=0, help='subtract last')
    parser.add_argument('--length', type=int, default=96)
    
    # 扩散模型参数
    parser.add_argument('--timesteps', type=int, default=1000, help='diffusion timesteps')
    parser.add_argument('--sampling_timesteps', type=int, default=50, help='sampling timesteps')
    parser.add_argument('--parameterization', type=str, default="noise", help='parameterization')
    
    # 其他必要参数
    parser.add_argument('--distil', type=bool, default=True, help='distilling')
    parser.add_argument('--output_attention', action='store_true', help='output attention')
    parser.add_argument('--moving_avg', type=int, default=25, help='moving average window')
    
    # GPU设置
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu id')
    parser.add_argument('--use_multi_gpu', type=bool, default=False, help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0', help='device ids')
    
    # 分析相关参数
    parser.add_argument('--checkpoint', type=str, required=True, help='path to model checkpoint')
    parser.add_argument('--num_batches', type=int, default=50, help='number of batches to analyze')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--output_dir', type=str, default='./results/residual_analysis',
                       help='output directory for results')
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    
    args = parser.parse_args()
    
    # 设置GPU
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    if args.use_gpu:
        torch.cuda.set_device(args.gpu)
    
    print("\n" + "="*70)
    print(" "*20 + "D³U 残差分析工具")
    print("="*70)
    print(f"\n配置信息:")
    print(f"  数据集: {args.data}")
    print(f"  模型: {args.model}")
    print(f"  预测长度: {args.pred_len}")
    print(f"  检查点: {args.checkpoint}")
    print(f"  输出目录: {args.output_dir}")
    
    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')
    print(f"  计算设备: {device}")
    
    # 检查checkpoint是否存在
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"\n❌ 错误：找不到checkpoint文件！")
        print(f"   路径: {checkpoint_path.resolve()}")
        return
    
    # 加载模型
    print("\n正在加载模型...")
    try:
        exp = Exp_Main(args)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        exp.model.load_state_dict(checkpoint)
        exp.model.to(device)
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 加载数据
    print("正在加载数据...")
    try:
        _, test_loader = data_provider(args, 'test')
        print(f"✅ 数据加载成功，共 {len(test_loader)} 个批次")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return
    
    # 创建分析器
    analyzer = ResidualAnalyzer(
        model=exp.model,
        data_loader=test_loader,
        device=device,
        output_dir=args.output_dir
    )
    
    # 提取残差
    try:
        analyzer.extract_residuals(num_batches=args.num_batches)
    except Exception as e:
        print(f"❌ 残差提取失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 生成完整报告
    try:
        analyzer.generate_report()
    except Exception as e:
        print(f"❌ 报告生成失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*70)
    print("✅ 分析完成！请查看以下目录:")
    print(f"   图表: {Path(args.output_dir) / 'figures'}")
    print(f"   报告: {Path(args.output_dir) / 'reports'}")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()
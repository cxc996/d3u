
import argparse
import torch
from model9_NS_transformer.exp.exp_main import Exp_Main
import random
import numpy as np
import setproctitle
import time
from datetime import datetime


def format_duration(seconds):
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds - hours * 3600 - minutes * 60
    return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"

if __name__ == '__main__':
    setproctitle.setproctitle('D3U_thread')

    parser = argparse.ArgumentParser(description='D3U-Framework-for-Probabilistic-MTS-Forecastingg')

    # basic config
    parser.add_argument('--is_training', action='store_true', help='status')
    parser.add_argument('--model_id', type=str, default='ETTh2_96_192', help='model id')
    parser.add_argument('--model', type=str, default='PatchTST',
                        help='model name, options: [ns_Transformer, SVQ]')

    # data loader
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--data_name', type=str, default='custom', help='ETTh2')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh2.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    
    
    ##Model save path: checkpoints, pre-trained conditional network model save path: pretrain_checkpoints
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--pretrain_checkpoints', type=str, default='../../../pretrain_checkpoints/', help='location of condition model checkpoints')
     # CART related args
    parser.add_argument('--diffusion_config_dir', type=str, default='../../../model9_NS_transformer/configs/toy_8gauss.yml',
                        help='')
    
    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=192, help='prediction sequence length')

    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')

    ###Point Prediction Model
    #PatchTST
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')

    # NSformer
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[64, 64],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # Sparse-VQ
    parser.add_argument('--wFFN', type=int, default=1, help='use FFN layer')
    parser.add_argument('--svq', type=int, default=1, help='use sparse vector quantized')
    parser.add_argument('--codebook_size', type=int, default=128, help='codebook_size in sparse vector quantized')
    parser.add_argument('--sout', type=int, default=0, help='sparse linear for output')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--length', type=int, default=96)
    parser.add_argument('--num_codebook', type=int, default=4, help='number of codebooks in sparse vector quantized')
    
    # CycleNet parameters
    parser.add_argument('--cycle', type=int, default=24, help='cycle length for CycleNet (e.g., 24 for hourly, 168 for weekly)')
    parser.add_argument('--model_type', type=str, default='mlp', choices=['linear', 'mlp'], 
                        help='prediction head type for CycleNet: linear or mlp')
    parser.add_argument('--use_revin', action='store_true', default=True,
                        help='use RevIN (Reversible Instance Normalization) in CycleNet')
    # TimeXer 参数
     # TimeXer 参数
    parser.add_argument('--use_norm', type=int, default=1, help='use normalization in TimeXer; True 1 False 0')
    parser.add_argument('--task_name', type=str, default='long_term_forecast', 
                    help='task name for TimeXer')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length for TimeXer')
    
    ###Condition Network Model Parameter
    parser.add_argument('--d_model_c', type=int, default=512, help='dimension of condition_model')
    parser.add_argument('--n_heads_c', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers_c', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers_c', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor_c', type=int, default=3, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')



    parser.add_argument('--denoise_model', type=str, default='PatchDN', help='denoise_model')

    #####PatchDN
    parser.add_argument('--patch_size', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--depth', type=int, default=1, help='depth')
    parser.add_argument('--d_model_d', type=int, default=512, help='dimension of denoise model')
    parser.add_argument('--n_heads_d', type=int, default=8, help='num of heads')


   ####Unet
    parser.add_argument('--ddpm_inp_embed', type=int, default=256)
    parser.add_argument('--ddpm_dim_diff_steps', type=int, default=256)
    parser.add_argument('--ddpm_channels_conv', type=int, default=256)
    parser.add_argument('--ddpm_channels_fusion_I', type=int, default=256)
    parser.add_argument('--ddpm_layers_inp', type=int, default=5)
    parser.add_argument('--ddpm_layers_I', type=int, default=5)
    parser.add_argument('--ddpm_layers_II', type=int, default=5)
    parser.add_argument('--cond_ddpm_num_layers', type=int, default=5)
    parser.add_argument('--cond_ddpm_channels_conv', type=int, default=64)



    #decomposition
    parser.add_argument('--decomposition', action='store_true', help='decomposition')
    parser.add_argument('--kernel_size', type=int, default=15, help='kernel_size length')
    parser.add_argument('--fourier_factor', type=float, default=1.0, help='factor in computing `top_k`')


    # optimization
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=200, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')  # 32
    parser.add_argument('--test_batch_size', type=int, default=8, help='batch size of train input data')  # 32
    parser.add_argument('--patience', type=int, default=15, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate for diffusion model')
    parser.add_argument('--des', type=str, default='Exp', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=1, help='gpu')
    parser.add_argument('--use_multi_gpu', type=bool, default=False, help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')




    # Some args for Ax (all about diffusion part)
    parser.add_argument('--timesteps', type=int, default=1000, help='')
    parser.add_argument('--sampling_timesteps', type=int, default=50, help='')
    parser.add_argument('--fastsample', action='store_true', help='')
    parser.add_argument('--type_sampler', type=str, default='None', help='loss function')  
    parser.add_argument('--DPMsolver_step', type=int, default=20, help='')
    parser.add_argument('--eta', type=float, default=1, help='')
    parser.add_argument('--parameterization', type=str, default="noise", help='')
    parser.add_argument('--bias', action='store_true', help='')
    parser.add_argument('--use_pretraining_condition', action='store_true', help='')



    #rebuttal study
    parser.add_argument('--cond_pred_model_requires_grad', action='store_true', help='') #对应实验微调
    parser.add_argument('--from_scrach', action='store_true', help='')#对应实验 从0开始训练
    parser.add_argument('--scrach_10_stop', action='store_true', help='')#对应实验 从0开始训练
    parser.add_argument('--bias_y_0', action='store_true', help='') #对应实验 条件模型建模T+S,扩散模型建模残差
    
    #------------
    parser.add_argument('--use_residual', type=int, default=1, 
                   help='whether to use residual learning (1) or direct prediction (0)')
    parser.add_argument('--eval_point_only', type=int, default=0,
                   help='1: only evaluate point model; 0: full D3U+FM evaluation')
     # 新增：流匹配相关参数
    # 新增：流匹配相关参数
    parser.add_argument('--use_flow_matching', action='store_true',
                       help='use Flow Matching instead of Diffusion Model')
    parser.add_argument('--fm_sigma_min', type=float, default=0.001,
                       help='minimum noise level for flow matching')
    parser.add_argument('--fm_sigma_max', type=float, default=0.1,  # ← 新增
                       help='maximum noise level for flow matching')
    parser.add_argument('--fm_recon_weight', type=float, default=0.5,  # ← 新增
                       help='weight for reconstruction loss in flow matching')
    parser.add_argument('--fm_ode_steps', type=int, default=10,
                       help='number of ODE steps for flow matching sampling')
    parser.add_argument('--fm_ode_method', type=str, default='euler', choices=['euler', 'rk4'],
                       help='ODE solver method: euler or rk4')
    parser.add_argument('--fm_n_samples', type=int, default=20,
                       help='number of samples for flow matching inference')
    parser.add_argument('--fm_n_samples_depart', type=int, default=1,
                       help='number of departure samples for flow matching')
    
        # ← 新增：添加噪声控制参数
    parser.add_argument('--fm_add_noise', dest='fm_add_noise', action='store_true',
                    help='inject additional stochastic noise during FM ODE integration')
    parser.add_argument('--no_fm_add_noise', dest='fm_add_noise', action='store_false',
                    help='disable additional stochastic noise during FM ODE integration')
    parser.set_defaults(fm_add_noise=False)
    parser.add_argument('--fm_init_noise_scale', type=float, default=0.0,
                    help='extra initial-noise scale when fm_add_noise is enabled')
    parser.add_argument('--fm_step_noise_scale', type=float, default=1.0,
                    help='extra per-step noise scale when fm_add_noise is enabled')
    
    # ===== SDE参数（参考TimeFlow）=====
    parser.add_argument('--fm_use_sde', action='store_true', default=False,
                    help='use SDE (Stochastic Differential Equation) instead of ODE in flow matching')
    parser.add_argument('--fm_sde_noise', type=float, default=0.1,
                    help='SDE diffusion noise strength (TimeFlow default: 0.1)')
    
    # ===== 确定性预测参数 =====
    parser.add_argument('--fm_deterministic', type=int, default=0,
                       help='use deterministic prediction (0: stochastic, 1: deterministic for fair comparison)')
    # ✅ 添加条件损失权重参数
    parser.add_argument('--cond_loss_weight', type=float, default=0.1, help='weight for condition prediction loss')

    # ===== Conditional-Prior Whitened Residual FM =====
    parser.add_argument('--use_cond_prior_flow', action='store_true', default=False,
                       help='enable conditional-prior whitened residual flow matching')
    parser.add_argument('--prior_hidden', type=int, default=128,
                       help='hidden size for prior scale head')
    parser.add_argument('--prior_sigma_floor', type=float, default=0.03,
                       help='minimum predicted sigma for conditional prior')
    parser.add_argument('--prior_sigma_ceiling', type=float, default=5.0,
                       help='maximum predicted sigma for conditional prior; <=0 disables clamp')
    parser.add_argument('--prior_loss_weight', type=float, default=0.05,
                       help='weight for conditional prior nll regularization')
    parser.add_argument('--point_loss_weight', type=float, default=0.1,
                       help='weight for condition point prediction loss in joint training')
    parser.add_argument('--fm_use_weighted_loss', action='store_true', default=False,
                       help='use horizon-aware weighted losses in flow matching')
    parser.add_argument('--fm_horizon_weight_lambda', type=float, default=0.0,
                       help='strength of linear horizon weighting')


    # ===== MoM (Mixture of Moments) 专用参数 =====
    parser.add_argument('--use_parallel_mom', type=int, default=0,
                       help='use parallel MoM (Mixture of Moments) for testing')
    parser.add_argument('--mom_K', type=int, default=20,
                       help='number of samples in MoM ensemble')
    parser.add_argument('--mom_n_steps', type=int, default=30,
                       help='number of ODE steps for each MoM sample')
    parser.add_argument('--mom_use_median', type=int, default=1,
                       help='use median aggregation in MoM (1) or mean (0)')
    parser.add_argument('--mom_num_groups', type=int, default=2,
                       help='number of parallel groups for MoM computation')
    # ===== TASC-FM 专用参数 =====
    parser.add_argument('--use_tasc', action='store_true',
                       help='use TASC (Time-Aware Scale-Adaptive Conditioning) in Flow Matching')
    parser.add_argument('--tasc_d_model', type=int, default=128,
                       help='hidden dimension for TASC velocity network')
    parser.add_argument('--tasc_n_heads', type=int, default=4,
                       help='number of attention heads in TASC Transformer')
    parser.add_argument('--tasc_n_layers', type=int, default=4,
                       help='number of Transformer layers in TASC')
    parser.add_argument('--tasc_d_ff', type=int, default=512,
                       help='feed-forward dimension in TASC')
    parser.add_argument('--tasc_d_time', type=int, default=64,
                       help='dimension of time embedding in TASC')
    parser.add_argument('--tasc_agg_method', type=str, default='attention',
                       choices=['attention', 'mean', 'learned'],
                       help='condition aggregation method: attention, mean, or learned')
    
    # ✅ 添加 verbose 参数
    parser.add_argument('--verbose', action='store_true', default=False,
                       help='print detailed debugging information during training/testing')
    
    args = parser.parse_args()

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.seed == -1:
        fix_seed = np.random.randint(2147483647)
    else:
        fix_seed = args.seed

    print('Using seed:', fix_seed)

    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    if args.use_gpu:
        if args.use_multi_gpu:
            args.devices = args.devices.replace(' ', '')
            device_ids = args.devices.split(',')
            args.device_ids = [int(id_) for id_ in device_ids]
            args.gpu = args.device_ids[0]
        else:
            torch.cuda.set_device(args.gpu)

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            setting = '{}_ts{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.decomposition,
                args.use_residual,
                'FM' if args.use_flow_matching else 'DDPM',  # ← 新增：区分模型类型
                args.timesteps if not args.use_flow_matching else args.fm_ode_steps,  # ← 新增
                args.timesteps,
                args.denoise_model,
                args.model_id,
                args.model,
                args.data_name,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model_c,
                args.n_heads_c,
                args.e_layers_c,
                args.d_layers_c,
                args.d_ff,
                args.factor_c,
                args.embed,
                args.distil,
                args.des, ii)

            run_start = time.time()
            run_start_dt = datetime.now()
            print(f"[TIME] Run {ii + 1}/{args.itr} Start: {run_start_dt.strftime('%Y-%m-%d %H:%M:%S')}")

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            # exp.test_cond(setting)
            exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)

            run_total = time.time() - run_start
            run_end_dt = datetime.now()
            print(f"[TIME] Run {ii + 1}/{args.itr} End: {run_end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"[TIME] Run {ii + 1}/{args.itr} Total: {run_total:.3f}s ({format_duration(run_total)})")

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_ts{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                                                                                                      args.decomposition,
                                                                                                      args.use_residual,
                                                                                                      'FM' if args.use_flow_matching else 'DDPM',  # ← 新增：区分模型类型
                                                                                                      args.timesteps if not args.use_flow_matching else args.fm_ode_steps,  # ← 新增
                                                                                                      args.timesteps,
                                                                                                      args.denoise_model,
                                                                                                      args.model_id,
                                                                                                      args.model,
                                                                                                      args.data_name,
                                                                                                      args.features,
                                                                                                      args.seq_len,
                                                                                                      args.label_len,
                                                                                                      args.pred_len,
                                                                                                      args.d_model_c,
                                                                                                      args.n_heads_c,
                                                                                                      args.e_layers_c,
                                                                                                      args.d_layers_c,
                                                                                                      args.d_ff,
                                                                                                      args.factor_c,
                                                                                                      args.embed,
                                                                                                      args.distil,
                                                                                                      args.des, ii)

        run_start = time.time()
        run_start_dt = datetime.now()
        print(f"[TIME] Test-Only Run Start: {run_start_dt.strftime('%Y-%m-%d %H:%M:%S')}")

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        run_total = time.time() - run_start
        print(f"[TIME] Test-Only Run Total: {run_total:.3f}s ({format_duration(run_total)})")
        torch.cuda.empty_cache()

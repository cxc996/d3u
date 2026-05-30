
from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping
from utils.metrics import metric, calc_quantile_CRPS_sum, calc_quantile_CRPS_sum_v2
from model9_NS_transformer.exp.exp_basic import Exp_Basic
from model9_NS_transformer.diffusion_models import diffuMTS
from model9_NS_transformer.diffusion_models.diffusion_utils import *
from torch import optim
from model9_NS_transformer.samplers.dpm_sampler import DPMSolverSampler
from multiprocessing import Pool
from layers.Decompose import moving_avg
from layers.Decompose import series_decomp, FourierLayer
import warnings
import numpy as np
import torch
import torch.nn as nn
import os
import time
import gc
import math
import CRPS.CRPS as pscore
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        
def ccc(id, pred, true):
    res_box = np.zeros(len(true))
    for i in range(len(true)):
        res = pscore(pred[i], true[i]).compute()
        res_box[i] = res[0]
    return res_box


def log_normal(x, mu, var):
    """Logarithm of normal distribution with mean=mu and variance=var"""
    eps = 1e-8
    if eps > 0.0:
        var = var + eps
    return 0.5 * torch.mean(
        np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)


def calculate_crps_sum_worker(args):
    pred, true = args
    p_in = np.sum(pred, axis=-1).T
    t_in = np.sum(true, axis=-1).reshape(-1)
    crps = ccc(8, p_in, t_in)
    return crps.mean()


def calculate_crps_worker(args):
    pred, true = args
    p_in = pred.transpose(1, 0, 2)
    t_in = true
    all_res = []
    for i in range(pred.shape[-1]):
        crps = ccc(8, p_in[:, :, i], t_in[:, i])
        all_res.append(crps)
    all_res = np.array(all_res)
    if isinstance(all_res, np.ndarray):
        return np.mean(all_res, axis=0).mean()
    else:
        return all_res


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        # 第1步：定义关键属性（必须在super之前）
        self.use_residual = bool(args.use_residual)
        self.use_flow_matching = getattr(args, 'use_flow_matching', False)
        
        # 第2步：调用父类初始化
        super(Exp_Main, self).__init__(args)
        
        # 第3步：初始化其他组件
        self.moving_avg = moving_avg(7, stride=1)
        self.decomp = series_decomp(kernel_size=15)
        self.seasonal = FourierLayer(d_model=128, factor=1)
        
        # 第4步：打印配置信息
        print('=' * 60)
        print('[CONFIG] Experiment Configuration')
        print('=' * 60)
        print(f'[CONFIG] Model Type: {"Flow Matching" if self.use_flow_matching else "Diffusion Model"}')
        print(f'[CONFIG] use_residual: {self.use_residual}')
        print(f'[CONFIG] Prediction Mode: {"Residual Learning" if self.use_residual else "Direct Prediction"}')
        if self.use_flow_matching:
            print(f'[CONFIG] FM ODE Steps: {args.fm_ode_steps}')
            print(f'[CONFIG] FM ODE Method: {args.fm_ode_method}')
            print(f'[CONFIG] FM Sigma Min: {args.fm_sigma_min}')
        else:
            print(f'[CONFIG] DDPM Timesteps: {args.timesteps}')
            print(f'[CONFIG] DDPM Sampler: {args.type_sampler}')
        print('=' * 60)

    def _build_model(self):
        # 根据use_flow_matching选择模型
        if self.use_flow_matching:
            print('[INFO] Building Flow Matching Model...')
            from model9_NS_transformer.flow_models.flow_matching import FlowMatchingWrapper
            model = FlowMatchingWrapper(self.args).float()
        else:
            print('[INFO] Building Diffusion Model...')
            model = diffuMTS.Model(self.args).float()

        cond_pred_model = self.cond_model_dict[self.args.model].Model(self.args).float()
        condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.model)
        
        if self.args.decomposition:
            best_condition_model_path = condition_path + '/' + str('decomposition') + '/' + self.args.data_name + '/' + str(
                self.args.pred_len) + '/' + 'checkpoint.pth'
        else:
            best_condition_model_path = condition_path + '/' + str('all') + '/' + self.args.data_name + '/' + str(
                self.args.pred_len) + '/' + 'checkpoint.pth'
        
        print(best_condition_model_path)

        if self.args.from_scrach == False:
            cond_pred_model.load_state_dict(torch.load(best_condition_model_path, map_location=self.device))
            
            if self.args.cond_pred_model_requires_grad:
                for param in cond_pred_model.parameters():
                    param.requires_grad = True
            else:
                for param in cond_pred_model.parameters():
                    param.requires_grad = False

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
            cond_pred_model = nn.DataParallel(cond_pred_model, device_ids=self.args.device_ids)

        return model, cond_pred_model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self, mode='Model'):
        if mode == 'Model':
            model_optim = optim.Adam([{'params': self.model.parameters()}, {'params': self.cond_pred_model.parameters()}],
                                     lr=self.args.learning_rate)
        else:
            model_optim = None
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        self.cond_pred_model.eval()
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                if not torch.isfinite(batch_x).all() or not torch.isfinite(batch_y).all():
                    print(
                        f"⚠️ NaN/Inf detected in validation/test input at batch {i}; "
                        "skipping this batch."
                    )
                    continue

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                y_T_mean, _, enc_out = self.cond_pred_model(batch_x, None, dec_inp, None)
                
                if self.args.use_pretraining_condition:
                    enc_out = y_T_mean

                batch_y = batch_y[:, -self.args.pred_len:, :]
                
                # 根据use_residual决定训练目标
                if self.use_residual:
                    if self.args.bias:
                        y_0 = batch_y - y_T_mean
                        if self.args.bias_y_0:
                            res, trend = self.decomp(batch_y)
                            seasonal = self.seasonal(res)
                            y_0 = res - seasonal
                    else:
                        y_0 = batch_y
                else:
                    y_0 = batch_y

                # ===== 修改开始：Flow Matching 验证 =====
                if self.use_flow_matching:
                    # 流匹配验证
                    if self.use_residual:
                        x0 = torch.zeros_like(batch_y)
                        x1 = y_0
                    else:
                        x0 = y_T_mean
                        x1 = y_0
                    
                    n = batch_x.size(0)
                    t_flow = torch.rand(n, device=self.device)
                    
                    # ← 修改：接收 loss_dict
                    if hasattr(self.model, 'flow_model'):
                        pred_velocity, target_velocity, loss_dict = self.model.flow_model(x1, x0, t_flow, enc_out)
                    else:
                        pred_velocity, target_velocity, loss_dict = self.model.module.flow_model(x1, x0, t_flow, enc_out)
                    
                    # ← 修改：使用组合损失
                    loss = loss_dict['total_loss']
                # ===== 修改结束 =====
                    
                else:
                    # 扩散模型验证（保持不变）
                    n = batch_x.size(0)
                    t = torch.randint(low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)).to(self.device)
                    t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n]
                    
                    e = torch.randn_like(y_0).to(self.device)
                    y_t = self.model.q_sample(y_0, t, noise=e)
                    output = self.model(y_t, t, enc_out)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    output = output[:, -self.args.pred_len:, f_dim:]

                    if self.args.parameterization == "noise":
                        target = e
                    elif self.args.parameterization == "x_start":
                        target = y_0

                    loss = criterion(output, target)

                loss = loss.detach().cpu()
                if not torch.isfinite(loss):
                    print(f"⚠️ NaN/Inf detected in validation/test loss at batch {i}; skipping.")
                    continue
                total_loss.append(loss)
        
        if len(total_loss) == 0:
            return float("nan")
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.data)

        if not os.path.exists(path):
            os.makedirs(path)
        if not os.path.exists(condition_path):
            os.makedirs(condition_path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        
        # ===== 改进 1: 使用余弦退火学习率 =====
        scheduler = CosineAnnealingWarmRestarts(
            model_optim, 
            T_0=10,            # 每10个epoch重启
            T_mult=2,          # 周期倍增
            eta_min=1e-6
        )
        
        criterion = self._select_criterion()
        
        # ===== 改进 2: Gradient Clipping =====
        max_grad_norm = 1.0
        
        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            if self.args.scrach_10_stop:
                if epoch == 10:
                    for param in self.cond_pred_model.parameters():
                        param.requires_grad = False
            
            epoch_time = time.time()
            iter_count = 0
            train_loss = []
            
            self.model.train()
            self.cond_pred_model.train()
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                y_T_mean, _, enc_out = self.cond_pred_model(batch_x, None, dec_inp, None)
                
                if self.args.use_pretraining_condition:
                    enc_out = y_T_mean

                batch_y = batch_y[:, -self.args.pred_len:, :]
                
                # 根据use_residual决定训练目标
                if self.use_residual:
                    if self.args.bias:
                        y_0 = batch_y - y_T_mean
                        if self.args.bias_y_0:
                            res, trend = self.decomp(batch_y)
                            seasonal = self.seasonal(res)
                            y_0 = res - seasonal
                    else:
                        y_0 = batch_y
                else:
                    y_0 = batch_y

                # # ===== Flow Matching 训练 =====
                # if self.use_flow_matching:
                #     # 流匹配训练
                #     if self.use_residual:
                #         x0 = torch.zeros_like(batch_y)
                #         x1 = y_0
                #     else:
                #         x0 = y_T_mean
                #         x1 = y_0
                    
                #     n = batch_x.size(0)
                #     t_flow = torch.rand(n, device=self.device)
                    
                #     # 接收 loss_dict
                #     if hasattr(self.model, 'flow_model'):
                #         pred_velocity, target_velocity, loss_dict = self.model.flow_model(x1, x0, t_flow, enc_out)
                #     else:
                #         pred_velocity, target_velocity, loss_dict = self.model.module.flow_model(x1, x0, t_flow, enc_out)
                    
                #     # 使用组合损失
                #     loss = loss_dict['total_loss']
                    
                #     # ===== 改进 3: 详细的损失监控 =====
                #     if (i + 1) % 100 == 0:
                #         print("\titers: {0}, epoch: {1} | total_loss: {2:.7f} | v_loss: {3:.7f} | r_loss: {4:.7f} | v_reg: {5:.7f}".format(
                #             i + 1, epoch + 1, 
                #             loss.item(), 
                #             loss_dict['velocity_loss'],
                #             loss_dict['recon_loss'],
                #             loss_dict['avg_sigma']))
                #         speed = (time.time() - time_now) / iter_count
                #         left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                #         print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                #         iter_count = 0
                #         time_now = time.time()
                # ===== Flow Matching 训练 =====
                if self.use_flow_matching:
                    # 流匹配训练
                    if self.use_residual:
                        x0 = torch.zeros_like(batch_y)
                        x1 = y_0
                    else:
                        x0 = y_T_mean
                        x1 = y_0
                    
                    n = batch_x.size(0)
                    t_flow = torch.rand(n, device=self.device)
                    
                    # 接收 loss_dict
                    if hasattr(self.model, 'flow_model'):
                        pred_velocity, target_velocity, loss_dict = self.model.flow_model(x1, x0, t_flow, enc_out)
                    else:
                        pred_velocity, target_velocity, loss_dict = self.model.module.flow_model(x1, x0, t_flow, enc_out)
                    
                    # 使用组合损失
                    loss = loss_dict['total_loss']
                    
                    # ===== 修复：打印 avg_sigma 而不是 v_reg =====
                    if (i + 1) % 100 == 0:
                        print("\titers: {0}, epoch: {1} | total_loss: {2:.7f} | v_loss: {3:.7f} | r_loss: {4:.7f} | sigma: {5:.4f}".format(
                            i + 1, epoch + 1, 
                            loss.item(), 
                            loss_dict['velocity_loss'],
                            loss_dict['recon_loss'],
                            loss_dict['avg_sigma']))
                        speed = (time.time() - time_now) / iter_count
                        left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                        print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                        iter_count = 0
                        time_now = time.time()        
                else:
                    # 扩散模型训练（保持不变）
                    n = batch_x.size(0)
                    t = torch.randint(low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)).to(self.device)
                    t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n].to(self.device)
                    
                    e = torch.randn_like(y_0).to(self.device)
                    y_t = self.model.q_sample(y_0, t, noise=e)
                    output = self.model(y_t, t, enc_out)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    output = output[:, -self.args.pred_len:, f_dim:]

                    if self.args.parameterization == "noise":
                        target = e
                    elif self.args.parameterization == "x_start":
                        target = y_0
                    
                    loss = (target - output).square().mean()

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0 and not self.use_flow_matching:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    # ===== 改进 4: 添加梯度裁剪 =====
                    scaler.unscale_(model_optim)
                    torch.nn.utils.clip_grad_norm_(
                        list(self.model.parameters()) + list(self.cond_pred_model.parameters()),
                        max_grad_norm
                    )
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    # ===== 改进 5: 添加梯度裁剪 =====
                    torch.nn.utils.clip_grad_norm_(
                        list(self.model.parameters()) + list(self.cond_pred_model.parameters()),
                        max_grad_norm
                    )
                    model_optim.step()
                
                # ===== 改进 6: 更新学习率调度器 =====
                scheduler.step(epoch + i / train_steps)

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f}  Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))

            early_stopping(vali_loss, self.model, path)
            
            # 同时保存Condition Model到pretrain_checkpoints (用于后续训练)
            if self.args.from_scrach:
                pretrain_save_path = os.path.join(
                    self.args.pretrain_checkpoints, 
                    self.args.model,
                    'decomposition' if self.args.decomposition else 'all',
                    self.args.data_name,
                    str(self.args.pred_len)
                )
                if not os.path.exists(pretrain_save_path):
                    os.makedirs(pretrain_save_path)
                
                # 保存condition model的权重
                pretrain_model_path = os.path.join(pretrain_save_path, 'checkpoint.pth')
                torch.save(self.cond_pred_model.state_dict(), pretrain_model_path)
                print(f'[INFO] Condition Model saved to: {pretrain_model_path}')

            if math.isnan(train_loss):
                break

            if early_stopping.early_stop:
                print("Early stopping")
                break

        return self.model

    def calculate_batch_crps(self, pred, true):
        """计算单个批次的 CRPS并行化处理"""
        pool = Pool(processes=32)
        crps_values = pool.map(calculate_crps_worker, zip(pred, true))
        pool.close()
        pool.join()
        batch_crps = np.sum(crps_values)
        return batch_crps

    def test(self, setting, test=0, benchmark_only=False):
        def exact_y_0(config, config_diff, y_tile_seq):
            """Store generated y from a mini-batch to the array of corresponding time step."""
            y_0 = y_tile_seq.reshape(-1, int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart),
                                     config.pred_len, config.c_out)
            return y_0

        test_data, test_loader = self._get_data(flag='test')
        
        if test:
            print('loading model')
            self.model.load_state_dict(
                torch.load(os.path.join('checkpoints/' + setting, 'checkpoint.pth'), map_location=self.device))
            
            condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.model)
            if self.args.decomposition:
                best_condition_model_path = condition_path + '/' + str('decomposition') + '/' + self.args.data_name + '/' + str(
                    self.args.pred_len) + '/' + 'checkpoint.pth'
            else:
                best_condition_model_path = condition_path + '/' + str('all') + '/' + self.args.data_name + '/' + str(
                    self.args.pred_len) + '/' + 'checkpoint.pth'
       
            print(best_condition_model_path)
            
            self.cond_pred_model.load_state_dict(torch.load(best_condition_model_path, map_location=self.device))
            self.cond_pred_model = self.cond_pred_model.to(self.device)
        
        benchmark_only = bool(benchmark_only)
        bench_warmup = max(0, int(getattr(self.args, 'bench_warmup', 20)))
        bench_max_steps = int(getattr(self.args, 'bench_max_steps', 100))
        bench_skip_last = bool(int(getattr(self.args, 'bench_skip_last', 1)))
        bench_sync_cuda = bool(int(getattr(self.args, 'bench_sync_cuda', 1)))
        use_cuda_timing = bench_sync_cuda and self.args.use_gpu and torch.cuda.is_available()

        if benchmark_only:
            print('[BENCHMARK] Running pure inference benchmark mode.')
            print('[BENCHMARK] Metrics/CRPS computation is skipped.')
            print(f'[BENCHMARK] warmup={bench_warmup}, max_steps={bench_max_steps}, '
                  f'skip_last={int(bench_skip_last)}, sync_cuda={int(use_cuda_timing)}')

        preds = [] if not benchmark_only else None
        trues = [] if not benchmark_only else None
        folder_path = '../test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        minibatch_sample_start = time.time()

        self.model.eval()
        self.cond_pred_model.eval()
        
        # 只在使用扩散模型时初始化sampler
        if not self.use_flow_matching:
            self.sampler = DPMSolverSampler(self.model, self.device, self.args.parameterization)
        
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0.0
        sum_crps = 0.0
        bench_latencies_ms = []
        bench_total_samples = 0

        if benchmark_only and self.args.use_gpu and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                if not torch.isfinite(batch_x).all() or not torch.isfinite(batch_y).all():
                    print(
                        f"⚠️ NaN/Inf detected in test input at batch {i}; "
                        "skipping this batch."
                    )
                    continue

                if benchmark_only and bench_skip_last and i == len(test_loader) - 1:
                    if int(batch_x.shape[0]) != int(self.args.test_batch_size):
                        print(f"[BENCHMARK] Skipping last incomplete batch at step {i}: "
                              f"size={batch_x.shape[0]}, expected={self.args.test_batch_size}")
                        continue

                can_time_batch = (
                    benchmark_only
                    and i >= bench_warmup
                    and (bench_max_steps <= 0 or len(bench_latencies_ms) < bench_max_steps)
                )
                if can_time_batch and use_cuda_timing:
                    torch.cuda.synchronize(self.device)
                infer_t0 = time.perf_counter() if can_time_batch else None

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
 
                y_T_mean, _, enc_out = self.cond_pred_model(batch_x, None, dec_inp, None)

                gen_y_box = []
                gen_y_bias_box = []
                
                # ===== 关键修复：Flow Matching使用sample_multiple，Diffusion保持原逻辑 =====
                if self.use_flow_matching:
                    # Flow Matching: 使用 sample_multiple 一次性生成所有样本
                    n_samples = getattr(self.args, 'fm_n_samples', 50)
                    
                    # 准备初始状态
                    if self.use_residual:
                        x0_base = torch.zeros_like(y_T_mean)
                    else:
                        x0_base = y_T_mean
                    
                    # 使用 sample_multiple 生成多个样本（关键修复）
                    if hasattr(self.model, 'flow_model'):
                        all_samples = self.model.flow_model.sample_multiple(
                            x0_base, enc_out,
                            n_samples=n_samples,
                            method=self.args.fm_ode_method,
                            add_noise=True  # 关键：启用噪声确保样本多样性
                        )
                    else:
                        all_samples = self.model.module.flow_model.sample_multiple(
                            x0_base, enc_out,
                            n_samples=n_samples,
                            method=self.args.fm_ode_method,
                            add_noise=True
                        )
                    
                    # all_samples: [n_samples, B, T, D]
                    # 转换为原始格式: [B, n_samples, T, D]
                    all_samples = all_samples.transpose(0, 1)
                    
                    if self.use_residual:
                        # 残差模式：加上均值
                        y_bias = all_samples  # 残差部分
                        y_final = all_samples + y_T_mean.unsqueeze(1)  # 加上均值
                    else:
                        # 直接预测模式
                        y_bias = all_samples
                        y_final = all_samples
                    
                    gen_y_bias_box.append(y_bias.cpu().numpy())
                    gen_y_box.append(y_final.cpu().numpy())
                    
                else:
                    # Diffusion Model: 保持原有循环逻辑
                    n_samples_depart = self.model.diffusion_config.testing.n_z_samples_depart
                    
                    for _ in range(n_samples_depart):
                        repeat_n = int(
                            self.model.diffusion_config.testing.n_z_samples / self.model.diffusion_config.testing.n_z_samples_depart)

                        # sample
                        x_tile = batch_x.repeat(repeat_n, 1, 1, 1)
                        x_tile = x_tile.transpose(0, 1).flatten(0, 1).to(self.device)
                        
                        enc_out_tile = enc_out.repeat(repeat_n, 1, 1, 1, 1)
                        enc_out_tile = enc_out_tile.transpose(0, 1).flatten(0, 1).to(self.device)

                        y_T_mean_tile = y_T_mean.repeat(repeat_n, 1, 1, 1)
                        y_T_mean_tile = y_T_mean_tile.transpose(0, 1).flatten(0, 1).to(self.device)

                        y_shape = (x_tile.shape[0], self.args.pred_len, x_tile.shape[-1])
                        
                        if self.args.use_pretraining_condition:
                            enc_out_tile = y_T_mean_tile

                        # 扩散模型采样
                        if self.args.type_sampler == "none":
                            y_tile_seq = self.model.p_sample_loop(y_T_mean_tile, enc_out_tile, y_shape)
                        elif self.args.type_sampler == "DDIM":
                            y_tile_seq = self.model.fast_sample(y_T_mean_tile, enc_out_tile, y_shape, self.args.eta)
                        elif self.args.type_sampler == "DPM_solver":
                            y_tile_seq = self.sampler.sample(
                                S=self.args.DPMsolver_step,
                                conditioning=enc_out_tile,
                                shape=y_shape,
                                verbose=False,
                                unconditional_guidance_scale=1.0,
                                unconditional_conditioning=None,
                                eta=0.,
                                x_T=None
                            )
                        
                        y_tile_bias = y_tile_seq
                        
                        if self.args.bias:
                            y_tile_seq = y_tile_seq + y_T_mean_tile

                        gen_y_bias = exact_y_0(config=self.model.args, config_diff=self.model.diffusion_config,
                                              y_tile_seq=y_tile_bias)
                        gen_y = exact_y_0(config=self.model.args, config_diff=self.model.diffusion_config,
                                         y_tile_seq=y_tile_seq)

                        gen_y_bias_box.append(gen_y_bias.cpu().numpy())
                        gen_y_box.append(gen_y.cpu().numpy())

                outputs = np.concatenate(gen_y_box, axis=1)

                if can_time_batch:
                    if use_cuda_timing:
                        torch.cuda.synchronize(self.device)
                    elapsed_ms = (time.perf_counter() - infer_t0) * 1000.0
                    bench_latencies_ms.append(elapsed_ms)
                    bench_total_samples += int(batch_x.shape[0])
                    if len(bench_latencies_ms) % 10 == 0:
                        print(f"[BENCHMARK] timed_batches={len(bench_latencies_ms)} "
                              f"last_latency_ms={elapsed_ms:.3f}")

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                if not np.isfinite(pred).all() or not np.isfinite(true).all():
                    print(
                        f"⚠️ NaN/Inf detected in test batch {i}; "
                        f"pred finite={np.isfinite(pred).all()}, true finite={np.isfinite(true).all()}. "
                        "Skipping this batch for metrics."
                    )
                    continue

                if benchmark_only:
                    del outputs
                    gc.collect()
                    if bench_max_steps > 0 and len(bench_latencies_ms) >= bench_max_steps:
                        break
                    continue

                batch_crps = self.calculate_batch_crps(pred, true)
                sum_crps += batch_crps

                pred_ns = np.mean(pred, axis=1)
                print('test2 shape:', pred_ns.shape, true.shape)
                if not np.isfinite(pred_ns).all() or not np.isfinite(true).all():
                    print(
                        f"⚠️ NaN/Inf detected after averaging at batch {i}; "
                        f"pred_ns finite={np.isfinite(pred_ns).all()}, true finite={np.isfinite(true).all()}. "
                        "Skipping this batch for metrics."
                    )
                    continue
                mae, mse, rmse, mape, mspe = metric(pred_ns, true)
                print('mae_mse', mae, mse)
                total_mse += mse * pred_ns.shape[0]
                total_mae += mae * pred_ns.shape[0]
                total_samples += pred_ns.shape[0]

                preds.append(pred.sum(-1))
                trues.append(true.sum(-1))
                del outputs
                gc.collect()

                if i % 1 == 0 and i != 0:
                    print('Testing: %d/%d cost time: %f min' % (
                        i, len(test_loader), (time.time() - minibatch_sample_start) / 60))
                    minibatch_sample_start = time.time()

        if benchmark_only:
            if len(bench_latencies_ms) == 0:
                print("⚠️ Benchmark mode enabled but no timed batches were collected.")
                return float("nan"), float("nan"), float("nan"), float("nan")

            lat_arr = np.array(bench_latencies_ms, dtype=np.float64)
            total_bench_time_s = lat_arr.sum() / 1000.0
            throughput = (
                bench_total_samples / total_bench_time_s if total_bench_time_s > 0 else float("nan")
            )
            peak_mem_mb = float("nan")
            if self.args.use_gpu and torch.cuda.is_available():
                peak_mem_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)

            print('Model Type: {}'.format('Flow Matching' if self.use_flow_matching else 'Diffusion'))
            print('[BENCHMARK] Summary')
            print(f"[BENCHMARK] timed_batches={len(lat_arr)}, timed_samples={bench_total_samples}")
            print(f"[BENCHMARK] latency_ms(mean/p50/p95)="
                  f"{lat_arr.mean():.3f}/{np.percentile(lat_arr, 50):.3f}/{np.percentile(lat_arr, 95):.3f}")
            print(f"[BENCHMARK] throughput(samples/s)={throughput:.3f}")
            if np.isfinite(peak_mem_mb):
                print(f"[BENCHMARK] peak_gpu_mem_mb={peak_mem_mb:.2f}")
            return float("nan"), float("nan"), float("nan"), float("nan")

        print('total_samples', total_samples)
        if total_samples == 0:
            print("⚠️ No valid samples to compute metrics; returning NaN results.")
            return float("nan"), float("nan"), float("nan"), float("nan")
        avg_crps = sum_crps / total_samples
        mse_total = total_mse / total_samples
        mae_total = total_mae / total_samples
        print('Model Type: {}'.format('Flow Matching' if self.use_flow_matching else 'Diffusion'))
        print('NT metrc: CRPS:{:.4f}'.format(avg_crps))
        print('NT metrc: mse:{:.4f}, mae:{:.4f} '.format(mse_total, mae_total))
        
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        finite_mask = np.isfinite(preds).all(axis=(1, 2)) & np.isfinite(trues).all(axis=1)
        if not finite_mask.all():
            dropped = np.size(finite_mask) - np.count_nonzero(finite_mask)
            print(f"⚠️ Dropping {dropped} samples with NaN/Inf before CRPS_sum.")
            preds = preds[finite_mask]
            trues = trues[finite_mask]
        preds_save = np.array(preds)
        trues_save = np.array(trues)
        crps_sum_v1 = calc_quantile_CRPS_sum(preds, trues)
        crps_sum_v2 = calc_quantile_CRPS_sum_v2(preds, trues)
        print('CRPS_sum (v1):{:.4f}'.format(crps_sum_v1))
        print('CRPS_sum (v2):{:.4f}'.format(crps_sum_v2))
        np.save(folder_path + 'pred.npy', preds_save)
        np.save(folder_path + 'true.npy', trues_save)
        
        return avg_crps, crps_sum_v2, mse_total, mae_total

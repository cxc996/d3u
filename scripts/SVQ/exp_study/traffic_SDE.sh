#!/bin/bash
# -----------Traffic + Flow Matching SDE - 补充探索--------------
# 排除已探索的参数组合

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/traffic/'
data_path_name=traffic.csv
model_id_name=traffic
data_name='custom'

random_seed=2021
gpu_id=0

mkdir -p logs

# ===== 实验1: 未探索的 recon_weight 高值区域 =====
# 表格显示 recon_weight=0.6 可能更优，但尚未探索
echo "===== 实验1: recon_weight 高值区域 (0.5-0.7) ====="

for FM_RECON_WEIGHT in 0.55 0.6 0.65 0.7
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_recon${FM_RECON_WEIGHT} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 15 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight ${FM_RECON_WEIGHT} \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_v5_recon${FM_RECON_WEIGHT}.log
done

# ===== 实验2: 未探索的 ODE 步数区域 =====
echo "===== 实验2: ODE步数高值 (100, 120, 150) ====="

for FM_ODE_STEPS in 100 120 150
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_steps${FM_ODE_STEPS} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 15 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.6 \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_v5_steps${FM_ODE_STEPS}.log
done

# ===== 实验3: 未探索的采样数区域 =====
echo "===== 实验3: 采样数高值 (180, 200, 250) ====="

for FM_N_SAMPLES in 180 200 250
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_samples${FM_N_SAMPLES} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 15 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.6 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples ${FM_N_SAMPLES} \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_v5_samples${FM_N_SAMPLES}.log
done

# ===== 实验4: 未探索的学习率区域 =====
echo "===== 实验4: 低学习率区域 (0.00003-0.00008) ====="

for LR in 0.00003 0.00005 0.00008
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_lr${LR} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 150 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 20 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.6 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate ${LR} \
        2>&1 | tee logs/traffic_v5_lr${LR}.log
done

# ===== 实验5: 未探索的 sde_noise 边界值 =====
echo "===== 实验5: sde_noise 边界值 (0.05, 0.06, 0.07, 0.18, 0.2) ====="

for FM_SDE_NOISE in 0.05 0.06 0.07 0.18 0.2
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_noise${FM_SDE_NOISE} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 15 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.6 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_v5_noise${FM_SDE_NOISE}.log
done

# ===== 实验6: sigma_max 边界值 =====
echo "===== 实验6: sigma_max 边界值 (0.4, 0.45, 0.55, 0.75, 0.95, 1.0) ====="

for FM_SIGMA_MAX in 0.4 0.45 0.55 0.75 0.95 1.0
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_sigmax${FM_SIGMA_MAX} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 15 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight 0.6 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_v5_sigmax${FM_SIGMA_MAX}.log
done

# ===== 实验7: ODE方法对比 (euler未充分测试) =====
echo "===== 实验7: euler 方法 + 高步数 ====="

for FM_ODE_STEPS in 80 100 150
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v5_euler_steps${FM_ODE_STEPS} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 15 \
        --des 'Traffic_v5' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu ${gpu_id} \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.6 \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method 'euler' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_v5_euler_steps${FM_ODE_STEPS}.log
done

# ===== 实验8: 联合优化 - 基于表格最优区域的新组合 =====
echo "===== 实验8: SOTA候选组合 ====="

# 候选1: 高recon + 高步数 + 高采样
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v5_best1 \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 862 \
    --dec_in 862 \
    --c_out 862 \
    --e_layers_c 3 \
    --n_heads_c 16 \
    --d_model_c 256 \
    --d_ff 256 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --depth 1 \
    --d_model_d 128 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs 100 \
    --batch_size 8 \
    --test_batch_size 2 \
    --patience 15 \
    --des 'Traffic_v5_best1' \
    --lradj 'type1' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu ${gpu_id} \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.1 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.8 \
    --fm_recon_weight 0.6 \
    --fm_ode_steps 100 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 200 \
    --learning_rate 0.0001 \
    2>&1 | tee logs/traffic_v5_best1.log

# 候选2: 低噪声 + 中等recon
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v5_best2 \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 862 \
    --dec_in 862 \
    --c_out 862 \
    --e_layers_c 3 \
    --n_heads_c 16 \
    --d_model_c 256 \
    --d_ff 256 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --depth 1 \
    --d_model_d 128 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs 100 \
    --batch_size 8 \
    --test_batch_size 2 \
    --patience 15 \
    --des 'Traffic_v5_best2' \
    --lradj 'type1' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu ${gpu_id} \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.06 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.75 \
    --fm_recon_weight 0.55 \
    --fm_ode_steps 80 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 150 \
    --learning_rate 0.00008 \
    2>&1 | tee logs/traffic_v5_best2.log

# 候选3: 高sigma + 中recon + 长训练
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v5_best3 \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 862 \
    --dec_in 862 \
    --c_out 862 \
    --e_layers_c 3 \
    --n_heads_c 16 \
    --d_model_c 256 \
    --d_ff 256 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --depth 1 \
    --d_model_d 128 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs 150 \
    --batch_size 8 \
    --test_batch_size 2 \
    --patience 20 \
    --des 'Traffic_v5_best3' \
    --lradj 'cosine' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu ${gpu_id} \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.1 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.95 \
    --fm_recon_weight 0.5 \
    --fm_ode_steps 60 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 120 \
    --learning_rate 0.00005 \
    2>&1 | tee logs/traffic_v5_best3.log

# 候选4: euler + 极高步数
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v5_best4 \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 862 \
    --dec_in 862 \
    --c_out 862 \
    --e_layers_c 3 \
    --n_heads_c 16 \
    --d_model_c 256 \
    --d_ff 256 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --depth 1 \
    --d_model_d 128 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs 100 \
    --batch_size 8 \
    --test_batch_size 2 \
    --patience 15 \
    --des 'Traffic_v5_best4' \
    --lradj 'type1' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu ${gpu_id} \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.1 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.8 \
    --fm_recon_weight 0.6 \
    --fm_ode_steps 200 \
    --fm_ode_method 'euler' \
    --fm_n_samples 100 \
    --learning_rate 0.0001 \
    2>&1 | tee logs/traffic_v5_best4.log

echo ""
echo "========================================"
echo "✓ Traffic v5 补充探索完成"
echo "目标: MSE < 0.490, CRPSsum < 0.208"
echo ""
echo "新探索参数:"
echo "  - recon_weight: 0.55, 0.6, 0.65, 0.7"
echo "  - ODE_steps: 100, 120, 150, 200"
echo "  - N_samples: 180, 200, 250"
echo "  - learning_rate: 0.00003, 0.00005, 0.00008"
echo "  - sde_noise: 0.05, 0.06, 0.07, 0.18, 0.2"
echo "  - sigma_max: 0.4, 0.45, 0.55, 0.75, 0.95, 1.0"
echo "  - euler高步数组合"
echo ""
echo "查看结果:"
echo "  grep -E 'mse|MSE|crps' logs/traffic_v5*.log"
echo "========================================"
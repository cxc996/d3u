#!/bin/bash

# -----------Solar + Flow Matching SDE 版本（综合最优配置）--------------

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/Solar/'
data_path_name=solar_AL.txt
model_id_name=solar
data_name='Solar'

random_seed=2021
mkdir -p logs

# ===== 实验1: MSE/CRPS 最优配置 =====
echo "===== 实验1: MSE/CRPS 最优配置 ====="
FM_SIGMA_MIN=0.001       
FM_SIGMA_MAX=0.8
FM_ODE_STEPS=50
FM_N_SAMPLES=100
FM_RECON_WEIGHT=0.1
FM_SDE_NOISE=0.08

for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len}_mse_opt \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 2 \
        --n_heads_c 8 \
        --d_model_c 256 \
        --d_ff 512 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 16 \
        --test_batch_size 16 \
        --patience 15 \
        --des 'Solar_MSE_Opt' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 1000 \
        --gpu 2 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_sigma_min ${FM_SIGMA_MIN} \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight ${FM_RECON_WEIGHT} \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method 'rk4' \
        --fm_n_samples ${FM_N_SAMPLES} \
        --learning_rate 0.0001 \
        2>&1 | tee logs/solar_mse_opt_${seq_len}_${pred_len}.log
done

# ===== 实验2: 尝试更激进的折中配置 =====
echo "===== 实验2: 综合平衡配置 ====="
FM_SIGMA_MAX=0.6
FM_ODE_STEPS=60
FM_N_SAMPLES=100
FM_RECON_WEIGHT=0.12
FM_SDE_NOISE=0.06

for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len}_balanced \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 2 \
        --n_heads_c 8 \
        --d_model_c 256 \
        --d_ff 512 \
        --dropout 0.18 \
        --fc_dropout 0.18 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 16 \
        --test_batch_size 16 \
        --patience 15 \
        --des 'Solar_Balanced' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 1000 \
        --gpu 2 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_sigma_min ${FM_SIGMA_MIN} \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight ${FM_RECON_WEIGHT} \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method 'rk4' \
        --fm_n_samples ${FM_N_SAMPLES} \
        --learning_rate 0.0001 \
        2>&1 | tee logs/solar_balanced_${seq_len}_${pred_len}.log
done

# ===== 实验3: 尝试未探索的配置空间 =====
echo "===== 实验3: 新配置探索 ====="
FM_SIGMA_MAX=0.9
FM_ODE_STEPS=40
FM_N_SAMPLES=120
FM_RECON_WEIGHT=0.08
FM_SDE_NOISE=0.1

for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len}_explore \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 2 \
        --n_heads_c 8 \
        --d_model_c 256 \
        --d_ff 512 \
        --dropout 0.15 \
        --fc_dropout 0.15 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 120 \
        --batch_size 16 \
        --test_batch_size 16 \
        --patience 18 \
        --des 'Solar_Explore' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 1000 \
        --gpu 2 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_sigma_min ${FM_SIGMA_MIN} \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight ${FM_RECON_WEIGHT} \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method 'rk4' \
        --fm_n_samples ${FM_N_SAMPLES} \
        --learning_rate 0.00008 \
        2>&1 | tee logs/solar_explore_${seq_len}_${pred_len}.log
done

echo ""
echo "========================================"
echo "✓ 所有实验完成！"
echo "========================================"
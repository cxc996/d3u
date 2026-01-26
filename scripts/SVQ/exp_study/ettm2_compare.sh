#!/bin/bash

# ===============================================
# ETTm2 Flow Matching 实验 - 修复版
# ===============================================

seq_len=96
model_name=SVQ
root_path_name=../../../dataset/ETT-small/
data_path_name=ETTm2.csv
model_id_name=ETTm2
data_name=ETTm2
random_seed=2021

# ===============================================
# 实验 1: ODE-FM baseline（不加 SDE）
# 目标：先把 MAE/MSE 拉近 diffusion baseline
# ===============================================
echo "========================================"
echo "实验 1: ODE-FM Baseline (无 SDE)"
echo "========================================"

for base_sigma in 0.3 0.5 1.0
do
    for pred_len in 192
    do
        echo "Running: base_sigma=${base_sigma}, pred_len=${pred_len}"
        
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $random_seed \
            --root_path $root_path_name \
            --data_path $data_path_name \
            --model_id ${model_id_name}_${seq_len}_${pred_len}_sigma${base_sigma} \
            --model $model_name \
            --data $data_name \
            --data_name $model_id_name \
            --features M \
            --seq_len $seq_len \
            --label_len 48 \
            --pred_len $pred_len \
            --enc_in 7 \
            --dec_in 7 \
            --c_out 7 \
            --e_layers_c 2 \
            --n_heads_c 8 \
            --d_model_c 256 \
            --d_ff 256 \
            --dropout 0.3 \
            --fc_dropout 0.3 \
            --head_dropout 0 \
            --depth 1 \
            --d_model_d 64 \
            --num_workers 4 \
            --itr 1 \
            --train_epochs 150 \
            --batch_size 64 \
            --test_batch_size 32 \
            --patience 20 \
            --des "FM_ODE_sigma${base_sigma}" \
            --lradj 'type1' \
            --denoise_model 'PatchDN' \
            --kernel_size 15 \
            --fourier_factor 1.0 \
            --svq 1 \
            --wFFN 0 \
            --num_codebook 1 \
            --codebook_size 256 \
            --gpu 1 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_base_sigma ${base_sigma} \
            --fm_recon_weight 0.0 \
            --fm_ode_steps 30 \
            --fm_ode_method 'rk4' \
            --fm_n_samples 50 \
            --learning_rate 0.00005 \
            2>&1 | tee logs/ettm2_fm_ode_sigma${base_sigma}_${seq_len}_${pred_len}.log
    done
done

# ===============================================
# 实验 2: 采样时加 SDE（找到最佳 base_sigma 后）
# 目标：看 CRPS 是否改善
# ===============================================
echo "========================================"
echo "实验 2: 采样时加 SDE"
echo "========================================"

BEST_SIGMA=0.5  # 根据实验1结果调整

for sde_noise in 0.03 0.05 0.08 0.1
do
    for pred_len in 192
    do
        echo "Running: sde_noise=${sde_noise}, pred_len=${pred_len}"
        
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $random_seed \
            --root_path $root_path_name \
            --data_path $data_path_name \
            --model_id ${model_id_name}_${seq_len}_${pred_len}_sde${sde_noise} \
            --model $model_name \
            --data $data_name \
            --data_name $model_id_name \
            --features M \
            --seq_len $seq_len \
            --label_len 48 \
            --pred_len $pred_len \
            --enc_in 7 \
            --dec_in 7 \
            --c_out 7 \
            --e_layers_c 2 \
            --n_heads_c 8 \
            --d_model_c 256 \
            --d_ff 256 \
            --dropout 0.3 \
            --fc_dropout 0.3 \
            --head_dropout 0 \
            --depth 1 \
            --d_model_d 64 \
            --num_workers 4 \
            --itr 1 \
            --train_epochs 150 \
            --batch_size 64 \
            --test_batch_size 32 \
            --patience 20 \
            --des "FM_SDE_noise${sde_noise}" \
            --lradj 'type1' \
            --denoise_model 'PatchDN' \
            --kernel_size 15 \
            --fourier_factor 1.0 \
            --svq 1 \
            --wFFN 0 \
            --num_codebook 1 \
            --codebook_size 256 \
            --gpu 1 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_base_sigma ${BEST_SIGMA} \
            --fm_use_sde \
            --fm_sde_noise ${sde_noise} \
            --fm_recon_weight 0.0 \
            --fm_ode_steps 30 \
            --fm_ode_method 'rk4' \
            --fm_n_samples 50 \
            --learning_rate 0.00005 \
            2>&1 | tee logs/ettm2_fm_sde_noise${sde_noise}_${seq_len}_${pred_len}.log
    done
done

# ===============================================
# 实验 3: 使用 sigma schedule（可选）
# ===============================================
echo "========================================"
echo "实验 3: Sigma Schedule"
echo "========================================"

for sigma_max in 0.5 1.0
do
    for sigma_min in 0.001 0.01
    do
        for pred_len in 192
        do
            echo "Running: sigma_max=${sigma_max}, sigma_min=${sigma_min}"
            
            python -u ../../../runner9_NS_transformer.py \
                --is_training \
                --seed $random_seed \
                --root_path $root_path_name \
                --data_path $data_path_name \
                --model_id ${model_id_name}_${seq_len}_${pred_len}_schedule_${sigma_max}_${sigma_min} \
                --model $model_name \
                --data $data_name \
                --data_name $model_id_name \
                --features M \
                --seq_len $seq_len \
                --label_len 48 \
                --pred_len $pred_len \
                --enc_in 7 \
                --dec_in 7 \
                --c_out 7 \
                --e_layers_c 2 \
                --n_heads_c 8 \
                --d_model_c 256 \
                --d_ff 256 \
                --dropout 0.3 \
                --fc_dropout 0.3 \
                --head_dropout 0 \
                --depth 1 \
                --d_model_d 64 \
                --num_workers 4 \
                --itr 1 \
                --train_epochs 150 \
                --batch_size 64 \
                --test_batch_size 32 \
                --patience 20 \
                --des "FM_Schedule_${sigma_max}_${sigma_min}" \
                --lradj 'type1' \
                --denoise_model 'PatchDN' \
                --kernel_size 15 \
                --fourier_factor 1.0 \
                --svq 1 \
                --wFFN 0 \
                --num_codebook 1 \
                --codebook_size 256 \
                --gpu 1 \
                --bias \
                --from_scrach \
                --use_residual 1 \
                --use_flow_matching \
                --fm_use_sigma_schedule \
                --fm_sigma_min ${sigma_min} \
                --fm_sigma_max ${sigma_max} \
                --fm_recon_weight 0.0 \
                --fm_ode_steps 30 \
                --fm_ode_method 'rk4' \
                --fm_n_samples 50 \
                --learning_rate 0.00005 \
                2>&1 | tee logs/ettm2_fm_schedule_${sigma_max}_${sigma_min}_${seq_len}_${pred_len}.log
        done
    done
done

echo ""
echo "========================================"
echo "✓ 所有实验完成！"
echo "========================================"
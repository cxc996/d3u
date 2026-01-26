#!/bin/bash

# -----------Traffic + Flow Matching SDE - SOTA探索--------------

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/traffic/'
data_path_name=traffic.csv
model_id_name=traffic
data_name='custom'

random_seed=2021
mkdir -p logs

# ===== 实验1: 围绕最优点微调 FM_SIGMA_MAX =====
echo "===== 实验1: 微调 FM_SIGMA_MAX (0.6-0.9) ====="

for FM_SIGMA_MAX in 0.6 0.7 0.85 0.9
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_sota_sigmax${FM_SIGMA_MAX} \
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
        --des 'Traffic_SOTA' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu 1 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise 0.1 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight 0.2 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_sota_sigmax${FM_SIGMA_MAX}.log
done

# ===== 实验2: 微调 sde_noise =====
echo "===== 实验2: 微调 sde_noise (0.08-0.15) ====="

for FM_SDE_NOISE in 0.08 0.09 0.12 0.15
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_sota_noise${FM_SDE_NOISE} \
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
        --des 'Traffic_SOTA' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu 1 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.2 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_sota_noise${FM_SDE_NOISE}.log
done

# ===== 实验3: 微调 FM_RECON_WEIGHT =====
echo "===== 实验3: 微调 FM_RECON_WEIGHT (0.1-0.4) ====="

for FM_RECON_WEIGHT in 0.1 0.15 0.25 0.3 0.4
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_sota_recon${FM_RECON_WEIGHT} \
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
        --des 'Traffic_SOTA' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu 1 \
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
        2>&1 | tee logs/traffic_sota_recon${FM_RECON_WEIGHT}.log
done

# ===== 实验4: ODE步数与采样数联合优化 =====
echo "===== 实验4: ODE步数与采样数联合优化 ====="

for FM_ODE_STEPS in 40 60 80
do
    for FM_N_SAMPLES in 80 120 150
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $random_seed \
            --root_path $root_path_name \
            --data_path $data_path_name \
            --model_id ${model_id_name}_${seq_len}_192_sota_steps${FM_ODE_STEPS}_samples${FM_N_SAMPLES} \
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
            --des 'Traffic_SOTA' \
            --lradj 'type1' \
            --denoise_model 'PatchDN' \
            --kernel_size 15 \
            --fourier_factor 1.0 \
            --svq 1 \
            --wFFN 0 \
            --num_codebook 2 \
            --codebook_size 512 \
            --gpu 1 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_use_sde \
            --fm_sde_noise 0.1 \
            --fm_sigma_min 0.001 \
            --fm_sigma_max 0.8 \
            --fm_recon_weight 0.2 \
            --fm_ode_steps ${FM_ODE_STEPS} \
            --fm_ode_method 'rk4' \
            --fm_n_samples ${FM_N_SAMPLES} \
            --learning_rate 0.0001 \
            2>&1 | tee logs/traffic_sota_steps${FM_ODE_STEPS}_samples${FM_N_SAMPLES}.log
    done
done

# ===== 实验5: 最优参数组合候选 =====
echo "===== 实验5: 最优组合验证 ====="

# 候选1: 基于当前最优微调
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_sota_best1 \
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
    --train_epochs 120 \
    --batch_size 8 \
    --test_batch_size 2 \
    --patience 18 \
    --des 'Traffic_SOTA_best1' \
    --lradj 'type1' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu 1 \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.1 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.85 \
    --fm_recon_weight 0.15 \
    --fm_ode_steps 60 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 120 \
    --learning_rate 0.0001 \
    2>&1 | tee logs/traffic_sota_best1.log

# 候选2: 融合两个最优配置
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_sota_best2 \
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
    --dropout 0.18 \
    --fc_dropout 0.18 \
    --head_dropout 0 \
    --depth 1 \
    --d_model_d 128 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs 100 \
    --batch_size 8 \
    --test_batch_size 2 \
    --patience 15 \
    --des 'Traffic_SOTA_best2' \
    --lradj 'type1' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu 1 \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.1 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.65 \
    --fm_recon_weight 0.4 \
    --fm_ode_steps 50 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 100 \
    --learning_rate 0.0005 \
    2>&1 | tee logs/traffic_sota_best2.log

# 候选3: 更高学习率尝试
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_sota_best3 \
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
    --des 'Traffic_SOTA_best3' \
    --lradj 'type1' \
    --denoise_model 'PatchDN' \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 2 \
    --codebook_size 512 \
    --gpu 1 \
    --bias \
    --from_scrach \
    --use_residual 1 \
    --use_flow_matching \
    --fm_use_sde \
    --fm_sde_noise 0.1 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.5 \
    --fm_recon_weight 0.5 \
    --fm_ode_steps 50 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 100 \
    --learning_rate 0.001 \
    2>&1 | tee logs/traffic_sota_best3.log

echo ""
echo "========================================"
echo "✓ Traffic SOTA探索完成！"
echo "当前最优: MAE=0.295, MSE=0.490, CRPS=0.226, CRPSsum=0.208"
echo "========================================"

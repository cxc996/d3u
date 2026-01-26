#!/bin/bash

# -----------Weather + Flow Matching SDE 版本（优化CRPSsum）--------------

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/weather/'
data_path_name=weather.csv
model_id_name=weather
data_name='custom'

random_seed=2021

# ===== 基于ETTm1经验优化CRPSsum =====
# CRPSsum需要更高的噪声和σ_max来增加样本多样性
FM_SIGMA_MIN=0.001       
FM_SIGMA_MAX=0.8         # 提高：0.7 → 0.8（参考ETTm1最优配置）
FM_ODE_STEPS=50          
FM_N_SAMPLES=100         # 增加：80 → 100（提升分布估计精度）
FM_RECON_WEIGHT=0.2      # 提高：0.15 → 0.2（参考ETTm1）
FM_SDE_NOISE=0.10        # 提高：0.06 → 0.10（ETTm1最优值）

mkdir -p logs

for pred_len in 192
do
    echo "========================================"
    echo "训练 Weather 预测长度: ${pred_len} (SVQ + SDE 优化版)"
    echo "========================================"
    
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len}_crpssum_opt \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 21 \
        --dec_in 21 \
        --c_out 21 \
        --e_layers_c 2 \
        --n_heads_c 8 \
        --d_model_c 256 \
        --d_ff 512 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 8 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 32 \
        --test_batch_size 16 \
        --patience 15 \
        --des 'Weather_CRPSsum_Opt' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 256 \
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
        2>&1 | tee logs/weather_crpssum_opt_${seq_len}_${pred_len}.log
done

echo ""
echo "========================================"
echo "✓ Weather CRPSsum优化版 训练完成！"
echo "========================================"
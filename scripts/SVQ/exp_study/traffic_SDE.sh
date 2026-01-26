# #!/bin/bash

# # Traffic + Flow Matching SDE 优化版 V2

# source /home/admin/miniconda3/etc/profile.d/conda.sh
# conda activate D3U

# seq_len=96
# model_name=SVQ
# root_path_name='../../../dataset/traffic/'
# data_path_name=traffic.csv
# model_id_name=traffic
# data_name='custom'

# random_seed=2021

# # ===== 方案A：增强采样精度 =====
# FM_SIGMA_MIN=0.0005      # 更小：0.001 → 0.0005（减少初始噪声）
# FM_SIGMA_MAX=0.3         # 降低：0.4 → 0.3（收紧分布范围）
# FM_ODE_STEPS=150         # 增加：100 → 150（更精细积分）
# FM_N_SAMPLES=80          # 增加：50 → 80（更稳定估计）
# FM_RECON_WEIGHT=0.4      # 提高：0.3 → 0.4（更强条件约束）
# FM_SDE_NOISE=0.02        # 降低：0.03 → 0.02（减少采样随机性）

# mkdir -p logs

# for pred_len in 192
# do
#     python -u ../../../runner9_NS_transformer.py \
#         --is_training \
#         --seed $random_seed \
#         --root_path $root_path_name \
#         --data_path $data_path_name \
#         --model_id ${model_id_name}_${seq_len}_${pred_len}_v2 \
#         --model $model_name \
#         --data_name $model_id_name \
#         --data $data_name \
#         --features M \
#         --seq_len $seq_len \
#         --label_len 48 \
#         --pred_len $pred_len \
#         --enc_in 862 \
#         --dec_in 862 \
#         --c_out 862 \
#         --e_layers_c 3 \
#         --n_heads_c 16 \
#         --d_model_c 256 \
#         --d_ff 256 \
#         --dropout 0.2 \
#         --fc_dropout 0.2 \
#         --head_dropout 0 \
#         --depth 1 \
#         --d_model_d 128 \
#         --num_workers 4 \
#         --itr 1 \
#         --train_epochs 100 \
#         --batch_size 8 \
#         --test_batch_size 2 \
#         --patience 20 \
#         --des 'Traffic_V2' \
#         --lradj 'type1' \
#         --denoise_model 'PatchDN' \
#         --kernel_size 15 \
#         --fourier_factor 1.0 \
#         --svq 1 \
#         --wFFN 0 \
#         --num_codebook 2 \
#         --codebook_size 512 \
#         --gpu 1 \
#         --bias \
#         --from_scrach \
#         --use_residual 1 \
#         --use_flow_matching \
#         --fm_use_sde \
#         --fm_sde_noise ${FM_SDE_NOISE} \
#         --fm_sigma_min ${FM_SIGMA_MIN} \
#         --fm_sigma_max ${FM_SIGMA_MAX} \
#         --fm_recon_weight ${FM_RECON_WEIGHT} \
#         --fm_ode_steps ${FM_ODE_STEPS} \
#         --fm_ode_method 'rk4' \
#         --fm_n_samples ${FM_N_SAMPLES} \
#         --learning_rate 0.0001 \
#         2>&1 | tee logs/traffic_v2_${seq_len}_${pred_len}.log
# done



#!/bin/bash
# filepath: /home/admin/D3U/scripts/SVQ/exp_study/traffic_fast_search.sh

# ===== Traffic 快速超参数搜索 =====
# 策略：极保守配置 + 粗筛

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
pred_len=192
random_seed=2021

mkdir -p logs/traffic_search

# ===== 搜索空间（基于失败经验，更保守）=====
SIGMA_MAXS=(0.1 0.2 0.3)           # 更小范围
RECON_WEIGHTS=(0.3 0.5 0.7)        # 更强锚定
SDE_NOISES=(0.005 0.01 0.02)       # 极小噪声
ODE_STEPS=(80 120)                 # 精细积分

echo "===== Traffic 快速搜索开始 ====="
echo "总组合数: $((3*3*3*2)) = 54"

count=0
for sigma_max in "${SIGMA_MAXS[@]}"; do
for recon_w in "${RECON_WEIGHTS[@]}"; do
for sde_noise in "${SDE_NOISES[@]}"; do
for ode_steps in "${ODE_STEPS[@]}"; do

    count=$((count+1))
    exp_name="tr_${sigma_max}_${recon_w}_${sde_noise}_${ode_steps}"
    
    echo ""
    echo "[$count/54] Testing: sigma_max=$sigma_max, recon=$recon_w, noise=$sde_noise, steps=$ode_steps"
    
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path ../../../dataset/traffic/ \
        --data_path traffic.csv \
        --model_id ${exp_name} \
        --model SVQ \
        --data_name traffic \
        --data custom \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 862 --dec_in 862 --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --train_epochs 3 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 2 \
        --gpu 3 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sigma_min 0.0001 \
        --fm_sigma_max ${sigma_max} \
        --fm_recon_weight ${recon_w} \
        --fm_sde_noise ${sde_noise} \
        --fm_ode_steps ${ode_steps} \
        --fm_ode_method 'rk4' \
        --fm_n_samples 20 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/traffic_search/${exp_name}.log

done
done
done
done

echo ""
echo "===== 搜索完成，运行汇总脚本 ====="
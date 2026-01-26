# #!/bin/bash

# # -----------ETTm2 + Flow Matching SDE 版本--------------

# seq_len=96
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTm2.csv
# model_id_name=ETTm2
# data_name=ETTm2

# random_seed=2021

# # SDE参数
# FM_USE_SDE="--fm_use_sde"
# FM_SDE_NOISE=0.1

# # for pred_len in 96 192 336 720
# for pred_len in 192
# do
#     echo "========================================"
#     echo "训练 ETTm2 预测长度: ${pred_len} (SVQ + SDE)"
#     echo "========================================"
    
#     torchrun \
#         ../../../runner9_NS_transformer.py \
#         --is_training \
#         --seed $random_seed \
#         --root_path $root_path_name \
#         --data_path $data_path_name \
#         --model_id $model_id_name'_'$seq_len'_'$pred_len \
#         --model $model_name \
#         --data $data_name \
#         --data_name $model_id_name \
#         --features M \
#         --seq_len $seq_len \
#         --label_len 48 \
#         --pred_len $pred_len \
#         --enc_in 7 \
#         --dec_in 7 \
#         --c_out 7 \
#         --e_layers_c 2 \
#         --n_heads_c 8 \
#         --d_model_c 256 \
#         --d_ff 256 \
#         --dropout 0.3 \
#         --fc_dropout 0.3 \
#         --head_dropout 0 \
#         --depth 1 \
#         --d_model_d 64 \
#         --num_workers 4 \
#         --itr 1 \
#         --train_epochs 150 \
#         --batch_size 64 \
#         --test_batch_size 32 \
#         --patience 20 \
#         --des 'FixedFlowMatch_SDE' \
#         --lradj 'type1' \
#         --denoise_model 'PatchDN' \
#         --kernel_size 15 \
#         --fourier_factor 1.0 \
#         --svq 1 \
#         --wFFN 0 \
#         --num_codebook 1 \
#         --codebook_size 256 \
#         --bias \
#         --from_scrach \
#         --use_residual 1 \
#         --use_flow_matching \
#         ${FM_USE_SDE} \
#         --fm_sde_noise ${FM_SDE_NOISE} \
#         --fm_sigma_max 1.0 \
#         --fm_recon_weight 0.0 \
#         --fm_ode_steps 30 \
#         --fm_ode_method 'rk4' \
#         --learning_rate 0.00005 \
#         --gpu 2 \
#         2>&1 | tee logs/ettm2_sde_${seq_len}_${pred_len}.log
# done

# echo ""
# echo "========================================"
# echo "✓ ETTm2 所有预测长度训练完成！"
# echo "========================================"



# # 改进ettm2

# #!/bin/bash

# seq_len=96
# pred_len=192
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTm2.csv
# model_id_name=ETTm2
# data_name=ETTm2
# random_seed=2021

# # 关键改进：增加重建损失权重
# FM_RECON_WEIGHT=0.5  # 从0.0改为0.5，平衡确定性和概率性
# FM_SDE_NOISE=0.1     # 增加SDE噪声
# FM_SIGMA_MIN=0.001   # 添加最小噪声

# for pred_len in 192
# do
#     python -u ../../../runner9_NS_transformer.py \
#         --is_training \
#         --seed $random_seed \
#         --root_path $root_path_name \
#         --data_path $data_path_name \
#         --model_id ${model_id_name}_${seq_len}_${pred_len} \
#         --model $model_name \
#         --data $data_name \
#         --data_name $model_id_name \
#         --features M \
#         --seq_len $seq_len \
#         --label_len 48 \
#         --pred_len $pred_len \
#         --enc_in 7 \
#         --dec_in 7 \
#         --c_out 7 \
#         --e_layers_c 2 \
#         --n_heads_c 8 \
#         --d_model_c 256 \
#         --d_ff 256 \
#         --dropout 0.3 \
#         --fc_dropout 0.3 \
#         --head_dropout 0 \
#         --depth 1 \
#         --d_model_d 64 \
#         --num_workers 4 \
#         --itr 1 \
#         --train_epochs 150 \
#         --batch_size 64 \
#         --test_batch_size 32 \
#         --patience 20 \
#         --des 'BalancedSDE' \
#         --lradj 'type1' \
#         --denoise_model 'PatchDN' \
#         --kernel_size 15 \
#         --fourier_factor 1.0 \
#         --svq 1 \
#         --wFFN 0 \
#         --num_codebook 1 \
#         --codebook_size 256 \
#         --gpu 1 \
#         --bias \
#         --from_scrach \
#         --use_residual 1 \
#         --use_flow_matching \
#         --fm_use_sde \
#         --fm_sde_noise ${FM_SDE_NOISE} \
#         --fm_sigma_min ${FM_SIGMA_MIN} \
#         --fm_sigma_max 1.0 \
#         --fm_recon_weight ${FM_RECON_WEIGHT} \
#         --fm_ode_steps 30 \
#         --fm_ode_method 'rk4' \
#         --fm_n_samples 20 \
#         --fm_n_samples_depart 1 \
#         --learning_rate 0.00005 \
#         2>&1 | tee logs/ettm2_balanced_sde_opus${seq_len}_${pred_len}.log
# done


# # for noise in 0.05 0.08 0.1 0.12 0.15



#!/bin/bash

seq_len=96
pred_len=192
model_name=SVQ
root_path_name=../../../dataset/ETT-small/
data_path_name=ETTm2.csv
model_id_name=ETTm2
data_name=ETTm2
random_seed=2021

# ===== 关键改进：提升 CRPS =====
FM_RECON_WEIGHT=0.2      # 降低重建权重（0.5→0.3），让模型更关注速度匹配
FM_SDE_NOISE=0.12        # 稍微降低 SDE 噪声（0.1→0.08），避免过度发散
FM_SIGMA_MIN=0.001       # 保持
FM_SIGMA_MAX=1.0         # 降低最大噪声（1.0→0.8），让路径更稳定
FM_N_SAMPLES=50          # 增加采样数量（20→50），更准确估计分布
FM_ODE_STEPS=50          # 增加 ODE 步数（30→50），提高采样精度

for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len}_crps_opt \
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
        --des 'CRPS_Optimized' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 256 \
        --gpu 0 \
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
        --learning_rate 0.00005 \
        2>&1 | tee logs/ettm2_crps_opt_${seq_len}_${pred_len}.log
done
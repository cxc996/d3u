#!/bin/bash

# -----------Solar SOTA v4 - 基于最优结果(MSE=0.251, CRPS=0.172)精准优化--------------

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/Solar/'
data_path_name=solar_AL.txt
model_id_name=solar
data_name='Solar'

random_seed=2021
mkdir -p logs/v4_targeted

# ===== 核心基线配置 =====
# e_layers=15, lr=0.0001, fm_sigma_max=0.9, fm_sde_noise=0.08
# 目标: MSE < 0.251, CRPS < 0.172

# ===== 实验1: 微调FM-SDE噪声水平（最敏感参数）=====
echo "===== 实验1: FM-SDE噪声微调 ====="

for FM_NOISE in 0.075 0.078 0.082 0.085 0.088
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v4_fmnoise${FM_NOISE} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 15 \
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
        --des 'Solar_SOTA_v4_targeted' \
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
        --fm_sde_noise ${FM_NOISE} \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.9 \
        --fm_recon_weight 0.1 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/v4_targeted/solar_v4_fmnoise${FM_NOISE}.log
done

# ===== 实验2: fm_sigma_max微调（当前0.9效果好）=====
echo "===== 实验2: FM Sigma Max 微调 ====="

for SIGMA_MAX in 0.85 0.88 0.92 0.95 1.0
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v4_sigmax${SIGMA_MAX} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 15 \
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
        --des 'Solar_SOTA_v4_targeted' \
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
        --fm_sde_noise 0.08 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max ${SIGMA_MAX} \
        --fm_recon_weight 0.1 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/v4_targeted/solar_v4_sigmax${SIGMA_MAX}.log
done

# ===== 实验3: fm_recon_weight精细调优 =====
echo "===== 实验3: FM Recon Weight 优化 ====="

for RECON_W in 0.08 0.09 0.11 0.12 0.13
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v4_recon${RECON_W} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 15 \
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
        --des 'Solar_SOTA_v4_targeted' \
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
        --fm_sde_noise 0.08 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.9 \
        --fm_recon_weight ${RECON_W} \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/v4_targeted/solar_v4_recon${RECON_W}.log
done

# ===== 实验4: 增加ODE求解精度 =====
echo "===== 实验4: ODE步数与采样数联合优化 ====="

for ODE_STEPS in 60 70 80 100
do
    for N_SAMPLES in 120 150 180
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $random_seed \
            --root_path $root_path_name \
            --data_path $data_path_name \
            --model_id ${model_id_name}_${seq_len}_192_v4_ode${ODE_STEPS}_ns${N_SAMPLES} \
            --model $model_name \
            --data_name $model_id_name \
            --data $data_name \
            --features M \
            --seq_len $seq_len \
            --label_len 48 \
            --pred_len 192 \
            --enc_in 137 \
            --dec_in 137 \
            --c_out 137 \
            --e_layers_c 15 \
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
            --des 'Solar_SOTA_v4_targeted' \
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
            --fm_sde_noise 0.08 \
            --fm_sigma_min 0.001 \
            --fm_sigma_max 0.9 \
            --fm_recon_weight 0.1 \
            --fm_ode_steps ${ODE_STEPS} \
            --fm_ode_method 'rk4' \
            --fm_n_samples ${N_SAMPLES} \
            --learning_rate 0.0001 \
            2>&1 | tee logs/v4_targeted/solar_v4_ode${ODE_STEPS}_ns${N_SAMPLES}.log
    done
done

# ===== 实验5: 延长训练 + 调整学习率 =====
echo "===== 实验5: 长训练 + 学习率微调 ====="

for EPOCHS in 120 150
do
    for LR in 0.00008 0.00009 0.00011 0.00012
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $random_seed \
            --root_path $root_path_name \
            --data_path $data_path_name \
            --model_id ${model_id_name}_${seq_len}_192_v4_ep${EPOCHS}_lr${LR} \
            --model $model_name \
            --data_name $model_id_name \
            --data $data_name \
            --features M \
            --seq_len $seq_len \
            --label_len 48 \
            --pred_len 192 \
            --enc_in 137 \
            --dec_in 137 \
            --c_out 137 \
            --e_layers_c 15 \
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
            --train_epochs ${EPOCHS} \
            --batch_size 16 \
            --test_batch_size 16 \
            --patience 20 \
            --des 'Solar_SOTA_v4_targeted' \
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
            --fm_sde_noise 0.08 \
            --fm_sigma_min 0.001 \
            --fm_sigma_max 0.9 \
            --fm_recon_weight 0.1 \
            --fm_ode_steps 50 \
            --fm_ode_method 'rk4' \
            --fm_n_samples 100 \
            --learning_rate ${LR} \
            2>&1 | tee logs/v4_targeted/solar_v4_ep${EPOCHS}_lr${LR}.log
    done
done

# ===== 实验6: 尝试cosine学习率（保持e_layers=15）=====
echo "===== 实验6: Cosine学习率调度 ====="

for LR in 0.0001 0.00012 0.00015
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_192_v4_cosine_lr${LR} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len 192 \
        --enc_in 137 \
        --dec_in 137 \
        --c_out 137 \
        --e_layers_c 15 \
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
        --train_epochs 120 \
        --batch_size 16 \
        --test_batch_size 16 \
        --patience 20 \
        --des 'Solar_SOTA_v4_targeted' \
        --lradj 'cosine' \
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
        --fm_sde_noise 0.08 \
        --fm_sigma_min 0.001 \
        --fm_sigma_max 0.9 \
        --fm_recon_weight 0.1 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 100 \
        --learning_rate ${LR} \
        2>&1 | tee logs/v4_targeted/solar_v4_cosine_lr${LR}.log
done

# ===== 实验7: 多参数联合最优化 =====
echo "===== 实验7: 终极组合优化 ====="

# 组合A: 微调噪声 + 更高sigma_max + 更多采样
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v4_ultimate_A \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 137 \
    --dec_in 137 \
    --c_out 137 \
    --e_layers_c 15 \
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
    --train_epochs 120 \
    --batch_size 16 \
    --test_batch_size 16 \
    --patience 20 \
    --des 'Solar_SOTA_v4_ultimate' \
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
    --fm_sde_noise 0.075 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.95 \
    --fm_recon_weight 0.11 \
    --fm_ode_steps 80 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 180 \
    --learning_rate 0.0001 \
    2>&1 | tee logs/v4_targeted/solar_v4_ultimate_A.log

# 组合B: 保守改进 + 长训练
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v4_ultimate_B \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 137 \
    --dec_in 137 \
    --c_out 137 \
    --e_layers_c 15 \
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
    --train_epochs 150 \
    --batch_size 16 \
    --test_batch_size 16 \
    --patience 25 \
    --des 'Solar_SOTA_v4_ultimate' \
    --lradj 'cosine' \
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
    --fm_sde_noise 0.078 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.92 \
    --fm_recon_weight 0.1 \
    --fm_ode_steps 60 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 150 \
    --learning_rate 0.00009 \
    2>&1 | tee logs/v4_targeted/solar_v4_ultimate_B.log

# 组合C: 高精度求解
python -u ../../../runner9_NS_transformer.py \
    --is_training \
    --seed $random_seed \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_192_v4_ultimate_C \
    --model $model_name \
    --data_name $model_id_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 137 \
    --dec_in 137 \
    --c_out 137 \
    --e_layers_c 15 \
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
    --train_epochs 120 \
    --batch_size 16 \
    --test_batch_size 16 \
    --patience 20 \
    --des 'Solar_SOTA_v4_ultimate' \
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
    --fm_sde_noise 0.08 \
    --fm_sigma_min 0.0008 \
    --fm_sigma_max 0.9 \
    --fm_recon_weight 0.12 \
    --fm_ode_steps 100 \
    --fm_ode_method 'rk4' \
    --fm_n_samples 200 \
    --learning_rate 0.0001 \
    2>&1 | tee logs/v4_targeted/solar_v4_ultimate_C.log

echo ""
echo "========================================"
echo "✓ SOTA探索 v4（精准优化版）完成！"
echo "基准配置: e_layers=15, lr=0.0001, fm_sigma_max=0.9"
echo "当前最优: MSE=0.251, CRPS=0.172, CRPSsum=0.254"
echo ""
echo "实验汇总:"
echo "  1. FM-SDE噪声微调: 5组"
echo "  2. Sigma Max微调: 5组"
echo "  3. Recon Weight: 5组"
echo "  4. ODE+采样优化: 12组"
echo "  5. 长训练+LR: 8组"
echo "  6. Cosine调度: 3组"
echo "  7. 终极组合: 3组"
echo "  总计: 41组针对性实验"
echo ""
echo "查看结果:"
echo "  grep -h 'mse:' logs/v4_targeted/*.log | awk '{print \$NF, \$0}' | sort -n | head -10"
echo "========================================"
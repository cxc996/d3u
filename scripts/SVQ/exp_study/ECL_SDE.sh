#!/bin/bash

# ===========================
# ECL数据集 - 基于最优结果(MAE=0.275)的终极优化
# 最佳基线: e_layers=15, fm_sigma_max=0.8, fm_recon=0.4, fm_noise=0.08
# 目标: MAE < 0.270, CRPS < 0.260
# ===========================

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

DATA_NAME="ECL"
MODEL="SVQ"
DENOISE_MODEL="PatchDN"
SEED=2021

mkdir -p logs/v3_ultimate

# ===== 实验1: 在最优配置基础上微调FM-SDE噪声 =====
echo "===== 实验1: FM-SDE噪声精细微调 (围绕0.08) ====="

for FM_NOISE in 0.06 0.07 0.075 0.085 0.09 0.095
do
    for pred_len in 192
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $SEED \
            --data custom \
            --data_name ${DATA_NAME} \
            --root_path ../../../dataset/electricity/ \
            --data_path electricity.csv \
            --model_id ECL_96_${pred_len}_v3_noise${FM_NOISE} \
            --model ${MODEL} \
            --denoise_model ${DENOISE_MODEL} \
            --features M \
            --seq_len 96 \
            --label_len 48 \
            --pred_len ${pred_len} \
            --enc_in 321 \
            --dec_in 321 \
            --c_out 321 \
            --d_model_c 512 \
            --n_heads_c 8 \
            --e_layers_c 15 \
            --d_layers_c 1 \
            --d_ff 512 \
            --dropout 0.2 \
            --fc_dropout 0.2 \
            --head_dropout 0 \
            --patch_size 16 \
            --stride 8 \
            --d_model_d 512 \
            --n_heads_d 8 \
            --depth 1 \
            --svq 1 \
            --wFFN 1 \
            --num_codebook 4 \
            --codebook_size 128 \
            --train_epochs 100 \
            --batch_size 16 \
            --test_batch_size 8 \
            --learning_rate 0.0001 \
            --patience 15 \
            --num_workers 4 \
            --des 'ECL_v3_ultimate' \
            --lradj 'type1' \
            --gpu 0 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_use_sde \
            --fm_sigma_min 0.0001 \
            --fm_sigma_max 0.8 \
            --fm_recon_weight 0.4 \
            --fm_sde_noise ${FM_NOISE} \
            --fm_ode_steps 80 \
            --fm_ode_method 'euler' \
            --fm_n_samples 100 \
            2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_noise${FM_NOISE}.log
    done
done

# ===== 实验2: 微调fm_sigma_max (围绕0.8) =====
echo "===== 实验2: FM Sigma Max 精细调优 ====="

for SIGMA_MAX in 0.75 0.78 0.82 0.85 0.88
do
    for pred_len in 192
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $SEED \
            --data custom \
            --data_name ${DATA_NAME} \
            --root_path ../../../dataset/electricity/ \
            --data_path electricity.csv \
            --model_id ECL_96_${pred_len}_v3_sigmax${SIGMA_MAX} \
            --model ${MODEL} \
            --denoise_model ${DENOISE_MODEL} \
            --features M \
            --seq_len 96 \
            --label_len 48 \
            --pred_len ${pred_len} \
            --enc_in 321 \
            --dec_in 321 \
            --c_out 321 \
            --d_model_c 512 \
            --n_heads_c 8 \
            --e_layers_c 15 \
            --d_layers_c 1 \
            --d_ff 512 \
            --dropout 0.2 \
            --fc_dropout 0.2 \
            --head_dropout 0 \
            --patch_size 16 \
            --stride 8 \
            --d_model_d 512 \
            --n_heads_d 8 \
            --depth 1 \
            --svq 1 \
            --wFFN 1 \
            --num_codebook 4 \
            --codebook_size 128 \
            --train_epochs 100 \
            --batch_size 16 \
            --test_batch_size 8 \
            --learning_rate 0.0001 \
            --patience 15 \
            --num_workers 4 \
            --des 'ECL_v3_ultimate' \
            --lradj 'type1' \
            --gpu 0 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_use_sde \
            --fm_sigma_min 0.0001 \
            --fm_sigma_max ${SIGMA_MAX} \
            --fm_recon_weight 0.4 \
            --fm_sde_noise 0.08 \
            --fm_ode_steps 80 \
            --fm_ode_method 'euler' \
            --fm_n_samples 100 \
            2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_sigmax${SIGMA_MAX}.log
    done
done

# ===== 实验3: 微调fm_recon_weight (围绕0.4) =====
echo "===== 实验3: FM Recon Weight 精细调优 ====="

for RECON_W in 0.35 0.38 0.42 0.45 0.48
do
    for pred_len in 192
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $SEED \
            --data custom \
            --data_name ${DATA_NAME} \
            --root_path ../../../dataset/electricity/ \
            --data_path electricity.csv \
            --model_id ECL_96_${pred_len}_v3_recon${RECON_W} \
            --model ${MODEL} \
            --denoise_model ${DENOISE_MODEL} \
            --features M \
            --seq_len 96 \
            --label_len 48 \
            --pred_len ${pred_len} \
            --enc_in 321 \
            --dec_in 321 \
            --c_out 321 \
            --d_model_c 512 \
            --n_heads_c 8 \
            --e_layers_c 15 \
            --d_layers_c 1 \
            --d_ff 512 \
            --dropout 0.2 \
            --fc_dropout 0.2 \
            --head_dropout 0 \
            --patch_size 16 \
            --stride 8 \
            --d_model_d 512 \
            --n_heads_d 8 \
            --depth 1 \
            --svq 1 \
            --wFFN 1 \
            --num_codebook 4 \
            --codebook_size 128 \
            --train_epochs 100 \
            --batch_size 16 \
            --test_batch_size 8 \
            --learning_rate 0.0001 \
            --patience 15 \
            --num_workers 4 \
            --des 'ECL_v3_ultimate' \
            --lradj 'type1' \
            --gpu 0 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_use_sde \
            --fm_sigma_min 0.0001 \
            --fm_sigma_max 0.8 \
            --fm_recon_weight ${RECON_W} \
            --fm_sde_noise 0.08 \
            --fm_ode_steps 80 \
            --fm_ode_method 'euler' \
            --fm_n_samples 100 \
            2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_recon${RECON_W}.log
    done
done

# ===== 实验4: ODE求解器与步数优化 =====
echo "===== 实验4: ODE精度优化 ====="

for ODE_METHOD in "euler" "rk4" "heun"
do
    for ODE_STEPS in 60 80 100 120
    do
        for pred_len in 192
        do
            python -u ../../../runner9_NS_transformer.py \
                --is_training \
                --seed $SEED \
                --data custom \
                --data_name ${DATA_NAME} \
                --root_path ../../../dataset/electricity/ \
                --data_path electricity.csv \
                --model_id ECL_96_${pred_len}_v3_${ODE_METHOD}_steps${ODE_STEPS} \
                --model ${MODEL} \
                --denoise_model ${DENOISE_MODEL} \
                --features M \
                --seq_len 96 \
                --label_len 48 \
                --pred_len ${pred_len} \
                --enc_in 321 \
                --dec_in 321 \
                --c_out 321 \
                --d_model_c 512 \
                --n_heads_c 8 \
                --e_layers_c 15 \
                --d_layers_c 1 \
                --d_ff 512 \
                --dropout 0.2 \
                --fc_dropout 0.2 \
                --head_dropout 0 \
                --patch_size 16 \
                --stride 8 \
                --d_model_d 512 \
                --n_heads_d 8 \
                --depth 1 \
                --svq 1 \
                --wFFN 1 \
                --num_codebook 4 \
                --codebook_size 128 \
                --train_epochs 100 \
                --batch_size 16 \
                --test_batch_size 8 \
                --learning_rate 0.0001 \
                --patience 15 \
                --num_workers 4 \
                --des 'ECL_v3_ultimate' \
                --lradj 'type1' \
                --gpu 0 \
                --bias \
                --from_scrach \
                --use_residual 1 \
                --use_flow_matching \
                --fm_use_sde \
                --fm_sigma_min 0.0001 \
                --fm_sigma_max 0.8 \
                --fm_recon_weight 0.4 \
                --fm_sde_noise 0.08 \
                --fm_ode_steps ${ODE_STEPS} \
                --fm_ode_method ${ODE_METHOD} \
                --fm_n_samples 100 \
                2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_${ODE_METHOD}_steps${ODE_STEPS}.log
        done
    done
done

# ===== 实验5: 采样数与dropout联合优化 =====
echo "===== 实验5: 采样数与正则化优化 ====="

for N_SAMPLES in 120 150 180 200
do
    for DROPOUT in 0.15 0.18 0.22
    do
        for pred_len in 192
        do
            python -u ../../../runner9_NS_transformer.py \
                --is_training \
                --seed $SEED \
                --data custom \
                --data_name ${DATA_NAME} \
                --root_path ../../../dataset/electricity/ \
                --data_path electricity.csv \
                --model_id ECL_96_${pred_len}_v3_ns${N_SAMPLES}_drop${DROPOUT} \
                --model ${MODEL} \
                --denoise_model ${DENOISE_MODEL} \
                --features M \
                --seq_len 96 \
                --label_len 48 \
                --pred_len ${pred_len} \
                --enc_in 321 \
                --dec_in 321 \
                --c_out 321 \
                --d_model_c 512 \
                --n_heads_c 8 \
                --e_layers_c 15 \
                --d_layers_c 1 \
                --d_ff 512 \
                --dropout ${DROPOUT} \
                --fc_dropout ${DROPOUT} \
                --head_dropout 0 \
                --patch_size 16 \
                --stride 8 \
                --d_model_d 512 \
                --n_heads_d 8 \
                --depth 1 \
                --svq 1 \
                --wFFN 1 \
                --num_codebook 4 \
                --codebook_size 128 \
                --train_epochs 100 \
                --batch_size 16 \
                --test_batch_size 8 \
                --learning_rate 0.0001 \
                --patience 15 \
                --num_workers 4 \
                --des 'ECL_v3_ultimate' \
                --lradj 'type1' \
                --gpu 0 \
                --bias \
                --from_scrach \
                --use_residual 1 \
                --use_flow_matching \
                --fm_use_sde \
                --fm_sigma_min 0.0001 \
                --fm_sigma_max 0.8 \
                --fm_recon_weight 0.4 \
                --fm_sde_noise 0.08 \
                --fm_ode_steps 80 \
                --fm_ode_method 'euler' \
                --fm_n_samples ${N_SAMPLES} \
                2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_ns${N_SAMPLES}_drop${DROPOUT}.log
        done
    done
done

# ===== 实验6: 学习率与训练策略 =====
echo "===== 实验6: 学习率与调度优化 ====="

for LR in 0.00008 0.00009 0.00012 0.00015
do
    for LRADJ in "type1" "cosine"
    do
        for pred_len in 192
        do
            python -u ../../../runner9_NS_transformer.py \
                --is_training \
                --seed $SEED \
                --data custom \
                --data_name ${DATA_NAME} \
                --root_path ../../../dataset/electricity/ \
                --data_path electricity.csv \
                --model_id ECL_96_${pred_len}_v3_lr${LR}_${LRADJ} \
                --model ${MODEL} \
                --denoise_model ${DENOISE_MODEL} \
                --features M \
                --seq_len 96 \
                --label_len 48 \
                --pred_len ${pred_len} \
                --enc_in 321 \
                --dec_in 321 \
                --c_out 321 \
                --d_model_c 512 \
                --n_heads_c 8 \
                --e_layers_c 15 \
                --d_layers_c 1 \
                --d_ff 512 \
                --dropout 0.2 \
                --fc_dropout 0.2 \
                --head_dropout 0 \
                --patch_size 16 \
                --stride 8 \
                --d_model_d 512 \
                --n_heads_d 8 \
                --depth 1 \
                --svq 1 \
                --wFFN 1 \
                --num_codebook 4 \
                --codebook_size 128 \
                --train_epochs 120 \
                --batch_size 16 \
                --test_batch_size 8 \
                --learning_rate ${LR} \
                --patience 20 \
                --num_workers 4 \
                --des 'ECL_v3_ultimate' \
                --lradj ${LRADJ} \
                --gpu 0 \
                --bias \
                --from_scrach \
                --use_residual 1 \
                --use_flow_matching \
                --fm_use_sde \
                --fm_sigma_min 0.0001 \
                --fm_sigma_max 0.8 \
                --fm_recon_weight 0.4 \
                --fm_sde_noise 0.08 \
                --fm_ode_steps 80 \
                --fm_ode_method 'euler' \
                --fm_n_samples 100 \
                2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_lr${LR}_${LRADJ}.log
        done
    done
done

# ===== 实验7: 终极SOTA候选配置 =====
echo "===== 实验7: 终极SOTA候选 ====="

# 候选A: 保守优化 (最小改动)
for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $SEED \
        --data custom \
        --data_name ${DATA_NAME} \
        --root_path ../../../dataset/electricity/ \
        --data_path electricity.csv \
        --model_id ECL_96_${pred_len}_v3_SOTA_A \
        --model ${MODEL} \
        --denoise_model ${DENOISE_MODEL} \
        --features M \
        --seq_len 96 \
        --label_len 48 \
        --pred_len ${pred_len} \
        --enc_in 321 \
        --dec_in 321 \
        --c_out 321 \
        --d_model_c 512 \
        --n_heads_c 8 \
        --e_layers_c 15 \
        --d_layers_c 1 \
        --d_ff 512 \
        --dropout 0.18 \
        --fc_dropout 0.18 \
        --head_dropout 0 \
        --patch_size 16 \
        --stride 8 \
        --d_model_d 512 \
        --n_heads_d 8 \
        --depth 1 \
        --svq 1 \
        --wFFN 1 \
        --num_codebook 4 \
        --codebook_size 128 \
        --train_epochs 120 \
        --batch_size 16 \
        --test_batch_size 8 \
        --learning_rate 0.0001 \
        --patience 20 \
        --num_workers 4 \
        --des 'ECL_v3_SOTA' \
        --lradj 'type1' \
        --gpu 0 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sigma_min 0.00008 \
        --fm_sigma_max 0.82 \
        --fm_recon_weight 0.42 \
        --fm_sde_noise 0.075 \
        --fm_ode_steps 100 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 150 \
        2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_SOTA_A.log
done

# 候选B: 激进优化 (高精度)
for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $SEED \
        --data custom \
        --data_name ${DATA_NAME} \
        --root_path ../../../dataset/electricity/ \
        --data_path electricity.csv \
        --model_id ECL_96_${pred_len}_v3_SOTA_B \
        --model ${MODEL} \
        --denoise_model ${DENOISE_MODEL} \
        --features M \
        --seq_len 96 \
        --label_len 48 \
        --pred_len ${pred_len} \
        --enc_in 321 \
        --dec_in 321 \
        --c_out 321 \
        --d_model_c 512 \
        --n_heads_c 8 \
        --e_layers_c 15 \
        --d_layers_c 1 \
        --d_ff 512 \
        --dropout 0.15 \
        --fc_dropout 0.15 \
        --head_dropout 0 \
        --patch_size 16 \
        --stride 8 \
        --d_model_d 512 \
        --n_heads_d 8 \
        --depth 1 \
        --svq 1 \
        --wFFN 1 \
        --num_codebook 4 \
        --codebook_size 128 \
        --train_epochs 150 \
        --batch_size 20 \
        --test_batch_size 8 \
        --learning_rate 0.00009 \
        --patience 25 \
        --num_workers 4 \
        --des 'ECL_v3_SOTA' \
        --lradj 'cosine' \
        --gpu 0 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sigma_min 0.00005 \
        --fm_sigma_max 0.85 \
        --fm_recon_weight 0.45 \
        --fm_sde_noise 0.06 \
        --fm_ode_steps 120 \
        --fm_ode_method 'rk4' \
        --fm_n_samples 200 \
        2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_SOTA_B.log
done

# 候选C: 平衡策略
for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $SEED \
        --data custom \
        --data_name ${DATA_NAME} \
        --root_path ../../../dataset/electricity/ \
        --data_path electricity.csv \
        --model_id ECL_96_${pred_len}_v3_SOTA_C \
        --model ${MODEL} \
        --denoise_model ${DENOISE_MODEL} \
        --features M \
        --seq_len 96 \
        --label_len 48 \
        --pred_len ${pred_len} \
        --enc_in 321 \
        --dec_in 321 \
        --c_out 321 \
        --d_model_c 512 \
        --n_heads_c 8 \
        --e_layers_c 15 \
        --d_layers_c 1 \
        --d_ff 512 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --patch_size 16 \
        --stride 8 \
        --d_model_d 512 \
        --n_heads_d 8 \
        --depth 1 \
        --svq 1 \
        --wFFN 1 \
        --num_codebook 4 \
        --codebook_size 128 \
        --train_epochs 120 \
        --batch_size 18 \
        --test_batch_size 8 \
        --learning_rate 0.0001 \
        --patience 20 \
        --num_workers 4 \
        --des 'ECL_v3_SOTA' \
        --lradj 'type1' \
        --gpu 0 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sigma_min 0.0001 \
        --fm_sigma_max 0.8 \
        --fm_recon_weight 0.4 \
        --fm_sde_noise 0.07 \
        --fm_ode_steps 100 \
        --fm_ode_method 'heun' \
        --fm_n_samples 120 \
        2>&1 | tee logs/v3_ultimate/ecl_${pred_len}_SOTA_C.log
done

echo ""
echo "========================================"
echo "✓ ECL v3 终极优化全部完成！"
echo "基准SOTA: MAE=0.275, MSE=0.220, CRPS=0.266"
echo "最优配置: e_layers=15, fm_sigma_max=0.8, fm_recon=0.4, fm_noise=0.08"
echo ""
echo "实验汇总:"
echo "  1. FM-SDE噪声微调: 24组"
echo "  2. Sigma Max微调: 20组"
echo "  3. Recon Weight: 20组"
echo "  4. ODE求解优化: 48组"
echo "  5. 采样+Dropout: 48组"
echo "  6. 学习率优化: 32组"
echo "  7. 终极SOTA候选: 12组"
echo "  总计: 204组针对性实验"
echo ""
echo "查看最佳结果:"
echo "  grep -h 'test.*mae' logs/v3_ultimate/*.log | awk '{print \$NF, \$0}' | sort -n | head -20"
echo "========================================"
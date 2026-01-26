# #!/bin/bash

# # ===========================
# # ECL数据集 - Flow Matching SDE (从头训练)
# # 使用 SVQ 条件模型
# # ===========================


# DATA_NAME="ECL"
# MODEL="SVQ"           # 改用SVQ条件模型
# DENOISE_MODEL="PatchDN"

# # SDE参数
# FM_USE_SDE="--fm_use_sde"
# FM_SDE_NOISE=0.1

# # PRED_LENS=(96 192 336 720)
# PRED_LENS=(192)
# for pred_len in "${PRED_LENS[@]}"
# do
#     echo "========================================"
#     echo "训练预测长度: ${pred_len} (SVQ + SDE)"
#     echo "========================================"
    
#     python -u ../../../runner9_NS_transformer.py \
#         --is_training \
#         --data custom \
#         --data_name ${DATA_NAME} \
#         --root_path ../../../dataset/electricity/ \
#         --data_path electricity.csv \
#         --model_id ECL_96_${pred_len} \
#         --model ${MODEL} \
#         --denoise_model ${DENOISE_MODEL} \
#         --features M \
#         --seq_len 96 \
#         --label_len 48 \
#         --pred_len ${pred_len} \
#         --enc_in 321 \
#         --dec_in 321 \
#         --c_out 321 \
#         --d_model_c 512 \
#         --n_heads_c 8 \
#         --e_layers_c 2 \
#         --d_layers_c 1 \
#         --d_ff 2048 \
#         --patch_size 16 \
#         --stride 8 \
#         --d_model_d 512 \
#         --n_heads_d 8 \
#         --depth 1 \
#         --svq 1 \
#         --wFFN 1 \
#         --num_codebook 4 \
#         --codebook_size 128 \
#         --train_epochs 50 \
#         --batch_size 16 \
#         --learning_rate 0.0001 \
#         --patience 10 \
#         --use_flow_matching \
#         ${FM_USE_SDE} \
#         --fm_sde_noise ${FM_SDE_NOISE} \
#         --fm_ode_steps 50 \
#         --use_residual 1 \
#         --from_scrach \
#         --gpu 1
# done

# echo ""
# echo "========================================"
# echo "✓ 所有预测长度训练完成！"
# echo "Condition Model保存到: pretrain_checkpoints/SVQ/all/ECL/{96,192,336,720}/checkpoint.pth"
# echo "Flow Matching保存到: checkpoints/{setting}/checkpoint.pth"
# echo "========================================"



#!/bin/bash

# ===========================
# ECL数据集 - Flow Matching SDE (从头训练)
# 使用 SVQ 条件模型 + 完整参数
# ===========================

DATA_NAME="ECL"
MODEL="SVQ"
DENOISE_MODEL="PatchDN"

# SDE参数
FM_USE_SDE="--fm_use_sde"
FM_SDE_NOISE=0.1

PRED_LENS=(192)
for pred_len in "${PRED_LENS[@]}"
do
    echo "========================================"
    echo "训练预测长度: ${pred_len} (SVQ + SDE + 完整FM参数)"
    echo "========================================"
    
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --data custom \
        --data_name ${DATA_NAME} \
        --root_path ../../../dataset/electricity/ \
        --data_path electricity.csv \
        --model_id ECL_96_${pred_len} \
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
        --e_layers_c 2 \
        --d_layers_c 1 \
        --d_ff 512 \
        --patch_size 16 \
        --stride 8 \
        --d_model_d 512 \
        --n_heads_d 8 \
        --depth 1 \
        --svq 1 \
        --wFFN 1 \
        --num_codebook 4 \
        --codebook_size 128 \
        --train_epochs 50 \
        --batch_size 16 \
        --learning_rate 0.0001 \
        --patience 10 \
        --use_flow_matching \
        ${FM_USE_SDE} \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_ode_steps 50 \
        --fm_ode_method 'euler' \
        --fm_sigma_min 0.02 \
        --fm_sigma_max 0.3 \
        --fm_recon_weight 0.005 \
        --fm_init_noise_scale 0.1 \
        --fm_step_noise_scale 0.3 \
        --use_residual 1 \
        --from_scrach \
        --gpu 1 \
        2>&1 | tee logs/ecl_sde_${pred_len}.log
done

echo ""
echo "========================================"
echo "✓ 训练完成！"
echo "========================================"
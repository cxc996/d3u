# #!/bin/bash
# # filepath: \home\admin\D3U\scripts\SVQ\exp_study\ecl_grid_search.sh

# # ===========================
# # ECL数据集 - Flow Matching SDE 网格搜索
# # 搜索参数: fm_sigma_max, fm_recon_weight, fm_sde_noise
# # ===========================

# source /home/admin/miniconda3/etc/profile.d/conda.sh
# conda activate D3U

# # 基础配置
# DATA_NAME="ECL"
# MODEL="SVQ"
# DENOISE_MODEL="PatchDN"
# SEED=2021
# PRED_LEN=192

# # 网格搜索参数空间
# SIGMA_MAX_VALUES=(0.1 0.2 0.4)
# RECON_WEIGHT_VALUES=(0.2 0.4 0.6)
# SDE_NOISE_VALUES=(0.01 0.03 0.05)

# # 创建日志目录
# mkdir -p logs/fast_search

# echo "========================================"
# echo "ECL 网格搜索开始"
# echo "搜索空间: ${#SIGMA_MAX_VALUES[@]} x ${#RECON_WEIGHT_VALUES[@]} x ${#SDE_NOISE_VALUES[@]} = $((${#SIGMA_MAX_VALUES[@]} * ${#RECON_WEIGHT_VALUES[@]} * ${#SDE_NOISE_VALUES[@]})) 组合"
# echo "========================================"

# for sm in "${SIGMA_MAX_VALUES[@]}"
# do
#     for rw in "${RECON_WEIGHT_VALUES[@]}"
#     do
#         for nz in "${SDE_NOISE_VALUES[@]}"
#         do
#             LOG_FILE="logs/fast_search/ecl_sm${sm}_rw${rw}_nz${nz}.log"
            
#             echo "----------------------------------------"
#             echo "训练配置: sigma_max=${sm}, recon_weight=${rw}, sde_noise=${nz}"
#             echo "日志文件: ${LOG_FILE}"
#             echo "----------------------------------------"
            
#             python -u ../../../runner9_NS_transformer.py \
#                 --is_training \
#                 --seed $SEED \
#                 --data custom \
#                 --data_name ${DATA_NAME} \
#                 --root_path ../../../dataset/electricity/ \
#                 --data_path electricity.csv \
#                 --model_id ECL_96_${PRED_LEN}_sm${sm}_rw${rw}_nz${nz} \
#                 --model ${MODEL} \
#                 --denoise_model ${DENOISE_MODEL} \
#                 --features M \
#                 --seq_len 96 \
#                 --label_len 48 \
#                 --pred_len ${PRED_LEN} \
#                 --enc_in 321 \
#                 --dec_in 321 \
#                 --c_out 321 \
#                 --d_model_c 512 \
#                 --n_heads_c 8 \
#                 --e_layers_c 2 \
#                 --d_layers_c 1 \
#                 --d_ff 512 \
#                 --dropout 0.2 \
#                 --fc_dropout 0.2 \
#                 --head_dropout 0 \
#                 --patch_size 16 \
#                 --stride 8 \
#                 --d_model_d 512 \
#                 --n_heads_d 8 \
#                 --depth 1 \
#                 --svq 1 \
#                 --wFFN 1 \
#                 --num_codebook 4 \
#                 --codebook_size 128 \
#                 --train_epochs 8 \
#                 --batch_size 16 \
#                 --test_batch_size 8 \
#                 --learning_rate 0.0001 \
#                 --patience 2 \
#                 --num_workers 4 \
#                 --des 'GridSearch' \
#                 --lradj 'type1' \
#                 --gpu 1 \
#                 --bias \
#                 --from_scrach \
#                 --use_residual 1 \
#                 --use_flow_matching \
#                 --fm_use_sde \
#                 --fm_sigma_min 0.0001 \
#                 --fm_sigma_max ${sm} \
#                 --fm_recon_weight ${rw} \
#                 --fm_sde_noise ${nz} \
#                 --fm_ode_steps 20 \
#                 --fm_ode_method 'rk4' \
#                 --fm_n_samples 5 \
#                 --fm_init_noise_scale 0.3 \
#                 --fm_step_noise_scale 1.0 \
#                 2>&1 | tee ${LOG_FILE}
            
#             echo "✓ 配置 sm${sm}_rw${rw}_nz${nz} 完成"
#             echo ""
#         done
#     done
# done

# echo ""
# echo "========================================"
# echo "✓ 网格搜索完成！"
# echo "日志保存在: logs/fast_search/"
# echo "========================================"

# # 汇总结果
# echo ""
# echo "========================================"
# echo "结果汇总 (按 Test Loss 排序):"
# echo "========================================"
# grep -h "Test Loss" logs/fast_search/ecl_*.log | sort -t':' -k2 -n | head -10




#!/bin/bash
# filepath: \home\admin\D3U\scripts\SVQ\exp_study\ECL_SDE.sh

# ===========================
# ECL数据集 - Flow Matching SDE 最佳配置
# 基于表格结果：sigma_min=0.001, sigma_max=0.8, recon_weight=0.2, sde_noise=0.1
# ===========================

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

# 基础配置
DATA_NAME="ECL"
MODEL="SVQ"
DENOISE_MODEL="PatchDN"
SEED=2021

# ===== 修正后的最佳超参数 =====
FM_SIGMA_MIN=0.001       # 从0.0001改为0.001
FM_SIGMA_MAX=0.8         # 从0.4改为0.8
FM_RECON_WEIGHT=0.2      # 从0.6改为0.2
FM_SDE_NOISE=0.1         # 从0.03改为0.1
FM_ODE_STEPS=20          # 保持20（影响不大）
FM_N_SAMPLES=5           # 保持5（影响不大）
FM_ODE_METHOD="euler"

mkdir -p logs

for pred_len in 96 192 336 720
do
    echo "========================================"
    echo "训练 ECL 预测长度: ${pred_len} (SVQ + SDE)"
    echo "修正配置: sigma_min=${FM_SIGMA_MIN}, sigma_max=${FM_SIGMA_MAX}"
    echo "         recon_weight=${FM_RECON_WEIGHT}, sde_noise=${FM_SDE_NOISE}"
    echo "========================================"
    
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $SEED \
        --data custom \
        --data_name ${DATA_NAME} \
        --root_path ../../../dataset/electricity/ \
        --data_path electricity.csv \
        --model_id ECL_96_${pred_len}_best_v2 \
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
        --des 'ECL_SDE_Best_v2' \
        --lradj 'type1' \
        --gpu 1 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sigma_min ${FM_SIGMA_MIN} \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight ${FM_RECON_WEIGHT} \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method ${FM_ODE_METHOD} \
        --fm_n_samples ${FM_N_SAMPLES} \
        --fm_init_noise_scale 0.3 \
        --fm_step_noise_scale 1.0 \
        2>&1 | tee logs/ecl_sde_best_v2_${pred_len}.log
    
    echo "✓ 预测长度 ${pred_len} 训练完成"
    echo ""
done

echo ""
echo "========================================"
echo "✓ ECL SDE v2 训练完成！"
echo "修正配置: sigma_min=0.001, sigma_max=0.8, recon_weight=0.2, sde_noise=0.1"
echo "========================================"
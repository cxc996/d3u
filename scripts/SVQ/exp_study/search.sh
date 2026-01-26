#!/bin/bash

# ===== 三数据集并行快速超参数搜索 =====
# 核心加速策略：
# 1. fm_ode_steps: 150→20 (7.5x加速)
# 2. fm_n_samples: 80→5 (16x加速)  
# 3. fm_ode_method: rk4→euler (4x加速)
# 4. train_epochs: 100→3 (仅验证趋势)
# 总加速：约 400-500x

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

mkdir -p logs/fast_search

# ===== 搜索空间 =====
SIGMA_MAXS=(0.8 0.6 0.7)
RECON_WEIGHTS=(0.2 0.4 0.6)
SDE_NOISES=(0.1 0.06 0.08)

# ===== 数据集配置 =====
declare -A DATASETS
DATASETS["solar"]="137 ../../../dataset/Solar/ solar_AL.txt Solar 2"
DATASETS["traffic"]="862 ../../../dataset/traffic/ traffic.csv custom 3"
DATASETS["ecl"]="321 ../../../dataset/electricity/ electricity.csv custom 1"

# 在第25行后添加：
echo "DEBUG: DATASET=$DATASET"
echo "DEBUG: ENC_IN=$ENC_IN ROOT_PATH=$ROOT_PATH DATA_PATH=$DATA_PATH DATA_NAME=$DATA_NAME GPU=$GPU"

# 选择要运行的数据集（可修改）
DATASET=${1:-"solar"}  # 默认solar，可传参

# 解析配置
read ENC_IN ROOT_PATH DATA_PATH DATA_NAME GPU <<< "${DATASETS[$DATASET]}"

echo "===== 快速搜索: $DATASET (GPU $GPU) ====="
echo "特征维度: $ENC_IN"
echo "搜索组合: $((3*3*3)) = 27"

count=0
for sigma_max in "${SIGMA_MAXS[@]}"; do
for recon_w in "${RECON_WEIGHTS[@]}"; do
for sde_noise in "${SDE_NOISES[@]}"; do

    count=$((count+1))
    exp_name="${DATASET}_sm${sigma_max}_rw${recon_w}_nz${sde_noise}"
    
    echo ""
    echo "[$count/27] $exp_name"
    
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed 2021 \
        --root_path $ROOT_PATH \
        --data_path $DATA_PATH \
        --model_id ${exp_name} \
        --model SVQ \
        --data_name $DATASET \
        --data $DATA_NAME \
        --features M \
        --seq_len 96 \
        --label_len 48 \
        --pred_len 192 \
        --enc_in $ENC_IN --dec_in $ENC_IN --c_out $ENC_IN \
        --e_layers_c 2 \
        --n_heads_c 8 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --train_epochs 3 \
        --batch_size 16 \
        --test_batch_size 8 \
        --patience 2 \
        --gpu $GPU \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sigma_min 0.0001 \
        --fm_sigma_max ${sigma_max} \
        --fm_recon_weight ${recon_w} \
        --fm_sde_noise ${sde_noise} \
        --fm_ode_steps 20 \
        --fm_ode_method 'euler' \
        --fm_n_samples 5 \
        --learning_rate 0.0001 \
        2>&1 | tee logs/fast_search/${exp_name}.log

done
done
done

echo ""
echo "===== 搜索完成！提取最佳结果 ====="
echo ""

# 自动提取结果
grep -h "mse\|crps\|Test" logs/fast_search/${DATASET}_*.log | tail -30

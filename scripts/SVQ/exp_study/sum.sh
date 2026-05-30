#!/bin/bash

set -euo pipefail

# -----------All Datasets + Flow Matching SDE (flowing超参数, seeds=2021/2022/2023)--------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

GPU_ID="${1:-0}"
SEQ_LEN=96
PRED_LEN=192
LABEL_LEN=48
MODEL_NAME=SVQ

# Condition-model training mode:
#   USE_COND_PRETRAIN=1 -> load existing pretrain_checkpoints (recommended).
#   USE_COND_PRETRAIN=0 -> ignore pretrain and train condition model from scratch.
USE_COND_PRETRAIN="${USE_COND_PRETRAIN:-1}"
# Optional fine-tune switch when loading condition pretrain:
#   FINETUNE_COND=1 -> set --cond_pred_model_requires_grad
FINETUNE_COND="${FINETUNE_COND:-0}"
CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT:-./checkpoints/}"
PRETRAIN_CHECKPOINTS="${PRETRAIN_CHECKPOINTS:-../../../pretrain_checkpoints/}"

# Flowing step/sample budgets from 2021_joint_loss.sh
FM_ODE_STEPS=20
FM_N_SAMPLES=100
FM_N_SAMPLES_DEPART=1

SEEDS=(2021 2022 2023)

LOG_DIR="logs/sum_all_datasets_sde"
mkdir -p "${LOG_DIR}"
echo "[INFO] CHECKPOINTS_ROOT=${CHECKPOINTS_ROOT}"
echo "[INFO] PRETRAIN_CHECKPOINTS=${PRETRAIN_CHECKPOINTS}"

run_sum_sde() {
    local DATASET_TAG="$1"
    local ROOT_PATH="$2"
    local DATA_PATH="$3"
    local DATA_TYPE="$4"
    local DATA_NAME="$5"
    local ENC_IN="$6"
    local DEC_IN="$7"
    local C_OUT="$8"
    local E_LAYERS_C="$9"
    local N_HEADS_C="${10}"
    local D_MODEL_C="${11}"
    local D_FF="${12}"
    local DEPTH="${13}"
    local D_MODEL_D="${14}"
    local BATCH_SIZE="${15}"
    local TEST_BATCH_SIZE="${16}"
    local NUM_CODEBOOK="${17}"
    local CODEBOOK_SIZE="${18}"
    local FM_ODE_METHOD="${19}"
    local FM_SIGMA_MIN="${20}"
    local FM_SIGMA_MAX="${21}"
    local FM_RECON_WEIGHT="${22}"
    local FM_SDE_NOISE="${23}"

    for RANDOM_SEED in "${SEEDS[@]}"; do
        echo "===== [${DATASET_TAG}] FM(SDE) | seed=${RANDOM_SEED} ====="
        EXTRA_FLAGS=()
        if [[ "${USE_COND_PRETRAIN}" == "0" ]]; then
            EXTRA_FLAGS+=(--from_scrach)
        fi
        if [[ "${FINETUNE_COND}" == "1" ]]; then
            EXTRA_FLAGS+=(--cond_pred_model_requires_grad)
        fi
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed "${RANDOM_SEED}" \
            --checkpoints "${CHECKPOINTS_ROOT}" \
            --pretrain_checkpoints "${PRETRAIN_CHECKPOINTS}" \
            --root_path "${ROOT_PATH}" \
            --data_path "${DATA_PATH}" \
            --model_id "${DATASET_TAG}_${SEQ_LEN}_${PRED_LEN}_sum_sde_seed${RANDOM_SEED}" \
            --model "${MODEL_NAME}" \
            --data "${DATA_TYPE}" \
            --data_name "${DATA_NAME}" \
            --features M \
            --seq_len "${SEQ_LEN}" \
            --label_len "${LABEL_LEN}" \
            --pred_len "${PRED_LEN}" \
            --enc_in "${ENC_IN}" \
            --dec_in "${DEC_IN}" \
            --c_out "${C_OUT}" \
            --e_layers_c "${E_LAYERS_C}" \
            --n_heads_c "${N_HEADS_C}" \
            --d_model_c "${D_MODEL_C}" \
            --d_ff "${D_FF}" \
            --dropout 0.2 \
            --fc_dropout 0.2 \
            --head_dropout 0 \
            --depth "${DEPTH}" \
            --d_model_d "${D_MODEL_D}" \
            --num_workers 4 \
            --itr 1 \
            --train_epochs 100 \
            --batch_size "${BATCH_SIZE}" \
            --test_batch_size "${TEST_BATCH_SIZE}" \
            --patience 15 \
            --learning_rate 0.0001 \
            --des "sum_sde_${DATASET_TAG}" \
            --lradj type1 \
            --denoise_model PatchDN \
            --kernel_size 15 \
            --fourier_factor 1.0 \
            --svq 1 \
            --wFFN 0 \
            --num_codebook "${NUM_CODEBOOK}" \
            --codebook_size "${CODEBOOK_SIZE}" \
            --bias \
            "${EXTRA_FLAGS[@]}" \
            --gpu "${GPU_ID}" \
            --use_flow_matching \
            --fm_add_noise \
            --fm_use_sde \
            --fm_sde_noise "${FM_SDE_NOISE}" \
            --fm_ode_method "${FM_ODE_METHOD}" \
            --fm_ode_steps "${FM_ODE_STEPS}" \
            --fm_n_samples "${FM_N_SAMPLES}" \
            --fm_n_samples_depart "${FM_N_SAMPLES_DEPART}" \
            --fm_sigma_min "${FM_SIGMA_MIN}" \
            --fm_sigma_max "${FM_SIGMA_MAX}" \
            --fm_recon_weight "${FM_RECON_WEIGHT}" \
            2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_sde_${SEQ_LEN}_${PRED_LEN}_seed${RANDOM_SEED}.log"
    done
}

# 1) ETTm1
run_sum_sde \
    "ETTm1" \
    "../../../dataset/ETT-small/" \
    "ETTm1.csv" \
    "ETTm1" \
    "ETTm1" \
    7 7 7 \
    2 8 512 512 1 128 \
    128 64 \
    1 256 \
    "euler" 0.001 1.0 0.2 0.12

# 2) ETTm2
run_sum_sde \
    "ETTm2" \
    "../../../dataset/ETT-small/" \
    "ETTm2.csv" \
    "ETTm2" \
    "ETTm2" \
    7 7 7 \
    2 8 512 512 1 128 \
    128 64 \
    1 256 \
    "euler" 0.001 1.0 0.2 0.12

# 3) ECL
run_sum_sde \
    "ECL" \
    "../../../dataset/electricity/" \
    "electricity.csv" \
    "custom" \
    "ECL" \
    321 321 321 \
    2 8 512 512 2 128 \
    4 4 \
    2 256 \
    "euler" 0.001 0.8 0.3 0.10

# 4) Solar
run_sum_sde \
    "solar" \
    "../../../dataset/Solar/" \
    "solar_AL.txt" \
    "Solar" \
    "solar" \
    137 137 137 \
    2 8 256 512 1 128 \
    16 16 \
    1 1000 \
    "euler" 0.001 0.92 0.1 0.08

# 5) traffic
run_sum_sde \
    "traffic" \
    "../../../dataset/traffic/" \
    "traffic.csv" \
    "custom" \
    "traffic" \
    862 862 862 \
    3 16 256 256 1 128 \
    16 2 \
    2 512 \
    "euler" 0.001 0.8 0.18 0.1

# 6) weather
run_sum_sde \
    "weather" \
    "../../../dataset/weather/" \
    "weather.csv" \
    "custom" \
    "weather" \
    21 21 21 \
    2 8 256 512 1 256 \
    128 64 \
    1 256 \
    "euler" 0.001 0.8 0.2 0.10

echo "Done. Logs are in ${LOG_DIR}/"

#!/bin/bash

set -euo pipefail

# Multi-dataset strict comparison (hyper-parameter only).
# Datasets aligned from baseline sum.sh:
#   ETTm2, ECL, Solar, traffic, weather
#
# Usage:
#   bash other_datasets_strict_baseline_style_fm_vs_diff.sh [GPU_ID]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

GPU_ID="${1:-0}"
RANDOM_SEED=2021
SEQ_LEN=96
PRED_LEN=192
LABEL_LEN=48
MODEL_NAME=SVQ

# FM comparison defaults (kept fixed across datasets)
FM_ODE_METHOD=euler
FM_ODE_STEPS=20
FM_N_SAMPLES=100
FM_N_SAMPLES_DEPART=1
FM_SIGMA_MIN=0.001
FM_SIGMA_MAX=0.8
FM_RECON_WEIGHT=0.2

LOG_DIR="logs/strict_baseline_style_other"
mkdir -p "${LOG_DIR}"

run_pair() {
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

    # sum.sh 实际运行里 model_id 常表现为 96_192（变量拼接方式导致）
    local BASELINE_STYLE_MODEL_ID="${SEQ_LEN}_${PRED_LEN}_${DATASET_TAG}"

    COMMON_ARGS=(
        --is_training
        --seed "${RANDOM_SEED}"
        --root_path "${ROOT_PATH}"
        --data_path "${DATA_PATH}"
        --model "${MODEL_NAME}"
        --data "${DATA_TYPE}"
        --data_name "${DATA_NAME}"
        --features M
        --seq_len "${SEQ_LEN}"
        --label_len "${LABEL_LEN}"
        --pred_len "${PRED_LEN}"
        --enc_in "${ENC_IN}"
        --dec_in "${DEC_IN}"
        --c_out "${C_OUT}"
        --e_layers_c "${E_LAYERS_C}"
        --n_heads_c "${N_HEADS_C}"
        --d_model_c "${D_MODEL_C}"
        --d_ff "${D_FF}"
        --dropout 0.2
        --fc_dropout 0.2
        --head_dropout 0
        --depth "${DEPTH}"
        --d_model_d "${D_MODEL_D}"
        --num_workers 4
        --itr 1
        --train_epochs 100
        --batch_size "${BATCH_SIZE}"
        --test_batch_size "${TEST_BATCH_SIZE}"
        --patience 15
        --learning_rate 0.0001
        --des Exp
        --lradj type1
        --denoise_model PatchDN
        --kernel_size 15
        --fourier_factor 1.0
        --svq 1
        --wFFN 0
        --num_codebook "${NUM_CODEBOOK}"
        --codebook_size "${CODEBOOK_SIZE}"
        --bias
        --from_scrach
        --gpu "${GPU_ID}"
    )

    echo "===== [${DATASET_TAG}] Diffusion ====="
    python3 -u ../../../runner9_NS_transformer.py \
        "${COMMON_ARGS[@]}" \
        --model_id "${BASELINE_STYLE_MODEL_ID}_strict_diff" \
        --timesteps 100 \
        --type_sampler DPM_solver \
        --DPMsolver_step 20 \
        --parameterization x_start \
        2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_diff_${SEQ_LEN}_${PRED_LEN}.log"

    echo "===== [${DATASET_TAG}] Flow Matching ====="
    python3 -u ../../../runner9_NS_transformer.py \
        "${COMMON_ARGS[@]}" \
        --model_id "${BASELINE_STYLE_MODEL_ID}_strict_fm" \
        --use_flow_matching \
        --fm_ode_method "${FM_ODE_METHOD}" \
        --fm_ode_steps "${FM_ODE_STEPS}" \
        --fm_n_samples "${FM_N_SAMPLES}" \
        --fm_n_samples_depart "${FM_N_SAMPLES_DEPART}" \
        --fm_sigma_min "${FM_SIGMA_MIN}" \
        --fm_sigma_max "${FM_SIGMA_MAX}" \
        --fm_recon_weight "${FM_RECON_WEIGHT}" \
        2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_fm_${SEQ_LEN}_${PRED_LEN}.log"
}

# 1) ETTm2
run_pair \
    "ETTm2" \
    "../../../dataset/ETT-small/" \
    "ETTm2.csv" \
    "ETTm2" \
    "ETTm2" \
    7 7 7 \
    2 8 512 512 1 128 \
    128 64 \
    1 256

# 2) ECL
run_pair \
    "ECL" \
    "../../../dataset/electricity/" \
    "electricity.csv" \
    "custom" \
    "ECL" \
    321 321 321 \
    2 8 512 512 2 128 \
    4 4 \
    2 256

# 3) Solar
run_pair \
    "solar" \
    "../../../dataset/Solar/" \
    "solar_AL.txt" \
    "Solar" \
    "solar" \
    137 137 137 \
    2 8 256 512 1 128 \
    16 16 \
    1 1000

# 4) traffic
run_pair \
    "traffic" \
    "../../../dataset/traffic/" \
    "traffic.csv" \
    "custom" \
    "traffic" \
    862 862 862 \
    3 16 256 256 1 128 \
    16 2 \
    2 512

# 5) weather
run_pair \
    "weather" \
    "../../../dataset/weather/" \
    "weather.csv" \
    "custom" \
    "weather" \
    21 21 21 \
    2 8 256 512 1 256 \
    128 64 \
    1 256

echo "Done. Logs are in scripts/SVQ/exp_study/${LOG_DIR}/"

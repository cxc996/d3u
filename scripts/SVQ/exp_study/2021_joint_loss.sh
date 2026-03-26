#!/bin/bash

set -euo pipefail

# Total comparison script:
# Diffusion vs FM(ODE) vs FM(ODE+Noise) vs FM(SDE) vs CP-WRFM(ODE) vs CP-WRFM(SDE-only)
# on D3U, with baseline-style dataset hyper-params.
# Note: Diffusion loss remains standard single-term MSE in code.
# FM branches use joint loss when fm_recon_weight > 0; CP-WRFM additionally includes prior/point losses.
#
# Datasets:
#   ETTm1, ETTm2, ECL, Solar, traffic, weather
#
# Usage:
#   bash 2021_joint_loss.sh [GPU_ID]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Physical GPU selection:
# Use the first script arg as physical GPU id (0-based), default 1 => "second physical GPU".
# After CUDA_VISIBLE_DEVICES remap, always use logical gpu 0 inside PyTorch.
PHYS_GPU_ID="${1:-1}"
export CUDA_VISIBLE_DEVICES="${PHYS_GPU_ID}"
GPU_ID="0"
RANDOM_SEED=2021
SEQ_LEN=96
PRED_LEN=192
LABEL_LEN=48
MODEL_NAME=SVQ

# Fair comparison budgets across 4 models:
# Diffusion uses DPMsolver_step=20 and n_z_samples=100 (from config).
# FM and FM+SDE are aligned to the same step/sample budgets below.
FAIR_DPM_STEPS=20
FAIR_FM_ODE_STEPS=20
FAIR_FM_N_SAMPLES=100
FAIR_FM_N_SAMPLES_DEPART=1

# Joint-loss comparison:
# 1: compare only Diffusion vs FM(ODE-no-noise), and force FM recon weight to 0
# 0: run all FM variants and CP-WRFM variants with per-dataset fm_recon_weight (>0 => joint loss)
COMPARE_BACKBONE_ONLY=0
FAIR_FM_RECON_WEIGHT=0.0

# CP-WRFM hyper-params
CP_PRIOR_LOSS_WEIGHT=0.05
CP_POINT_LOSS_WEIGHT=0.1
CP_SIGMA_FLOOR=0.03
CP_HORIZON_WEIGHT_LAMBDA=0.5

LOG_DIR="logs/joint_loss_cpwrfm"
mkdir -p "${LOG_DIR}"

run_triplet() {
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

    local EFFECTIVE_FM_RECON_WEIGHT="${FM_RECON_WEIGHT}"
    if [[ "${COMPARE_BACKBONE_ONLY}" == "1" ]]; then
        EFFECTIVE_FM_RECON_WEIGHT="${FAIR_FM_RECON_WEIGHT}"
    fi
    if awk "BEGIN {exit !(${EFFECTIVE_FM_RECON_WEIGHT} <= 0)}"; then
        echo "[WARN] ${DATASET_TAG}: fm_recon_weight=${EFFECTIVE_FM_RECON_WEIGHT} <= 0, override to 0.1 for joint-loss run."
        EFFECTIVE_FM_RECON_WEIGHT="0.1"
    fi

    local MODEL_ID_BASE="${SEQ_LEN}_${PRED_LEN}_${DATASET_TAG}"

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
        --gpu "${GPU_ID}"
    )

    # echo "===== [${DATASET_TAG}] 1/6 Diffusion ====="
    # python3 -u ../../../runner9_NS_transformer.py \
    #     "${COMMON_ARGS[@]}" \
    #     --model_id "${MODEL_ID_BASE}_diff" \
    #     --timesteps 100 \
    #     --type_sampler DPM_solver \
    #     --DPMsolver_step "${FAIR_DPM_STEPS}" \
    #     --parameterization x_start \
    #     2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_diff_${SEQ_LEN}_${PRED_LEN}_2021.log"

    # echo "===== [${DATASET_TAG}] 2/6 FM (ODE, no extra noise) ====="
    # python3 -u ../../../runner9_NS_transformer.py \
    #     "${COMMON_ARGS[@]}" \
    #     --model_id "${MODEL_ID_BASE}_fm" \
    #     --use_flow_matching \
    #     --no_fm_add_noise \
    #     --fm_ode_method "${FM_ODE_METHOD}" \
    #     --fm_ode_steps "${FAIR_FM_ODE_STEPS}" \
    #     --fm_n_samples "${FAIR_FM_N_SAMPLES}" \
    #     --fm_n_samples_depart "${FAIR_FM_N_SAMPLES_DEPART}" \
    #     --fm_sigma_min "${FM_SIGMA_MIN}" \
    #     --fm_sigma_max "${FM_SIGMA_MAX}" \
    #     --fm_recon_weight "${EFFECTIVE_FM_RECON_WEIGHT}" \
    #     2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_fm_${SEQ_LEN}_${PRED_LEN}_2021.log"

    if [[ "${COMPARE_BACKBONE_ONLY}" != "1" ]]; then
    #     echo "===== [${DATASET_TAG}] 3/6 FM (ODE + Noise) ====="
    #     python3 -u ../../../runner9_NS_transformer.py \
    #         "${COMMON_ARGS[@]}" \
    #         --model_id "${MODEL_ID_BASE}_fm_noise" \
    #         --use_flow_matching \
    #         --fm_add_noise \
    #         --fm_ode_method "${FM_ODE_METHOD}" \
    #         --fm_ode_steps "${FAIR_FM_ODE_STEPS}" \
    #         --fm_n_samples "${FAIR_FM_N_SAMPLES}" \
    #         --fm_n_samples_depart "${FAIR_FM_N_SAMPLES_DEPART}" \
    #         --fm_sigma_min "${FM_SIGMA_MIN}" \
    #         --fm_sigma_max "${FM_SIGMA_MAX}" \
    #         --fm_recon_weight "${EFFECTIVE_FM_RECON_WEIGHT}" \
    #         2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_fm_noise_${SEQ_LEN}_${PRED_LEN}_2021.log"

    #     echo "===== [${DATASET_TAG}] 4/6 FM (SDE) ====="
    #     python3 -u ../../../runner9_NS_transformer.py \
    #         "${COMMON_ARGS[@]}" \
    #         --model_id "${MODEL_ID_BASE}_fm_sde" \
    #         --use_flow_matching \
    #         --fm_add_noise \
    #         --fm_use_sde \
    #         --fm_sde_noise "${FM_SDE_NOISE}" \
    #         --fm_ode_method "${FM_ODE_METHOD}" \
    #         --fm_ode_steps "${FAIR_FM_ODE_STEPS}" \
    #         --fm_n_samples "${FAIR_FM_N_SAMPLES}" \
    #         --fm_n_samples_depart "${FAIR_FM_N_SAMPLES_DEPART}" \
    #         --fm_sigma_min "${FM_SIGMA_MIN}" \
    #         --fm_sigma_max "${FM_SIGMA_MAX}" \
    #         --fm_recon_weight "${EFFECTIVE_FM_RECON_WEIGHT}" \
    #         2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_fm_sde_${SEQ_LEN}_${PRED_LEN}_2021.log"

        echo "===== [${DATASET_TAG}] 5/6 CP-WRFM (ODE) ====="
        python3 -u ../../../runner9_NS_transformer.py \
            "${COMMON_ARGS[@]}" \
            --model_id "${MODEL_ID_BASE}_cpwrfm" \
            --use_flow_matching \
            --use_cond_prior_flow \
            --no_fm_add_noise \
            --fm_ode_method "${FM_ODE_METHOD}" \
            --fm_ode_steps "${FAIR_FM_ODE_STEPS}" \
            --fm_n_samples "${FAIR_FM_N_SAMPLES}" \
            --fm_n_samples_depart "${FAIR_FM_N_SAMPLES_DEPART}" \
            --fm_sigma_min "${FM_SIGMA_MIN}" \
            --fm_sigma_max "${FM_SIGMA_MAX}" \
            --fm_recon_weight "${EFFECTIVE_FM_RECON_WEIGHT}" \
            --prior_loss_weight "${CP_PRIOR_LOSS_WEIGHT}" \
            --point_loss_weight "${CP_POINT_LOSS_WEIGHT}" \
            --prior_sigma_floor "${CP_SIGMA_FLOOR}" \
            --fm_use_weighted_loss \
            --fm_horizon_weight_lambda "${CP_HORIZON_WEIGHT_LAMBDA}" \
            2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_cpwrfm_${SEQ_LEN}_${PRED_LEN}_2021.log"

        echo "===== [${DATASET_TAG}] 6/6 CP-WRFM (SDE-only) ====="
        python3 -u ../../../runner9_NS_transformer.py \
            "${COMMON_ARGS[@]}" \
            --model_id "${MODEL_ID_BASE}_cpwrfm_sde" \
            --use_flow_matching \
            --use_cond_prior_flow \
            --no_fm_add_noise \
            --fm_use_sde \
            --fm_sde_noise "${FM_SDE_NOISE}" \
            --fm_ode_method "${FM_ODE_METHOD}" \
            --fm_ode_steps "${FAIR_FM_ODE_STEPS}" \
            --fm_n_samples "${FAIR_FM_N_SAMPLES}" \
            --fm_n_samples_depart "${FAIR_FM_N_SAMPLES_DEPART}" \
            --fm_sigma_min "${FM_SIGMA_MIN}" \
            --fm_sigma_max "${FM_SIGMA_MAX}" \
            --fm_recon_weight "${EFFECTIVE_FM_RECON_WEIGHT}" \
            --prior_loss_weight "${CP_PRIOR_LOSS_WEIGHT}" \
            --point_loss_weight "${CP_POINT_LOSS_WEIGHT}" \
            --prior_sigma_floor "${CP_SIGMA_FLOOR}" \
            --fm_use_weighted_loss \
            --fm_horizon_weight_lambda "${CP_HORIZON_WEIGHT_LAMBDA}" \
            2>&1 | tee "${LOG_DIR}/${DATASET_TAG}_cpwrfm_sde_${SEQ_LEN}_${PRED_LEN}_2021.log"
    else
        echo "===== [${DATASET_TAG}] Skip FM+Noise, FM+SDE, and CP-WRFM in backbone-only mode ====="
    fi
}


# local FM_SIGMA_MIN="${20}"
# local FM SIGMA MAX="${21}
# local FM_RECON _WEIGHT="${22}'
# local FM_SDE_NOISE="${23}"

# 1) ETTm1
run_triplet \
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
run_triplet \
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
run_triplet \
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
run_triplet \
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
run_triplet \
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
run_triplet \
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

if [[ "${COMPARE_BACKBONE_ONLY}" == "1" ]]; then
    echo "Done (backbone-only fair comparison). FM recon weight forced to ${FAIR_FM_RECON_WEIGHT}."
fi
echo "Done. Logs are in scripts/SVQ/exp_study/${LOG_DIR}/"

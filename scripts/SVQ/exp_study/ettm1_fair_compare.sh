#!/bin/bash

set -euo pipefail

# Fair FM vs Diffusion comparison on ETTm1 (seq=96, pred=192)
# Usage:
#   bash ettm1_fair_compare.sh [GPU_ID]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

GPU_ID="${1:-1}"

seq_len=96
pred_len=192
model_name=SVQ
root_path_name=../../../dataset/ETT-small/
data_path_name=ETTm1.csv
model_id_name=ETTm1
data_name=ETTm1
random_seed=2021

mkdir -p logs/fair_compare

# ===== Shared settings (must stay the same for fair module comparison) =====
COMMON_ARGS=(
    --is_training
    --seed "${random_seed}"
    --root_path "${root_path_name}"
    --data_path "${data_path_name}"
    --model "${model_name}"
    --data "${data_name}"
    --data_name "${model_id_name}"
    --features M
    --seq_len "${seq_len}"
    --label_len 48
    --pred_len "${pred_len}"
    --enc_in 7
    --dec_in 7
    --c_out 7
    --e_layers_c 2
    --n_heads_c 8
    --d_model_c 512
    --d_ff 512
    --dropout 0.2
    --fc_dropout 0.2
    --head_dropout 0
    --depth 1
    --d_model_d 128
    --num_workers 4
    --itr 1
    --train_epochs 100
    --batch_size 128
    --test_batch_size 64
    --patience 15
    --lradj type1
    --learning_rate 0.0001
    --denoise_model PatchDN
    --kernel_size 15
    --fourier_factor 1.0
    --svq 1
    --wFFN 0
    --num_codebook 1
    --codebook_size 256
    --bias
    --from_scrach
    --gpu "${GPU_ID}"
)

echo "===== [1/2] Diffusion fair run (DPM-Solver, 20 steps) ====="
python -u ../../../runner9_NS_transformer.py \
    "${COMMON_ARGS[@]}" \
    --model_id "${model_id_name}_${seq_len}_${pred_len}_diff_fair" \
    --des DiffFair \
    --timesteps 100 \
    --type_sampler DPM_solver \
    --DPMsolver_step 20 \
    --parameterization x_start \
    2>&1 | tee "logs/fair_compare/ettm1_diff_fair_${seq_len}_${pred_len}.log"

echo "===== [2/2] Flow Matching fair run (Euler, 20 steps, no SDE) ====="
python -u ../../../runner9_NS_transformer.py \
    "${COMMON_ARGS[@]}" \
    --model_id "${model_id_name}_${seq_len}_${pred_len}_fm_fair" \
    --des FMFair \
    --use_flow_matching \
    --fm_ode_method euler \
    --fm_ode_steps 20 \
    --fm_n_samples 20 \
    --fm_sigma_min 0.001 \
    --fm_sigma_max 0.8 \
    --fm_recon_weight 0.2 \
    2>&1 | tee "logs/fair_compare/ettm1_fm_fair_${seq_len}_${pred_len}.log"

echo "Done. Logs are in scripts/SVQ/exp_study/logs/fair_compare/"

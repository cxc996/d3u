#!/bin/bash
set -euo pipefail

# -----------Traffic + Flow Matching SDE - SOTA探索（DeepSpeed 分布式版）--------------

# 进入脚本所在目录（可选：确保相对路径稳定）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ===== Conda 环境 =====
# === 自动定位 conda.sh（不同镜像路径不一样）===
if [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
  source /opt/conda/etc/profile.d/conda.sh
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/usr/local/miniconda/etc/profile.d/conda.sh" ]; then
  source /usr/local/miniconda/etc/profile.d/conda.sh
elif [ -f "/usr/local/anaconda/etc/profile.d/conda.sh" ]; then
  source /usr/local/anaconda/etc/profile.d/conda.sh
else
  echo "[ERROR] conda.sh not found. Please locate conda.sh in this container."
  echo "[HINT] try: find / -name conda.sh 2>/dev/null | head -n 20"
  exit 1
fi

conda activate D3U


# ===== 平台分布式环境变量（按你截图的平台）=====
export MASTER_ADDR="${VC_WORKER_HOSTS_0}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NODE_RANK="${VC_TASK_INDEX:-0}"

# NNODES：优先 VC_WORKER_NUM；如果平台给了 hosts 列表也能自动数出来
NNODES="${NNODES:-${VC_WORKER_NUM:-}}"
if [ -z "${NNODES}" ] && [ -n "${VC_WORKER_HOSTS:-}" ]; then
  NNODES=$(echo "$VC_WORKER_HOSTS" | tr ", " "\n" | sed "/^$/d" | wc -l | tr -d " ")
fi
export NNODES="${NNODES:-1}"

# 你说每台机器 4 张卡：这里固定成 4（更稳，不依赖 torch 检测）
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

echo "[INFO] MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT NNODES=$NNODES NODE_RANK=$NODE_RANK NPROC_PER_NODE=$NPROC_PER_NODE"
which python
python -V
which deepspeed || true
deepspeed --version || true

# ===== 日志：只让全局 RANK=0 写文件，其他 rank 只输出到 stdout，避免并发写乱 =====
tee_rank0() {
  local logfile="$1"
  if [ "${RANK:-0}" = "0" ]; then
    tee "$logfile"
  else
    cat
  fi
}

# ===== 你的实验固定配置 =====
seq_len=96
model_name=SVQ
root_path_name='../../../dataset/traffic/'
data_path_name=traffic.csv
model_id_name=traffic
data_name='custom'

random_seed=2021
mkdir -p logs

# ===== 公共参数（去掉了 --gpu 1）=====
COMMON_ARGS=(
  --is_training
  --seed "$random_seed"
  --root_path "$root_path_name"
  --data_path "$data_path_name"
  --model "$model_name"
  --data_name "$model_id_name"
  --data "$data_name"
  --features M
  --seq_len "$seq_len"
  --label_len 48
  --pred_len 192
  --enc_in 862
  --dec_in 862
  --c_out 862
  --e_layers_c 3
  --n_heads_c 16
  --d_model_c 256
  --d_ff 256
  --dropout 0.2
  --fc_dropout 0.2
  --head_dropout 0
  --depth 1
  --d_model_d 128
  --num_workers 4
  --itr 1
  --train_epochs 100
  --batch_size 8
  --test_batch_size 2
  --patience 15
  --des "Traffic_SOTA"
  --lradj "type1"
  --denoise_model "PatchDN"
  --kernel_size 15
  --fourier_factor 1.0
  --svq 1
  --wFFN 0
  --num_codebook 2
  --codebook_size 512
  --bias
  --from_scrach
  --use_residual 1
  --use_flow_matching
  --fm_use_sde
  --fm_sigma_min 0.001
  --fm_ode_steps 50
  --fm_ode_method "rk4"
  --fm_n_samples 100
  --learning_rate 0.0001
)

# ===== 统一的 DeepSpeed 运行函数 =====
run_ds() {
  local model_id="$1"
  local logfile="$2"
  shift 2

  echo "[RUN] model_id=$model_id log=$logfile"

  deepspeed \
    --num_nodes "${NNODES}" \
    --num_gpus "${NPROC_PER_NODE}" \
    --master_addr "${MASTER_ADDR}" \
    --master_port "${MASTER_PORT}" \
    --node_rank "${NODE_RANK}" \
    ../../../runner9_NS_transformer.py \
      --model_id "${model_id}" \
      "${COMMON_ARGS[@]}" \
      "$@" \
    2>&1 | tee_rank0 "$logfile"
}

# ===== 实验1: 微调 FM_SIGMA_MAX =====
echo "===== 实验1: 微调 FM_SIGMA_MAX (0.6-0.9) ====="
for FM_SIGMA_MAX in 0.6 0.7 0.85 0.9
do
  run_ds \
    "${model_id_name}_${seq_len}_192_sota_sigmax${FM_SIGMA_MAX}" \
    "logs/traffic_sota_sigmax${FM_SIGMA_MAX}.log" \
    --fm_sde_noise 0.1 \
    --fm_sigma_max "${FM_SIGMA_MAX}" \
    --fm_recon_weight 0.2
done

# ===== 实验2: 微调 sde_noise =====
echo "===== 实验2: 微调 sde_noise (0.08-0.15) ====="
for FM_SDE_NOISE in 0.08 0.09 0.12 0.15
do
  run_ds \
    "${model_id_name}_${seq_len}_192_sota_noise${FM_SDE_NOISE}" \
    "logs/traffic_sota_noise${FM_SDE_NOISE}.log" \
    --fm_sde_noise "${FM_SDE_NOISE}" \
    --fm_sigma_max 0.8 \
    --fm_recon_weight 0.2
done

# ===== 实验3: 微调 FM_RECON_WEIGHT =====
echo "===== 实验3: 微调 FM_RECON_WEIGHT (0.1-0.4) ====="
for FM_RECON_WEIGHT in 0.1 0.15 0.25 0.3 0.4
do
  run_ds \
    "${model_id_name}_${seq_len}_192_sota_recon${FM_RECON_WEIGHT}" \
    "logs/traffic_sota_recon${FM_RECON_WEIGHT}.log" \
    --fm_sde_noise 0.1 \
    --fm_sigma_max 0.8 \
    --fm_recon_weight "${FM_RECON_WEIGHT}"
done

# ===== 实验4: ODE步数与采样数联合优化 =====
echo "===== 实验4: ODE步数与采样数联合优化 ====="
for FM_ODE_STEPS in 40 60 80
do
  for FM_N_SAMPLES in 80 120 150
  do
    run_ds \
      "${model_id_name}_${seq_len}_192_sota_steps${FM_ODE_STEPS}_samples${FM_N_SAMPLES}" \
      "logs/traffic_sota_steps${FM_ODE_STEPS}_samples${FM_N_SAMPLES}.log" \
      --fm_sde_noise 0.1 \
      --fm_sigma_max 0.8 \
      --fm_recon_weight 0.2 \
      --fm_ode_steps "${FM_ODE_STEPS}" \
      --fm_n_samples "${FM_N_SAMPLES}"
  done
done

# ===== 实验5: 最优参数组合候选 =====
echo "===== 实验5: 最优组合验证 ====="

# 候选1
run_ds \
  "${model_id_name}_${seq_len}_192_sota_best1" \
  "logs/traffic_sota_best1.log" \
  --train_epochs 120 \
  --patience 18 \
  --des "Traffic_SOTA_best1" \
  --fm_sde_noise 0.1 \
  --fm_sigma_max 0.85 \
  --fm_recon_weight 0.15 \
  --fm_ode_steps 60 \
  --fm_n_samples 120

# 候选2
run_ds \
  "${model_id_name}_${seq_len}_192_sota_best2" \
  "logs/traffic_sota_best2.log" \
  --dropout 0.18 \
  --fc_dropout 0.18 \
  --des "Traffic_SOTA_best2" \
  --fm_sde_noise 0.1 \
  --fm_sigma_max 0.65 \
  --fm_recon_weight 0.4 \
  --fm_ode_steps 50 \
  --fm_n_samples 100 \
  --learning_rate 0.0005

# 候选3
run_ds \
  "${model_id_name}_${seq_len}_192_sota_best3" \
  "logs/traffic_sota_best3.log" \
  --des "Traffic_SOTA_best3" \
  --fm_sde_noise 0.1 \
  --fm_sigma_max 0.5 \
  --fm_recon_weight 0.5 \
  --fm_ode_steps 50 \
  --fm_n_samples 100 \
  --learning_rate 0.001

echo ""
echo "========================================"
echo "✓ Traffic SOTA探索完成！（DeepSpeed 分布式版）"
echo "========================================"

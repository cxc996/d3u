#!/bin/bash

# -----------Traffic + Flow Matching ODE 版本--------------

# Activate conda environment
source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/traffic/'
data_path_name=traffic.csv
model_id_name=traffic
data_name='custom'

random_seed=2021

# 创建日志目录
mkdir -p logs

# for pred_len in 96 192 336 720
for pred_len in 192
do
    echo "========================================"
    echo "训练 Traffic 预测长度: ${pred_len} (SVQ + ODE)"
    echo "========================================"
    
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len} \
        --model $model_name \
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.2 \
        --fc_dropout 0.2 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 128 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 100 \
        --batch_size 8 \
        --test_batch_size 2 \
        --patience 20 \
        --des 'TimeFlowODE' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --use_gpu True \
        --devices 0,1,2,3 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --learning_rate 0.0001 \
        --fm_ode_steps 30 \
        --fm_ode_method 'rk4' \
        --fm_sigma_max 1.0 \
        --fm_recon_weight 0.0 \
        --fm_n_samples 20 \
        --fm_n_samples_depart 1 \
        2>&1 | tee logs/traffic_ode_${seq_len}_${pred_len}.log
done

echo ""
echo "========================================"
echo "✓ Traffic ODE 训练完成！"
echo "========================================"
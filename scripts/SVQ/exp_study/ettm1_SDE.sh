#!/bin/bash

seq_len=96
pred_len=192
model_name=SVQ
root_path_name=../../../dataset/ETT-small/
data_path_name=ETTm1.csv
model_id_name=ETTm1
data_name=ETTm1
random_seed=2021

# ===== 最终锁定配置（已验证最优）=====
FM_SIGMA_MIN=0.001       
FM_SIGMA_MAX=0.8         # 回退锁定
FM_ODE_STEPS=50          # 回退锁定
FM_N_SAMPLES=80          # 锁定
FM_RECON_WEIGHT=0.2      # 锁定
FM_SDE_NOISE=0.10        # 回退锁定

for pred_len in 192
do
    python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id ${model_id_name}_${seq_len}_${pred_len}_final \
        --model $model_name \
        --data $data_name \
        --data_name $model_id_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 7 \
        --dec_in 7 \
        --c_out 7 \
        --e_layers_c 2 \
        --n_heads_c 8 \
        --d_model_c 256 \
        --d_ff 256 \
        --dropout 0.3 \
        --fc_dropout 0.3 \
        --head_dropout 0 \
        --depth 1 \
        --d_model_d 64 \
        --num_workers 4 \
        --itr 1 \
        --train_epochs 150 \
        --batch_size 64 \
        --test_batch_size 32 \
        --patience 20 \
        --des 'Final' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 256 \
        --gpu 1 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --fm_use_sde \
        --fm_sde_noise ${FM_SDE_NOISE} \
        --fm_sigma_min ${FM_SIGMA_MIN} \
        --fm_sigma_max ${FM_SIGMA_MAX} \
        --fm_recon_weight ${FM_RECON_WEIGHT} \
        --fm_ode_steps ${FM_ODE_STEPS} \
        --fm_ode_method 'rk4' \
        --fm_n_samples ${FM_N_SAMPLES} \
        --learning_rate 0.00005 \
        2>&1 | tee logs/ettm1_final_${seq_len}_${pred_len}.log
done
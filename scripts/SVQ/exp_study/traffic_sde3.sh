# -----------Traffic + Flow Matching SDE - SOTA探索--------------

source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ
root_path_name='../../../dataset/traffic/'
data_path_name=traffic.csv
model_id_name=traffic
data_name='custom'

random_seed=2021
mkdir -p logs

# ===== 实验4: ODE步数与采样数联合优化 =====
echo "===== 实验4: ODE步数与采样数联合优化 ====="

for FM_ODE_STEPS in 40 60 80
do
    for FM_N_SAMPLES in 80 120 150
    do
        python -u ../../../runner9_NS_transformer.py \
            --is_training \
            --seed $random_seed \
            --root_path $root_path_name \
            --data_path $data_path_name \
            --model_id ${model_id_name}_${seq_len}_192_sota_steps${FM_ODE_STEPS}_samples${FM_N_SAMPLES} \
            --model $model_name \
            --data_name $model_id_name \
            --data $data_name \
            --features M \
            --seq_len $seq_len \
            --label_len 48 \
            --pred_len 192 \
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
            --patience 15 \
            --des 'Traffic_SOTA' \
            --lradj 'type1' \
            --denoise_model 'PatchDN' \
            --kernel_size 15 \
            --fourier_factor 1.0 \
            --svq 1 \
            --wFFN 0 \
            --num_codebook 2 \
            --codebook_size 512 \
            --gpu 2 \
            --bias \
            --from_scrach \
            --use_residual 1 \
            --use_flow_matching \
            --fm_use_sde \
            --fm_sde_noise 0.1 \
            --fm_sigma_min 0.001 \
            --fm_sigma_max 0.8 \
            --fm_recon_weight 0.2 \
            --fm_ode_steps ${FM_ODE_STEPS} \
            --fm_ode_method 'rk4' \
            --fm_n_samples ${FM_N_SAMPLES} \
            --learning_rate 0.0001 \
            2>&1 | tee logs/traffic_sota_steps${FM_ODE_STEPS}_samples${FM_N_SAMPLES}.log
    done
done

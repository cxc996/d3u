# -----------目前最好的配置--------------

seq_len=96
# pred_len=192
model_name=SVQ
root_path_name=../../../dataset/ETT-small/
data_path_name=ETTm2.csv
model_id_name=ETTm2
data_name=ETTm2

random_seed=2021
# for pred_len in 96 192 336 720
for pred_len in 192
do
python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id $model_id_name'_'$seq_len'_'$pred_len \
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
        --des 'FixedFlowMatch' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 15 \
        --fourier_factor 1.0 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 1 \
        --codebook_size 256 \
        --gpu 1 \
        --use_multi_gpu True \
        --devices '0,1,2,3' \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --learning_rate 0.00005 \
        --fm_ode_steps 30 \
        --fm_ode_method 'rk4' \
        --fm_sigma_min 0.01 \
        --fm_sigma_max 0.2 \
        --fm_recon_weight 0.01 \
        --fm_n_samples 20 \
        --fm_n_samples_depart 1 \
        --fm_add_noise \
        --fm_init_noise_scale 0.2 \
        --fm_step_noise_scale 0.8 \
        2>&1 | tee logs/ettm2_sde_$seq_len-$pred_len.log
done


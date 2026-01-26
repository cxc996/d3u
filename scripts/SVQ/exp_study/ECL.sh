seq_len=96
pred_len=192
model_name=SVQ

root_path_name='../../../dataset/electricity/'
data_path_name=electricity.csv
model_id_name=ECL
data_name='custom'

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
        --data_name $model_id_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 321 \
        --dec_in 321 \
        --c_out 321 \
        --e_layers_c 3 \
        --n_heads_c 8 \
        --d_model_c 512 \
        --d_ff 1024 \
        --dropout 0.1 \
        --fc_dropout 0.1 \
        --head_dropout 0 \
        --depth 2 \
        --d_model_d 256 \
        --num_workers 8 \
        --itr 1 \
        --train_epochs 50 \
        --batch_size 8 \
        --test_batch_size 8 \
        --patience 10 \
        --des 'LargeScaleFlowMatch' \
        --lradj 'type1' \
        --denoise_model 'PatchDN' \
        --kernel_size 25 \
        --fourier_factor 0.5 \
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2 \
        --codebook_size 512 \
        --gpu 1 \
        --bias \
        --from_scrach \
        --use_residual 1 \
        --use_flow_matching \
        --learning_rate 0.0005 \
        --fm_ode_steps 50 \
        --fm_ode_method 'rk4' \
        --fm_sigma_min 0.01 \
        --fm_sigma_max 0.5 \
        --fm_recon_weight 0.005 \
        --fm_n_samples 10 \
        --fm_n_samples_depart 1 \
        --fm_add_noise \
        --fm_init_noise_scale 0.5 \
        --fm_step_noise_scale 0.5 \
        2>&1 | tee logs/ecl_$seq_len-$pred_len.log
done

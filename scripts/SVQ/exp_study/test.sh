# 第一步实验：WaveletBandDN vs 原始PatchDN

# ✅ 选择一个显存相对空闲的 GPU
export CUDA_VISIBLE_DEVICES=0

# === 配置参数（参考 ettm1.sh）===
seq_len=96
pred_len=96
model_name=SVQ
root_path_name=../../../dataset/ETT-small/
data_path_name=ETTm1.csv
model_id_name=ETTm1
data_name=ETTm1
random_seed=2021

# # === 实验1: 原始基线 (PatchDN) ===
# python -u ../../../runner9_NS_transformer.py \
#   --is_training \
#   --seed $random_seed \
#   --root_path $root_path_name \
#   --data_path $data_path_name \
#   --model_id ${model_id_name}_${seq_len}_${pred_len} \
#   --model $model_name \
#   --data $data_name \
#   --data_name $model_id_name \
#   --features M \
#   --seq_len $seq_len \
#   --label_len 48 \
#   --pred_len $pred_len \
#   --enc_in 7 \
#   --dec_in 7 \
#   --c_out 7 \
#   --e_layers_c 2 \
#   --n_heads_c 8 \
#   --d_model_c 512 \
#   --d_ff 512 \
#   --dropout 0.2 \
#   --fc_dropout 0.2 \
#   --head_dropout 0 \
#   --depth 1 \
#   --d_model_d 128 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 128 \
#   --test_batch_size 64 \
#   --des 'Baseline_PatchDN' \
#   --lradj 'type1' \
#   --denoise_model 'PatchDN' \
#   --kernel_size 15 \
#   --fourier_factor 1.0 \
#   --svq 1 \
#   --wFFN 0 \
#   --num_codebook 1 \
#   --codebook_size 256 \
#   --type_sampler 'DPM_solver' \
#   --DPMsolver_step 20 \
#   --gpu 0 \
#   --parameterization "x_start" \
#   --bias \
#   --from_scrach

# === 实验2: WaveletBandDN (独立参数) ===
python -u ../../../runner9_NS_transformer.py \
  --is_training \
  --seed $random_seed \
  --root_path $root_path_name \
  --data_path $data_path_name \
  --model_id ${model_id_name}_${seq_len}_${pred_len} \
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
  --d_model_c 512 \
  --d_ff 512 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --depth 1 \
  --d_model_d 128 \
  --num_workers 4 \
  --itr 1 \
  --train_epochs 100 \
  --timesteps 100 \
  --batch_size 128 \
  --test_batch_size 64 \
  --des 'WaveletBandDN_Independent' \
  --lradj 'type1' \
  --denoise_model 'WaveletBandDN' \
  --wavelet db4 \
  --wavelet_level 3 \
  --shared_band_params 0 \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 256 \
  --type_sampler 'DPM_solver' \
  --DPMsolver_step 20 \
  --gpu 0 \
  --parameterization "x_start" \
  --bias \
  --from_scrach

# === 实验3: WaveletBandDN (共享参数) ===
python -u ../../../runner9_NS_transformer.py \
  --is_training \
  --seed $random_seed \
  --root_path $root_path_name \
  --data_path $data_path_name \
  --model_id ${model_id_name}_${seq_len}_${pred_len} \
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
  --d_model_c 512 \
  --d_ff 512 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --depth 1 \
  --d_model_d 128 \
  --num_workers 4 \
  --itr 1 \
  --train_epochs 100 \
  --timesteps 100 \
  --batch_size 128 \
  --test_batch_size 64 \
  --des 'WaveletBandDN_Shared' \
  --lradj 'type1' \
  --denoise_model 'WaveletBandDN' \
  --wavelet db4 \
  --wavelet_level 3 \
  --shared_band_params 1 \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 256 \
  --type_sampler 'DPM_solver' \
  --DPMsolver_step 20 \
  --gpu 0 \
  --parameterization "x_start" \
  --bias \
  --from_scrach
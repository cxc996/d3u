# #!/bin/bash

# # ========================================
# # 消融实验：对比 PatchDN vs WaveletBandDN vs FrequencyAwareDN
# # 数据集：ETTm1
# # 保持完全相同的超参数以确保公平对比
# # ========================================

# # ✅ 选择一个显存相对空闲的 GPU
# export CUDA_VISIBLE_DEVICES=0

# # === 配置参数（与原实验保持一致）===
# seq_len=96
# pred_len=96
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTm1.csv
# model_id_name=ETTm1
# data_name=ETTm1
# random_seed=2021

# # # ========================================
# # # 实验1: 原始基线 (PatchDN)
# # # ========================================
# # echo ""
# # echo "========================================"
# # echo "实验1: Baseline (PatchDN)"
# # echo "========================================"
# # python -u ../../../runner9_NS_transformer.py \
# #   --is_training \
# #   --seed $random_seed \
# #   --root_path $root_path_name \
# #   --data_path $data_path_name \
# #   --model_id ${model_id_name}_${seq_len}_${pred_len} \
# #   --model $model_name \
# #   --data $data_name \
# #   --data_name $model_id_name \
# #   --features M \
# #   --seq_len $seq_len \
# #   --label_len 48 \
# #   --pred_len $pred_len \
# #   --enc_in 7 \
# #   --dec_in 7 \
# #   --c_out 7 \
# #   --e_layers_c 2 \
# #   --n_heads_c 8 \
# #   --d_model_c 512 \
# #   --d_ff 512 \
# #   --dropout 0.2 \
# #   --fc_dropout 0.2 \
# #   --head_dropout 0 \
# #   --depth 1 \
# #   --d_model_d 128 \
# #   --num_workers 4 \
# #   --itr 1 \
# #   --train_epochs 100 \
# #   --timesteps 100 \
# #   --batch_size 128 \
# #   --test_batch_size 64 \
# #   --des 'Baseline_PatchDN' \
# #   --lradj 'type1' \
# #   --denoise_model 'PatchDN' \
# #   --kernel_size 15 \
# #   --fourier_factor 1.0 \
# #   --svq 1 \
# #   --wFFN 0 \
# #   --num_codebook 1 \
# #   --codebook_size 256 \
# #   --type_sampler 'DPM_solver' \
# #   --DPMsolver_step 20 \
# #   --gpu 0 \
# #   --parameterization "x_start" \
# #   --bias \
# #   --from_scrach

# # # ========================================
# # # 实验2: WaveletBandDN (独立参数)
# # # ========================================
# # echo ""
# # echo "========================================"
# # echo "实验2: WaveletBandDN (Independent)"
# # echo "========================================"
# # python -u ../../../runner9_NS_transformer.py \
# #   --is_training \
# #   --seed $random_seed \
# #   --root_path $root_path_name \
# #   --data_path $data_path_name \
# #   --model_id ${model_id_name}_${seq_len}_${pred_len} \
# #   --model $model_name \
# #   --data $data_name \
# #   --data_name $model_id_name \
# #   --features M \
# #   --seq_len $seq_len \
# #   --label_len 48 \
# #   --pred_len $pred_len \
# #   --enc_in 7 \
# #   --dec_in 7 \
# #   --c_out 7 \
# #   --e_layers_c 2 \
# #   --n_heads_c 8 \
# #   --d_model_c 512 \
# #   --d_ff 512 \
# #   --dropout 0.2 \
# #   --fc_dropout 0.2 \
# #   --head_dropout 0 \
# #   --depth 1 \
# #   --d_model_d 128 \
# #   --num_workers 4 \
# #   --itr 1 \
# #   --train_epochs 100 \
# #   --timesteps 100 \
# #   --batch_size 128 \
# #   --test_batch_size 64 \
# #   --des 'WaveletBandDN_Independent' \
# #   --lradj 'type1' \
# #   --denoise_model 'WaveletBandDN' \
# #   --wavelet db4 \
# #   --wavelet_level 3 \
# #   --shared_band_params 0 \
# #   --kernel_size 15 \
# #   --fourier_factor 1.0 \
# #   --svq 1 \
# #   --wFFN 0 \
# #   --num_codebook 1 \
# #   --codebook_size 256 \
# #   --type_sampler 'DPM_solver' \
# #   --DPMsolver_step 20 \
# #   --gpu 0 \
# #   --parameterization "x_start" \
# #   --bias \
# #   --from_scrach

# # # ========================================
# # # 实验3: WaveletBandDN (共享参数)
# # # ========================================
# # echo ""
# # echo "========================================"
# # echo "实验3: WaveletBandDN (Shared)"
# # echo "========================================"
# # python -u ../../../runner9_NS_transformer.py \
# #   --is_training \
# #   --seed $random_seed \
# #   --root_path $root_path_name \
# #   --data_path $data_path_name \
# #   --model_id ${model_id_name}_${seq_len}_${pred_len} \
# #   --model $model_name \
# #   --data $data_name \
# #   --data_name $model_id_name \
# #   --features M \
# #   --seq_len $seq_len \
# #   --label_len 48 \
# #   --pred_len $pred_len \
# #   --enc_in 7 \
# #   --dec_in 7 \
# #   --c_out 7 \
# #   --e_layers_c 2 \
# #   --n_heads_c 8 \
# #   --d_model_c 512 \
# #   --d_ff 512 \
# #   --dropout 0.2 \
# #   --fc_dropout 0.2 \
# #   --head_dropout 0 \
# #   --depth 1 \
# #   --d_model_d 128 \
# #   --num_workers 4 \
# #   --itr 1 \
# #   --train_epochs 100 \
# #   --timesteps 100 \
# #   --batch_size 128 \
# #   --test_batch_size 64 \
# #   --des 'WaveletBandDN_Shared' \
# #   --lradj 'type1' \
# #   --denoise_model 'WaveletBandDN' \
# #   --wavelet db4 \
# #   --wavelet_level 3 \
# #   --shared_band_params 1 \
# #   --kernel_size 15 \
# #   --fourier_factor 1.0 \
# #   --svq 1 \
# #   --wFFN 0 \
# #   --num_codebook 1 \
# #   --codebook_size 256 \
# #   --type_sampler 'DPM_solver' \
# #   --DPMsolver_step 20 \
# #   --gpu 0 \
# #   --parameterization "x_start" \
# #   --bias \
# #   --from_scrach

# # ========================================
# # ✅ 实验4: FrequencyAwareDN (新增)
# # ========================================
# echo ""
# echo "========================================"
# echo "实验4: FrequencyAwareDN (Frequency-Aware + Cross-Band)"
# echo "========================================"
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
#   --n_heads_d 4 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 128 \
#   --test_batch_size 64 \
#   --des 'FrequencyAwareDN' \
#   --lradj 'type1' \
#   --denoise_model 'FrequencyAwareDN' \
#   --wavelet db4 \
#   --wavelet_level 3 \
#   --denoise_n_layers 2 \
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

# # ========================================
# # 实验完成
# # ========================================
# echo ""
# echo "========================================"
# echo "✅ 所有实验完成!"
# echo "========================================"
# echo ""
# echo "结果对比："
# echo "----------------------------------------"
# echo "Exp-1 (PatchDN)         : Baseline"
# echo "Exp-2 (Wavelet-Indep)   : 频带独立去噪"
# echo "Exp-3 (Wavelet-Shared)  : 频带共享参数"
# echo "Exp-4 (FrequencyAware)  : 频带感知+跨频带交互 ✅"
# echo "========================================"



#!/bin/bash

# ========================================
# 消融实验：对比 PatchDN vs WaveletBandDN vs FrequencyAwareDN
# 数据集：ETTm1
# 保持完全相同的超参数以确保公平对比
# ========================================

# # ✅ 选择一个显存相对空闲的 GPU
# export CUDA_VISIBLE_DEVICES=0

# # 验证GPU设置
# echo "===================="
# echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
# nvidia-smi -L
# echo "===================="

# # === 配置参数（与原实验保持一致）===
# seq_len=96
# pred_len=192
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTm1.csv
# model_id_name=ETTm1
# data_name=ETTm1
# random_seed=2021


# # ========================================
# # ✅ 实验4: FrequencyAwareDN (新增)
# # ========================================
# echo ""
# echo "========================================"
# echo "实验4: FrequencyAwareDN (Frequency-Aware + Cross-Band)"
# echo "========================================"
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
#   --n_heads_d 4 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 64 \
#   --test_batch_size 32 \
#   --des 'FrequencyAwareDN' \
#   --lradj 'type1' \
#   --denoise_model 'FrequencyAwareDN' \
#   --wavelet db4 \
#   --wavelet_level 3 \
#   --denoise_n_layers 2 \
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
#   --from_scrach 2>&1 | tee logs/exp4_FrequencyAwareDN_ETTm1.log



#   # === 配置参数（与原实验保持一致）===
# seq_len=96
# pred_len=192
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTm2.csv
# model_id_name=ETTm2
# data_name=ETTm2
# random_seed=2021


# # ========================================
# # ✅ 实验4: FrequencyAwareDN (新增)
# # ========================================
# echo ""
# echo "========================================"
# echo "实验4: FrequencyAwareDN (Frequency-Aware + Cross-Band)"
# echo "========================================"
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
#   --n_heads_d 4 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 64 \
#   --test_batch_size 32 \
#   --des 'FrequencyAwareDN' \
#   --lradj 'type1' \
#   --denoise_model 'FrequencyAwareDN' \
#   --wavelet db4 \
#   --wavelet_level 3 \
#   --denoise_n_layers 2 \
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
#   --from_scrach 2>&1 | tee logs/exp4_FrequencyAwareDN_ETTm2.log

# # ========================================
# # 实验完成
# # ========================================
# echo ""
# echo "========================================"
# echo "✅ 所有实验完成!"
# echo "========================================"
# echo ""
# echo "结果对比："
# echo "----------------------------------------"
# echo "Exp-1 (PatchDN)         : Baseline"
# echo "Exp-2 (Wavelet-Indep)   : 频带独立去噪"
# echo "Exp-3 (Wavelet-Shared)  : 频带共享参数"
# echo "Exp-4 (FrequencyAware)  : 频带感知+跨频带交互 ✅"
# echo "========================================"

# # === 配置参数（与原实验保持一致）===
# seq_len=96
# pred_len=192
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTh1.csv
# model_id_name=ETTh1
# data_name=ETTh1
# random_seed=2021


# # ========================================
# # ✅ 实验4: FrequencyAwareDN (新增)
# # ========================================
# echo ""
# echo "========================================"
# echo "实验4: FrequencyAwareDN (Frequency-Aware + Cross-Band)"
# echo "========================================"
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
#   --n_heads_d 4 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 64 \
#   --test_batch_size 32 \
#   --des 'FrequencyAwareDN' \
#   --lradj 'type1' \
#   --denoise_model 'FrequencyAwareDN' \
#   --wavelet db4 \
#   --wavelet_level 3 \
#   --denoise_n_layers 2 \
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
#   --from_scrach 2>&1 | tee logs/exp4_FrequencyAwareDN_ETTh1.log

#   # === 配置参数（与原实验保持一致）===
# seq_len=96
# pred_len=192
# model_name=SVQ
# root_path_name=../../../dataset/ETT-small/
# data_path_name=ETTh2.csv
# model_id_name=ETTh2
# data_name=ETTh2
# random_seed=2021


# # ========================================
# # ✅ 实验4: FrequencyAwareDN (新增)
# # ========================================
# echo ""
# echo "========================================"
# echo "实验4: FrequencyAwareDN (Frequency-Aware + Cross-Band)"
# echo "========================================"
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
#   --n_heads_d 4 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 64 \
#   --test_batch_size 32 \
#   --des 'FrequencyAwareDN' \
#   --lradj 'type1' \
#   --denoise_model 'FrequencyAwareDN' \
#   --wavelet db4 \
#   --wavelet_level 3 \
#   --denoise_n_layers 2 \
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
#   --from_scrach 2>&1 | tee logs/exp4_FrequencyAwareDN_ETTh2.log

  # === 配置参数（与原实验保持一致）===
seq_len=96
pred_len=192
model_name=SVQ
root_path_name=../../../dataset/traffic/
data_path_name=traffic.csv
model_id_name=traffic
data_name=traffic
random_seed=2021


# ========================================
# ✅ 实验4: FrequencyAwareDN (新增)
# ========================================
echo ""
echo "========================================"
echo "实验4: FrequencyAwareDN (Frequency-Aware + Cross-Band)"
echo "========================================"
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
  --n_heads_d 4 \
  --num_workers 4 \
  --itr 1 \
  --train_epochs 100 \
  --timesteps 100 \
  --batch_size 64 \
  --test_batch_size 32 \
  --des 'FrequencyAwareDN' \
  --lradj 'type1' \
  --denoise_model 'FrequencyAwareDN' \
  --wavelet db4 \
  --wavelet_level 3 \
  --denoise_n_layers 2 \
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
  --from_scrach 2>&1 | tee logs/exp4_FrequencyAwareDN_traffic.log


# # === 配置参数：ECL数据集 ===
# seq_len=96
# pred_len=192
# model_name=SVQ
# root_path_name=../../../dataset/electricity/
# data_path_name=electricity.csv
# model_id_name=ECL
# data_name=custom
# random_seed=2021


# # ========================================
# # ✅ 实验5: FrequencyAwareDN on ECL Dataset (新增)
# # ========================================
# echo ""
# echo "========================================"
# echo "实验5: FrequencyAwareDN on ECL Dataset (321 channels)"
# echo "========================================"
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
#   --enc_in 321 \
#   --dec_in 321 \
#   --c_out 321 \
#   --e_layers_c 2 \
#   --n_heads_c 8 \
#   --d_model_c 512 \
#   --d_ff 512 \
#   --dropout 0.2 \
#   --fc_dropout 0.2 \
#   --head_dropout 0 \
#   --depth 2 \
#   --d_model_d 128 \
#   --n_heads_d 4 \
#   --num_workers 4 \
#   --itr 1 \
#   --train_epochs 100 \
#   --timesteps 100 \
#   --batch_size 4 \
#   --test_batch_size 2 \
#   --des 'FrequencyAwareDN' \
#   --lradj 'type1' \
#   --denoise_model 'FrequencyAwareDN' \
#   --wavelet db4 \
#   --wavelet_level 3 \
#   --denoise_n_layers 2 \
#   --kernel_size 15 \
#   --fourier_factor 1.0 \
#   --svq 1 \
#   --wFFN 0 \
#   --num_codebook 2 \
#   --codebook_size 256 \
#   --type_sampler 'DPM_solver' \
#   --DPMsolver_step 20 \
#   --gpu 0 \
#   --parameterization "x_start" \
#   --bias \
#   --from_scrach 2>&1 | tee logs/exp5_FrequencyAwareDN_ECL.log


# === 配置参数：Solar数据集 ===
seq_len=96
pred_len=192
model_name=SVQ
root_path_name=../../../dataset/Solar/
data_path_name=solar_AL.txt
model_id_name=solar
data_name=Solar
random_seed=2021


# ========================================
# ✅ 实验6: FrequencyAwareDN on Solar Dataset (新增)
# ========================================
echo ""
echo "========================================"
echo "实验6: FrequencyAwareDN on Solar Dataset (137 channels)"
echo "========================================"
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
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --e_layers_c 2 \
  --n_heads_c 8 \
  --d_model_c 256 \
  --d_ff 512 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --depth 1 \
  --d_model_d 128 \
  --n_heads_d 4 \
  --num_workers 4 \
  --itr 1 \
  --train_epochs 100 \
  --timesteps 100 \
  --batch_size 16 \
  --test_batch_size 16 \
  --des 'FrequencyAwareDN' \
  --lradj 'type1' \
  --denoise_model 'FrequencyAwareDN' \
  --wavelet db4 \
  --wavelet_level 3 \
  --denoise_n_layers 2 \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 1000 \
  --type_sampler 'DPM_solver' \
  --DPMsolver_step 20 \
  --gpu 0 \
  --parameterization "x_start" \
  --bias \
  --from_scrach 2>&1 | tee logs/exp6_FrequencyAwareDN_Solar.log


# ========================================
# 实验完成 - 更新总结
# ========================================
echo ""
echo "========================================"
echo "✅ 所有实验完成!"
echo "========================================"
echo ""
echo "实验数据集总结："
echo "----------------------------------------"
echo "Dataset            | Channels | Batch Size | d_model_c | Codebook"
echo "-------------------|----------|------------|-----------|----------"
echo "ETTm1/m2/h1/h2    |    7     |     64     |    512    |    1"
echo "Traffic           |    7     |     64     |    512    |    1"
echo "Solar             |   137    |     16     |    256    |    1"
echo "ECL               |   321    |     4      |    512    |    2"
echo "----------------------------------------"
echo ""
echo "模型特性："
echo "  ✅ FrequencyAwareDN (Frequency-Aware + Cross-Band)"
echo "  ✅ FFT频域分解（替代小波，10-20倍加速）"
echo "  ✅ 频带异构性（每个频带专属编解码器）"
echo "  ✅ 跨频带交互（Transformer建模频带依赖）"
echo "  ✅ 全局条件池化"
echo ""
echo "日志文件："
echo "  - logs/exp4_FrequencyAwareDN_ETTm1.log"
echo "  - logs/exp4_FrequencyAwareDN_ETTm2.log"
echo "  - logs/exp4_FrequencyAwareDN_ETTh1.log"
echo "  - logs/exp4_FrequencyAwareDN_ETTh2.log"
echo "  - logs/exp4_FrequencyAwareDN_traffic.log"
echo "  - logs/exp5_FrequencyAwareDN_ECL.log"
echo "  - logs/exp6_FrequencyAwareDN_Solar.log"
echo "========================================"

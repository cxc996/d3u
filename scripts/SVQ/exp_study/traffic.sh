
#!/bin/bash

# Activate conda environment
source /home/admin/miniconda3/etc/profile.d/conda.sh
conda activate D3U

seq_len=96
model_name=SVQ

root_path_name='../../../dataset/traffic/'
data_path_name=traffic.csv
model_id_name=traffic
data_name='custom'
# ✅ 残差分析配置（必须定义！）
ANALYZE_RESIDUALS=1        # 1=开启, 0=关闭
ANALYSIS_BATCHES=50
# pred_len=96
# random_seed=2021
# python -u ../../../runner9_NS_transformer.py \
#         --is_training \
#         --seed $random_seed \
#         --root_path $root_path_name \
#         --data_path $data_path_name \
#         --model_id $model_id_name_$seq_len'_'$pred_len \
#         --model $model_name \
#         --data_name $model_id_name\
#         --data $data_name \
#         --features M \
#         --seq_len $seq_len \
#         --label_len 48 \
#         --pred_len $pred_len \
#         --enc_in 862\
#         --dec_in 862\
#         --c_out  862\
#         --e_layers_c 3 \
#         --n_heads_c 16 \
#         --d_model_c 256 \
#         --d_ff 256\
#         --dropout 0.2\
#         --fc_dropout 0.2\
#         --head_dropout 0\
#         --depth 1\
#         --d_model_d 128\
#         --num_workers 4\
#         --itr 1\
#         --train_epochs 100\
#         --timesteps 100\
#         --batch_size 8\
#         --test_batch_size 2\
#         --des 'Exp'\
#         --lradj 'type1'\
#         --denoise_model 'PatchDN'\
#         --kernel_size 15\
#         --fourier_factor 1.0\
#         --svq 1 \
#         --wFFN 0 \
#         --num_codebook 2\
#         --codebook_size 512 \
#         --type_sample 'DPM_solver'\
#         --DPMsolver_step 20\
#         --use_gpu True \
#         --gpu 0 \
#         --parameterization "x_start"\
#         --bias \
#         --from_scrach >logs/traffic_96_96.log 2>&1 &

pred_len=192
random_seed=2021
python -u ../../../runner9_NS_transformer.py \
        --is_training \
        --seed $random_seed \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id $model_id_name_$seq_len'_'$pred_len \
        --model $model_name \
        --data_name $model_id_name\
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 862\
        --dec_in 862\
        --c_out  862\
        --e_layers_c 3 \
        --n_heads_c 16 \
        --d_model_c 256 \
        --d_ff 256\
        --dropout 0.2\
        --fc_dropout 0.2\
        --head_dropout 0\
        --depth 1\
        --d_model_d 128\
        --num_workers 4\
        --itr 1\
        --train_epochs 100\
        --timesteps 100\
        --batch_size 8\
        --test_batch_size 2\
        --des 'Exp'\
        --lradj 'type1'\
        --denoise_model 'PatchDN'\
        --kernel_size 15\
        --fourier_factor 1.0\
        --svq 1 \
        --wFFN 0 \
        --num_codebook 2\
        --codebook_size 512 \
        --type_sample 'DPM_solver'\
        --DPMsolver_step 20\
        --use_gpu True \
        --devices 0,1,2,3 \
        --parameterization "x_start"\
        --bias \
        --from_scrach \
        --analyze_residuals $ANALYZE_RESIDUALS \
        --analysis_batches $ANALYSIS_BATCHES
         >logs/traffic_96_192.log 2>&1 &

# pred_len=336
# random_seed=2021
# python -u ../../../runner9_NS_transformer.py \
#         --is_training \
#         --seed $random_seed \
#         --root_path $root_path_name \
#         --data_path $data_path_name \
#         --model_id $model_id_name_$seq_len'_'$pred_len \
#         --model $model_name \
#         --data_name $model_id_name\
#         --data $data_name \
#         --features M \
#         --seq_len $seq_len \
#         --label_len 48 \
#         --pred_len $pred_len \
#         --enc_in 862\
#         --dec_in 862\
#         --c_out  862\
#         --e_layers_c 3 \
#         --n_heads_c 16 \
#         --d_model_c 256 \
#         --d_ff 256\
#         --dropout 0.2\
#         --fc_dropout 0.2\
#         --head_dropout 0\
#         --depth 1\
#         --d_model_d 128\
#         --num_workers 4\
#         --itr 1\
#         --train_epochs 100\
#         --timesteps 100\
#         --batch_size 8\
#         --test_batch_size 2\
#         --des 'Exp'\
#         --lradj 'type1'\
#         --denoise_model 'PatchDN'\
#         --kernel_size 15\
#         --fourier_factor 1.0\
#         --svq 1 \
#         --wFFN 0 \
#         --num_codebook 2\
#         --codebook_size 512 \
#         --type_sample 'DPM_solver'\
#         --DPMsolver_step 20\
#         --use_gpu True \
#         --devices 0,1,2,3 \
#         --parameterization "x_start"\
#         --bias \
#         --from_scrach >logs/traffic_96_336.log 2>&1 &

# pred_len=720
# random_seed=2021
# python -u ../../../runner9_NS_transformer.py \
#         --is_training \
#         --seed $random_seed \
#         --root_path $root_path_name \
#         --data_path $data_path_name \
#         --model_id $model_id_name_$seq_len'_'$pred_len \
#         --model $model_name \
#         --data_name $model_id_name\
#         --data $data_name \
#         --features M \
#         --seq_len $seq_len \
#         --label_len 48 \
#         --pred_len $pred_len \
#         --enc_in 862\
#         --dec_in 862\
#         --c_out  862\
#         --e_layers_c 3 \
#         --n_heads_c 16 \
#         --d_model_c 256 \
#         --d_ff 256\
#         --dropout 0.2\
#         --fc_dropout 0.2\
#         --head_dropout 0\
#         --depth 1\
#         --d_model_d 128\
#         --num_workers 4\
#         --itr 1\
#         --train_epochs 100\
#         --timesteps 100\
#         --batch_size 8\
#         --test_batch_size 2\
#         --des 'Exp'\
#         --lradj 'type1'\
#         --denoise_model 'PatchDN'\
#         --kernel_size 15\
#         --fourier_factor 1.0\
#         --svq 1 \
#         --wFFN 0 \
#         --num_codebook 2\
#         --codebook_size 512 \
#         --type_sample 'DPM_solver'\
#         --DPMsolver_step 20\
#         --use_gpu True \
#         --devices 0,1,2,3 \
#         --parameterization "x_start"\
#         --bias \
#         --from_scrach >logs/traffic_96_720.log 2>&1 &
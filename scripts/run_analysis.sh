#!/bin/bash

# D³U 训练+残差分析脚本

cd /home/admin/D3U

# 配置参数
DATA="ETTm1"
SEQ_LEN=96
PRED_LEN=96
TRAIN_EPOCHS=10
ANALYSIS_EPOCH=5  # 在第5轮后分析残差

echo "================================="
echo "D³U 训练 + 残差分析"
echo "================================="
echo "数据集: $DATA"
echo "训练轮数: $TRAIN_EPOCHS"
echo "残差分析时机: 第 $ANALYSIS_EPOCH 轮后"
echo "================================="

python train_and_analyze.py \
    --is_training 1 \
    --model SVQ \
    --data $DATA \
    --data_name $DATA \
    --root_path ./dataset/ETT-small/ \
    --data_path ${DATA}.csv \
    --features M \
    --seq_len $SEQ_LEN \
    --pred_len $PRED_LEN \
    --train_epochs $TRAIN_EPOCHS \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --analyze_residuals 1 \
    --analysis_epoch $ANALYSIS_EPOCH \
    --analysis_batches 50 \
    --gpu 0

echo "================================="
echo "✅ 完成！"
echo "================================="
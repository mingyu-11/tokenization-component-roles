#!/bin/bash
# Train iTransformer on 9 datasets × 3 seeds (42, 123, 456)
# Total: 27 training runs

export CUDA_VISIBLE_DEVICES=0
model_name=iTransformer
LOG_DIR="./training_logs"
mkdir -p $LOG_DIR

SEEDS=(42 123 456)

for SEED in "${SEEDS[@]}"; do

echo ""
echo "###################################################"
echo "  SEED = $SEED"
echo "###################################################"

# 1. ECL (Electricity)
echo "[seed=$SEED] ECL ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_96_s${SEED} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --batch_size 16 \
  --learning_rate 0.0005 \
  --itr 1 2>&1 | tee $LOG_DIR/ECL_s${SEED}.log

# 2. ETTh1
echo "[seed=$SEED] ETTh1 ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_s${SEED} \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 256 \
  --d_ff 256 \
  --itr 1 2>&1 | tee $LOG_DIR/ETTh1_s${SEED}.log

# 3. ETTh2
echo "[seed=$SEED] ETTh2 ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_96_s${SEED} \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 128 \
  --d_ff 128 \
  --itr 1 2>&1 | tee $LOG_DIR/ETTh2_s${SEED}.log

# 4. ETTm1
echo "[seed=$SEED] ETTm1 ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_96_s${SEED} \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 128 \
  --d_ff 128 \
  --itr 1 2>&1 | tee $LOG_DIR/ETTm1_s${SEED}.log

# 5. ETTm2
echo "[seed=$SEED] ETTm2 ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_s${SEED} \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 128 \
  --d_ff 128 \
  --itr 1 2>&1 | tee $LOG_DIR/ETTm2_s${SEED}.log

# 6. SolarEnergy
echo "[seed=$SEED] Solar ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/Solar/ \
  --data_path solar_AL.txt \
  --model_id solar_96_96_s${SEED} \
  --model $model_name \
  --data Solar \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --learning_rate 0.0005 \
  --itr 1 2>&1 | tee $LOG_DIR/Solar_s${SEED}.log

# 7. Traffic
echo "[seed=$SEED] Traffic ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_96_s${SEED} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --itr 1 2>&1 | tee $LOG_DIR/Traffic_s${SEED}.log

# 8. Weather
echo "[seed=$SEED] Weather ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_96_s${SEED} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --itr 1 2>&1 | tee $LOG_DIR/Weather_s${SEED}.log

# 9. Exchange
echo "[seed=$SEED] Exchange ..."
python -u run.py \
  --seed $SEED \
  --is_training 1 \
  --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id Exchange_96_96_s${SEED} \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'Exp' \
  --d_model 128 \
  --d_ff 128 \
  --itr 1 2>&1 | tee $LOG_DIR/Exchange_s${SEED}.log

echo ""
echo "=== SEED $SEED COMPLETE ==="

done

echo ""
echo "###################################################"
echo "  ALL 3 SEEDS COMPLETE (42, 123, 456)"
echo "###################################################"
echo ""
echo "Checkpoints:"
for SEED in "${SEEDS[@]}"; do
  echo "--- seed=$SEED ---"
  find ./checkpoints -name "checkpoint.pth" -path "*s${SEED}*" 2>/dev/null
done

#!/bin/bash
# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/ops/start_orch.sh (blob efb9bf5), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# Starts the V15 orchestrator detached. Needs QLAB_ACC_ENV in the environment of THIS command only (never a file).
cd /home/user/Quantization-AI-/experiments/qlab || exit 1
export QLAB_PLAN=${QLAB_PLAN:-$PWD/plan_v15.json} QLAB_WORK=/tmp/qlab_work QLAB_RESULTS=/home/user/Quantization-AI-/experiments/results
[ -n "$QLAB_ACC_ENV" ] || { echo "QLAB_ACC_ENV empty: refuse to start with 0 accounts (QL-A57)"; exit 1; }
pgrep -f "python3 orchestrate.py" >/dev/null && { echo "already running"; exit 0; }
setsid nohup python3 orchestrate.py >> /tmp/qlab_work/orch.out 2>&1 < /dev/null &
echo "started pid $!"

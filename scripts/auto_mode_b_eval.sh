#!/bin/bash
# 自动化Mode B评估 - 完整流程
# 1. 等待环境就绪
# 2. 运行4个模型的闭环评估
# 3. 生成对比报告

set +e

echo "=========================================="
echo "自动化Mode B闭环评估"
echo "=========================================="
echo "开始时间: $(date)"
echo ""

# 步骤1: 等待环境就绪
echo "[步骤1/3] 等待仿真环境就绪..."

SIM_PORT=8081
UAV_ID=0
MAX_WAIT=600  # 最多等待10分钟

# 等待HTTP服务
echo "等待HTTP服务..."
for i in $(seq 1 ${MAX_WAIT}); do
    if curl -s --connect-timeout 1 "http://127.0.0.1:${SIM_PORT}/health" >/dev/null 2>&1; then
        echo "✓ HTTP服务就绪 (${i}秒)"
        break
    fi

    if [ $((i % 30)) -eq 0 ]; then
        echo "  [${i}s] 仍在等待HTTP服务..."
    fi

    sleep 1
done

# 验证HTTP
if ! curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/health" >/dev/null 2>&1; then
    echo "✗ HTTP服务未就绪，退出"
    exit 1
fi

# 等待PX4
echo "等待PX4就绪..."
sleep 10

for i in $(seq 1 ${MAX_WAIT}); do
    result=$(curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/uav/${UAV_ID}/px4/ready" 2>/dev/null || echo '{"ready":false}')

    if echo "$result" | grep -q '"ready": true\|"ready":true'; then
        echo "✓ PX4就绪 (${i}秒)"
        break
    fi

    if [ $((i % 20)) -eq 0 ]; then
        echo "  [${i}s] 仍在等待PX4..."
    fi

    sleep 1
done

# 最终验证
result=$(curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/uav/${UAV_ID}/px4/ready" 2>/dev/null || echo '{"ready":false}')
if ! echo "$result" | grep -q '"ready": true\|"ready":true'; then
    echo "✗ PX4未就绪，退出"
    exit 1
fi

echo "✓ 环境完全就绪"
echo ""

# 步骤2: 运行Mode B评估
echo "[步骤2/3] 运行Mode B闭环评估..."
echo "激活conda环境并运行评估脚本..."
echo ""

cd /home/user/vla/starVLA

source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python3 scripts/mode_b_closed_loop_eval.py 2>&1 | tee outputs/mode_b_evaluation/evaluation.log

EVAL_EXIT=$?
echo ""
echo "评估退出码: ${EVAL_EXIT}"

# 步骤3: 生成报告摘要
echo ""
echo "[步骤3/3] 生成评估报告摘要..."

if [ -f "outputs/mode_b_evaluation/closed_loop_results.json" ]; then
    echo "✓ 评估结果已保存"
    echo ""
    echo "=========================================="
    echo "Mode B评估结果摘要"
    echo "=========================================="

    python3 -c "
import json
import sys

try:
    with open('outputs/mode_b_evaluation/closed_loop_results.json') as f:
        results = json.load(f)

    print('模型数量:', len(results))
    print('')
    print('%-30s %12s %12s %15s' % ('模型', '成功率', '平均步数', '最终距离(m)'))
    print('-' * 80)

    for r in sorted(results, key=lambda x: x.get('success_rate', 0), reverse=True):
        name = r.get('model_name', 'unknown')
        sr = r.get('success_rate', 0)
        steps = r.get('avg_steps', 0)
        dist = r.get('avg_final_distance', 0)
        print('%-30s %11.1f%% %11.1f %14.3f' % (name, sr*100, steps, dist))

    print('=' * 80)
    print('')
    print('详细结果: outputs/mode_b_evaluation/closed_loop_results.json')
    print('评估日志: outputs/mode_b_evaluation/evaluation.log')

except Exception as e:
    print(f'解析结果失败: {e}', file=sys.stderr)
    sys.exit(1)
"

else
    echo "✗ 未找到评估结果文件"
    exit 1
fi

echo ""
echo "=========================================="
echo "Mode B评估完成"
echo "=========================================="
echo "完成时间: $(date)"
echo ""

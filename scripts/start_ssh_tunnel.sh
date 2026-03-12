#!/bin/bash
# 启动SSH隧道脚本
# Start SSH Tunnel Script

set -e

# 使用说明
usage() {
    echo "用法: $0 --host <环境机器IP> [选项]"
    echo ""
    echo "必需参数:"
    echo "  --host <IP>          环境机器IP地址"
    echo ""
    echo "可选参数:"
    echo "  --user <用户名>      SSH用户名 (默认: root)"
    echo "  --key <密钥路径>     SSH私钥路径 (默认: ~/.ssh/id_rsa)"
    echo "  --local-port <端口>  本地端口 (默认: 8081)"
    echo "  --remote-port <端口> 远程端口 (默认: 8081)"
    echo "  --reverse            使用反向隧道"
    echo "  -h, --help           显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  # 正向隧道（模型机器访问环境机器）"
    echo "  $0 --host 192.168.1.100"
    echo ""
    echo "  # 反向隧道（环境机器访问模型机器）"
    echo "  $0 --host 192.168.1.100 --reverse"
    exit 1
}

# 默认配置
SSH_USER="root"
SSH_KEY="$HOME/.ssh/id_rsa"
LOCAL_PORT=8081
REMOTE_PORT=8081
REVERSE=""
SSH_HOST=""

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --host)
            SSH_HOST="$2"
            shift 2
            ;;
        --user)
            SSH_USER="$2"
            shift 2
            ;;
        --key)
            SSH_KEY="$2"
            shift 2
            ;;
        --local-port)
            LOCAL_PORT="$2"
            shift 2
            ;;
        --remote-port)
            REMOTE_PORT="$2"
            shift 2
            ;;
        --reverse)
            REVERSE="--reverse"
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "未知参数: $1"
            usage
            ;;
    esac
done

# 检查必需参数
if [ -z "$SSH_HOST" ]; then
    echo "错误: 必须指定 --host 参数"
    usage
fi

# 检查SSH密钥
if [ ! -f "$SSH_KEY" ]; then
    echo "错误: SSH密钥未找到: $SSH_KEY"
    exit 1
fi

# 切换到项目根目录
cd "$(dirname "$0")/.."

echo "============================================================"
echo "启动SSH隧道 - SSH Tunnel"
echo "============================================================"
echo "SSH Host: $SSH_HOST"
echo "SSH User: $SSH_USER"
echo "SSH Key: $SSH_KEY"
echo "Local Port: $LOCAL_PORT"
echo "Remote Port: $REMOTE_PORT"
if [ -n "$REVERSE" ]; then
    echo "Mode: 反向隧道 (Reverse Tunnel)"
    echo "访问方式: 环境机器通过 http://localhost:$REMOTE_PORT 访问"
else
    echo "Mode: 正向隧道 (Forward Tunnel)"
    echo "访问方式: 模型机器通过 http://localhost:$LOCAL_PORT 访问"
fi
echo "============================================================"
echo ""
echo "按 Ctrl+C 停止隧道"
echo ""

# 启动SSH隧道
python starVLA/evaluation/gateway/ssh_tunnel.py \
    --host "$SSH_HOST" \
    --user "$SSH_USER" \
    --key "$SSH_KEY" \
    --local-port "$LOCAL_PORT" \
    --remote-port "$REMOTE_PORT" \
    $REVERSE

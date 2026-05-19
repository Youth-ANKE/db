#!/bin/bash
set -e

# ========================== 颜色输出配置 ==========================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ========================== 日志配置 ==========================
LOG_FILE="helmet_detect_setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ========================== 欢迎信息 ==========================
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}        头盔检测项目 启动脚本${NC}"
echo -e "${BLUE}   自动安装依赖 + 同步COS数据 + 适配项目${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "${YELLOW}📝 日志将保存到: $LOG_FILE${NC}"
echo ""

# ========================== 步骤1：安装系统基础工具 ==========================
echo -e "${BLUE}[1/6] 安装系统基础工具...${NC}"
apt update -y
apt install -y python3-pip git nano curl wget
apt install -y libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev
python3 -m pip install --upgrade pip setuptools wheel --no-cache-dir
echo -e "${GREEN}✅ 系统基础工具安装完成${NC}"
echo ""

# ========================== 步骤2：安装所有 Python 依赖（统一使用 requirements.txt） ==========================
echo -e "${BLUE}[2/6] 安装 Python 依赖（requirements.txt）...${NC}"
pip install --no-cache-dir -r requirements.txt
echo -e "${GREEN}✅ Python 依赖安装完成${NC}"
echo ""

# ========================== 步骤3：安装腾讯云 coscmd（强制重装以便配置） ==========================
echo -e "${BLUE}[3/6] 安装腾讯云 coscmd...${NC}"
pip install --no-cache-dir --force-reinstall coscmd
export PATH=$PATH:~/.local/bin
echo -e "${GREEN}✅ coscmd 安装完成${NC}"
echo ""

# ========================== 步骤4：配置 COS 环境 ==========================
echo -e "${BLUE}[4/6] 配置COS环境...${NC}"

if [ -n "$COS_SECRET_ID" ] && [ -n "$COS_SECRET_KEY" ]; then
    echo -e "${GREEN}检测到环境变量中的COS密钥，直接使用${NC}"
else
    echo -e "${YELLOW}未检测到环境变量 COS_SECRET_ID 或 COS_SECRET_KEY${NC}"
    echo -e "请选择密钥输入方式："
    echo "  1) 手动输入（本次有效）"
    echo "  2) 退出并设置环境变量（推荐，避免重复输入）"
    read -p "请输入数字 [1/2]: " key_choice
    case $key_choice in
        1)
            read -p "请输入腾讯云 Secret ID: " COS_SECRET_ID
            read -sp "请输入腾讯云 Secret Key: " COS_SECRET_KEY
            echo
            ;;
        2)
            echo -e "${YELLOW}请先运行以下命令设置环境变量：${NC}"
            echo "  export COS_SECRET_ID='你的SecretId'"
            echo "  export COS_SECRET_KEY='你的SecretKey'"
            echo "然后重新运行本脚本。"
            exit 0
            ;;
        *)
            echo -e "${RED}无效输入，退出脚本。${NC}"
            exit 1
            ;;
    esac
fi

export COS_BUCKET="helmet-detection-1405384178"
export COS_REGION="ap-guangzhou"

coscmd config -a "$COS_SECRET_ID" -s "$COS_SECRET_KEY" -b "$COS_BUCKET" -r "$COS_REGION"
echo -e "${GREEN}✅ COS配置完成${NC}"
echo ""

unset COS_SECRET_ID COS_SECRET_KEY

# ========================== 步骤5：同步COS数据 ==========================
echo -e "${BLUE}[5/6] 同步COS数据到本地...${NC}"

TARGET_DIR="./helmet-detect"

if [ -d "$TARGET_DIR" ]; then
    BACKUP_DIR="./helmet-detect_backup_$(date +%Y%m%d_%H%M%S)"
    echo -e "${YELLOW}⚠️  检测到本地helmet-detect目录已存在${NC}"
    echo -e "${YELLOW}   自动备份到: $BACKUP_DIR${NC}"
    mv "$TARGET_DIR" "$BACKUP_DIR"
fi

mkdir -p "$TARGET_DIR"

TMP_DIR="./.cos_tmp_download"
rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"

echo -e "${BLUE}正在从COS下载文件...${NC}"
coscmd download -r / "$TMP_DIR" --sync

shopt -s dotglob
if [ -d "$TMP_DIR/helmet-detect" ]; then
    echo -e "${YELLOW}检测到COS路径包含嵌套目录，正在自动扁平化...${NC}"
    mv "$TMP_DIR/helmet-detect"/* "$TARGET_DIR"/
else
    mv "$TMP_DIR"/* "$TARGET_DIR"/
fi
shopt -u dotglob

rm -rf "$TMP_DIR"

echo -e "${GREEN}✅ COS数据同步完成${NC}"
echo ""

# ========================== 步骤6：完成提示 ==========================
# ========================== 完成提示 ==========================
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}✅ 所有操作完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo -e "接下来可以运行完整实验流程："
echo -e "  ${YELLOW}bash run_all.sh${NC}"
echo -e ""
echo -e "或者单独运行某个实验："
echo -e "  ${YELLOW}python main.py --run compare_models${NC}    # 模型对比（第1步）"
echo -e "  ${YELLOW}python main.py --run train_with_attention --attention casa${NC}  # CA-SA注意力"
echo -e "  ${YELLOW}python main.py --run test_best_model${NC}   # 测试最优模型"
echo -e "${GREEN}========================================${NC}"
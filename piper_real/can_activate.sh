#!/bin/bash

# 目标 CAN 接口名，可由命令行第 1 个参数指定(不传则为 can0)
DEFAULT_CAN_NAME="${1:-can0}"

# 单个 CAN 模块的比特率，可由命令行第 2 个参数指定(不传则为 1000000)
DEFAULT_BITRATE="${2:-1000000}"

# USB 硬件地址(可选，命令行第 3 个参数)
USB_ADDRESS="${3}"
echo "-------------------开始-----------------------"
# 检查是否安装了 ethtool
if ! dpkg -l | grep -q "ethtool"; then
    echo "错误：系统未检测到 ethtool。"
    echo "请用以下命令安装 ethtool："
    echo "sudo apt update && sudo apt install ethtool"
    exit 1
fi

# 检查是否安装了 can-utils
if ! dpkg -l | grep -q "can-utils"; then
    echo "错误：系统未检测到 can-utils。"
    echo "请用以下命令安装 can-utils："
    echo "sudo apt update && sudo apt install can-utils"
    exit 1
fi

echo "ethtool 与 can-utils 均已安装。"

# 获取当前系统中 CAN 模块的数量
CURRENT_CAN_COUNT=$(ip link show type can | grep -c "link/can")

# 校验当前系统中 CAN 模块数量是否与预期一致
if [ "$CURRENT_CAN_COUNT" -ne "1" ]; then
    if [ -z "$USB_ADDRESS" ]; then
        # 遍历所有 CAN 接口
        for iface in $(ip -br link show type can | awk '{print $1}'); do
            # 用 ethtool 获取该接口的 bus-info(USB 端口地址)
            BUS_INFO=$(sudo ethtool -i "$iface" | grep "bus-info" | awk '{print $2}')

            if [ -z "$BUS_INFO" ];then
                echo "错误：无法获取接口 $iface 的 bus-info。"
                continue
            fi

            echo "接口 $iface 插在 USB 端口 $BUS_INFO"
        done
        echo -e " 错误：系统检测到的 CAN 模块数量($CURRENT_CAN_COUNT)与预期数量(1)不一致。 "
        echo -e " 请补充 USB 硬件地址参数，例如： "
        echo -e " bash can_activate.sh can0 1000000 1-2:1.0"
        echo "-------------------错误-----------------------"
        exit 1
    fi
fi

# 加载 gs_usb 内核模块
# sudo modprobe gs_usb
# if [ $? -ne 0 ]; then
#     echo "错误：无法加载 gs_usb 模块。"
#     exit 1
# fi

if [ -n "$USB_ADDRESS" ]; then
    echo "检测到 USB 硬件地址参数：$USB_ADDRESS"

    # 用 ethtool 找出该 USB 硬件地址对应的 CAN 接口
    INTERFACE_NAME=""
    for iface in $(ip -br link show type can | awk '{print $1}'); do
        BUS_INFO=$(sudo ethtool -i "$iface" | grep "bus-info" | awk '{print $2}')
        if [ "$BUS_INFO" = "$USB_ADDRESS" ]; then
            INTERFACE_NAME="$iface"
            break
        fi
    done

    if [ -z "$INTERFACE_NAME" ]; then
        echo "错误：找不到 USB 硬件地址 $USB_ADDRESS 对应的 CAN 接口。"
        exit 1
    else
        echo "已找到 USB 硬件地址 $USB_ADDRESS 对应的接口：$INTERFACE_NAME。"
    fi
else
    # 获取唯一的 CAN 接口
    INTERFACE_NAME=$(ip -br link show type can | awk '{print $1}')

    # 检查是否成功获取到接口名
    if [ -z "$INTERFACE_NAME" ]; then
        echo "错误：未检测到任何 CAN 接口。"
        exit 1
    fi
    BUS_INFO=$(sudo ethtool -i "$INTERFACE_NAME" | grep "bus-info" | awk '{print $2}')
    echo "预期配置单个 CAN 模块，检测到接口 $INTERFACE_NAME，对应 USB 地址 $BUS_INFO。"
fi

# 检查当前接口是否已经激活
IS_LINK_UP=$(ip link show "$INTERFACE_NAME" | grep -q "UP" && echo "yes" || echo "no")

# 获取当前接口的比特率
CURRENT_BITRATE=$(ip -details link show "$INTERFACE_NAME" | grep -oP 'bitrate \K\d+')

if [ "$IS_LINK_UP" = "yes" ] && [ "$CURRENT_BITRATE" -eq "$DEFAULT_BITRATE" ]; then
    echo "接口 $INTERFACE_NAME 已激活，比特率为 $DEFAULT_BITRATE。"

    # 检查接口名是否与目标名称一致
    if [ "$INTERFACE_NAME" != "$DEFAULT_CAN_NAME" ]; then
        echo "将接口 $INTERFACE_NAME 重命名为 $DEFAULT_CAN_NAME。"
        sudo ip link set "$INTERFACE_NAME" down
        sudo ip link set "$INTERFACE_NAME" name "$DEFAULT_CAN_NAME"
        sudo ip link set "$DEFAULT_CAN_NAME" up
        echo "接口已重命名为 $DEFAULT_CAN_NAME 并重新激活。"
    else
        echo "接口名已经是 $DEFAULT_CAN_NAME。"
    fi
else
    # 接口未激活或比特率不同，则进行配置
    if [ "$IS_LINK_UP" = "yes" ]; then
        echo "接口 $INTERFACE_NAME 已激活，但比特率为 $CURRENT_BITRATE，与设定值 $DEFAULT_BITRATE 不一致。"
    else
        echo "接口 $INTERFACE_NAME 未激活或未设置比特率。"
    fi

    # 设置接口比特率并激活
    sudo ip link set "$INTERFACE_NAME" down
    sudo ip link set "$INTERFACE_NAME" type can bitrate $DEFAULT_BITRATE
    sudo ip link set "$INTERFACE_NAME" up
    echo "接口 $INTERFACE_NAME 已重置为比特率 $DEFAULT_BITRATE 并激活。"

    # 将接口重命名为目标名称
    if [ "$INTERFACE_NAME" != "$DEFAULT_CAN_NAME" ]; then
        echo "将接口 $INTERFACE_NAME 重命名为 $DEFAULT_CAN_NAME。"
        sudo ip link set "$INTERFACE_NAME" down
        sudo ip link set "$INTERFACE_NAME" name "$DEFAULT_CAN_NAME"
        sudo ip link set "$DEFAULT_CAN_NAME" up
        echo "接口已重命名为 $DEFAULT_CAN_NAME 并重新激活。"
    fi
fi

echo "-------------------结束------------------------"

#!/bin/bash
# 列出系统里每一路 CAN 接口对应的 USB 端口地址(bus-info)，
# 用于 can_activate.sh 的第 3 个参数(区分主臂/从臂各自插在哪个 USB 口)。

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

# 遍历所有 CAN 接口
for iface in $(ip -br link show type can | awk '{print $1}'); do
    # 用 ethtool 获取该接口对应的 USB 端口地址(bus-info)
    BUS_INFO=$(sudo ethtool -i "$iface" | grep "bus-info" | awk '{print $2}')

    if [ -z "$BUS_INFO" ];then
        echo "错误：无法获取接口 $iface 的 bus-info。"
        continue
    fi

    echo "接口 $iface 连接在 USB 端口 $BUS_INFO"
done

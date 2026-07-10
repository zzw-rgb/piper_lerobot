#!/bin/bash
# 激活两个已经通过 udev 命名好的 CAN 接口(主臂 can_master、从臂 can_follower)
BITRATE=1000000

for iface in can_master can_follower; do
    if ! ip link show "$iface" &>/dev/null; then
        echo "错误：找不到接口 $iface。请检查 USB 连接与 udev 命名规则。"
        exit 1
    fi
    sudo ip link set "$iface" down 2>/dev/null
    sudo ip link set "$iface" type can bitrate $BITRATE
    sudo ip link set "$iface" up
    echo "$iface 已激活，比特率 ${BITRATE} bps"
done

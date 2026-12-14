#!/bin/bash
# Share this PC's internet with the Jetson over the USB-C link (192.168.55.0/24).
# Jetson side: 192.168.55.1 (l4tbr0), PC side: 192.168.55.100, uplink: wlo1.
# Usage:  ./share_internet.sh [uplink_iface]
set -e
UPLINK="${1:-wlo1}"
sudo sysctl -w net.ipv4.ip_forward=1
sudo iptables -t nat -C POSTROUTING -s 192.168.55.0/24 -o "$UPLINK" -j MASQUERADE 2>/dev/null \
  || sudo iptables -t nat -A POSTROUTING -s 192.168.55.0/24 -o "$UPLINK" -j MASQUERADE
sudo iptables -C FORWARD -s 192.168.55.0/24 -j ACCEPT 2>/dev/null \
  || sudo iptables -I FORWARD -s 192.168.55.0/24 -j ACCEPT
sudo iptables -C FORWARD -d 192.168.55.0/24 -m state --state RELATED,ESTABLISHED -j ACCEPT 2>/dev/null \
  || sudo iptables -I FORWARD -d 192.168.55.0/24 -m state --state RELATED,ESTABLISHED -j ACCEPT
# Persist ip_forward across reboots (NAT rules can be saved with iptables-persistent).
echo "net.ipv4.ip_forward=1" | sudo tee /etc/sysctl.d/99-jetson-usb.conf >/dev/null
echo "NAT sharing enabled: 192.168.55.0/24 -> $UPLINK"
# Jetson also needs correct time + DNS once (its clock resets without RTC battery):
#   sudo timedatectl set-timezone Asia/Taipei; sudo date -s "<now>"; sudo hwclock --systohc

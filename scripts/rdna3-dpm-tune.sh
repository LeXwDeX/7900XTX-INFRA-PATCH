#!/usr/bin/env bash
set -euo pipefail

# AMD RX 7900 XTX (Navi 31 / gfx1100) Linux sysfs DPM + OverDrive tuning for LLM inference.
#
# Why:
#   1. Under default `power_dpm_force_performance_level=auto` with `OD_SCLK 0 = 500 MHz`,
#      short memory-bound LLM decode kernels can cause SMU SCLK to downclock to ~1365 MHz,
#      leaving ~40% decode throughput on the table.
#   2. Raising `OD_SCLK s 0 2750` + `OD_MCLK m 1 1350` (stock 1250 MHz) with `vo -50` while
#      keeping DPM in `auto` prevents decode clock collapse and lifts sustained GDDR6 bandwidth
#      from ~882 GB/s -> ~969 GB/s (+9.9% bandwidth, +9.0% pure B=1 decode, +8% long-context
#      prefill over S2600/M1250) while preserving deep idle sleep (unlike `dpm=high`, which
#      adds ~90W idle draw for negligible +0.3% bandwidth).
#   3. 1350 MHz leaves a 50 MHz GDDR6 margin below 1400 MHz and passes 480 GiB full-VRAM
#      integrity testing with 0 bit errors; tune down to 1300-1325 MHz if your card's silicon
#      shows ECC/dmesg errors or instability.
#
# Safety Rules (RDNA3 SMU):
#   - ALWAYS apply at boot or while GPUs are idle (stop llama-server / ROCm workloads first).
#     Repeatedly writing `pp_od_clk_voltage` while active KFD/VRAM contexts are open can
#     hang the RDNA3 SMU (`SMU: response:0xFFFFFFFF`).
#   - Do NOT push `VO_OFFSET_MV` below `-50` under elevated SCLK/MCLK without dedicated stress testing.
#
# Prerequisite:
#   Kernel boot parameter `amdgpu.ppfeaturemask=0xffffffff` (enables OverDrive sysfs).
#
# Usage (as root, while GPUs are idle):
#   sudo SCLK_MIN_MHZ=2750 MCLK_MAX_MHZ=1350 VO_OFFSET_MV=-50 POWER_CAP_W=275 ./scripts/rdna3-dpm-tune.sh
#   # Conservative stock-MCLK profile:
#   sudo SCLK_MIN_MHZ=2600 MCLK_MAX_MHZ= VO_OFFSET_MV=-50 ./scripts/rdna3-dpm-tune.sh

SCLK_MIN_MHZ="${SCLK_MIN_MHZ:-2750}"
MCLK_MAX_MHZ="${MCLK_MAX_MHZ:-1350}"    # Set empty to keep stock 1250 MHz GDDR6 MCLK
VO_OFFSET_MV="${VO_OFFSET_MV:--50}"     # Set empty to skip voltage offset
POWER_CAP_W="${POWER_CAP_W:-}"          # Optional power cap in Watts (e.g. 275)
ALLOW_HOT_APPLY="${ALLOW_HOT_APPLY:-0}" # Set 1 to bypass idle-VRAM guard (not recommended)

if [ "$(id -u)" -ne 0 ]; then
  echo "ERROR: Must be run as root to write /sys/class/drm/card*/device/*" >&2
  exit 1
fi

applied=0
for card_dev in /sys/class/drm/card*/device; do
  [ -f "${card_dev}/vendor" ] || continue
  [ "$(cat "${card_dev}/vendor")" = "0x1002" ] || continue
  [ -f "${card_dev}/pp_od_clk_voltage" ] || continue

  bdf="$(basename "$(readlink -f "${card_dev}")")"

  if [ "${ALLOW_HOT_APPLY}" != "1" ] && [ -f "${card_dev}/mem_info_vram_used" ]; then
    vram_used="$(cat "${card_dev}/mem_info_vram_used")"
    if [ "${vram_used}" -gt 2147483648 ]; then
      echo "ERROR: AMD GPU ${bdf} currently has $((vram_used / 1048576)) MiB VRAM allocated." >&2
      echo "Stop active ROCm/LLM workloads before modifying pp_od_clk_voltage (or set ALLOW_HOT_APPLY=1)." >&2
      exit 1
    fi
  fi

  echo "=== Tuning AMD GPU ${bdf} (${card_dev}) ==="

  echo "auto" > "${card_dev}/power_dpm_force_performance_level"
  if [ -n "${SCLK_MIN_MHZ}" ]; then
    echo "s 0 ${SCLK_MIN_MHZ}" > "${card_dev}/pp_od_clk_voltage"
  fi
  if [ -n "${MCLK_MAX_MHZ}" ]; then
    echo "m 1 ${MCLK_MAX_MHZ}" > "${card_dev}/pp_od_clk_voltage"
  fi
  if [ -n "${VO_OFFSET_MV}" ]; then
    echo "vo ${VO_OFFSET_MV}" > "${card_dev}/pp_od_clk_voltage"
  fi
  echo "c" > "${card_dev}/pp_od_clk_voltage"

  if [ -n "${POWER_CAP_W}" ]; then
    hwmon_dir="$(ls -d "${card_dev}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
    if [ -n "${hwmon_dir}" ] && [ -f "${hwmon_dir}/power1_cap" ]; then
      echo "$((POWER_CAP_W * 1000000))" > "${hwmon_dir}/power1_cap"
      echo "  power1_cap = ${POWER_CAP_W} W"
    fi
  fi

  awk '/^OD_SCLK:|^OD_MCLK:|^OD_VDDGFX_OFFSET:/{p=1} /^OD_RANGE:/{p=0} p' "${card_dev}/pp_od_clk_voltage" || true
  applied=$((applied + 1))
done

if [ "${applied}" -eq 0 ]; then
  echo "WARNING: No AMD GPU with pp_od_clk_voltage found. Check amdgpu.ppfeaturemask=0xffffffff." >&2
  exit 1
fi
echo "Tuned ${applied} AMD GPU(s)."

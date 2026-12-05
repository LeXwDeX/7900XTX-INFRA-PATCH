#!/usr/bin/env bash
set -euo pipefail

# AMD RX 7900 XTX (Navi 31 / gfx1100) Linux sysfs DPM tuning for LLM inference.
#
# Why:
#   Under default `power_dpm_force_performance_level=auto` with `OD_SCLK 0 = 500 MHz`,
#   short memory-bound LLM decode kernels can cause SMU SCLK to downclock to ~1365 MHz,
#   leaving ~40% decode throughput on the table.
#   Setting `OD_SCLK s 0 2600` while keeping DPM in `auto` prevents decode clock collapse
#   (raising decode speed +40% to +53%) while preserving deep idle sleep (~90W dual-GPU idle)
#   and full prefill boost clocks.
#
# Prerequisite:
#   Kernel boot parameter `amdgpu.ppfeaturemask=0xffffffff` (enables OverDrive sysfs).
#
# Usage (as root):
#   sudo SCLK_MIN_MHZ=2600 VO_OFFSET_MV=-50 POWER_CAP_W=275 ./scripts/rdna3-dpm-tune.sh

SCLK_MIN_MHZ="${SCLK_MIN_MHZ:-2600}"
VO_OFFSET_MV="${VO_OFFSET_MV:--50}"     # Set empty to skip voltage offset
POWER_CAP_W="${POWER_CAP_W:-}"         # Optional power cap in Watts (e.g. 275)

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
  echo "=== Tuning AMD GPU ${bdf} (${card_dev}) ==="

  echo "auto" > "${card_dev}/power_dpm_force_performance_level"
  echo "s 0 ${SCLK_MIN_MHZ}" > "${card_dev}/pp_od_clk_voltage"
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

  grep -E "^(0:|1:|OD_VDDGFX_OFFSET|SCLK:)" "${card_dev}/pp_od_clk_voltage" || true
  applied=$((applied + 1))
done

if [ "${applied}" -eq 0 ]; then
  echo "WARNING: No AMD GPU with pp_od_clk_voltage found. Check amdgpu.ppfeaturemask=0xffffffff." >&2
  exit 1
fi
echo "Tuned ${applied} AMD GPU(s)."

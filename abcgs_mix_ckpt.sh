#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
train_script="${script_dir}/abcgs.py"
data_factor=8

# Existing experiment folders live here.
# Training folder is assumed to be: ${results_root}/${scene}_${exp_name}out
# Eval outputs are written to: ${results_root}/${scene}_${exp_name}outE
results_root="/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/ResultABCmix"
# Dataset root is separate from result/ckpt folders.
data_root="/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/360_v2"
summary_csv="${results_root}/summary.csv"
summary_md="${results_root}/summary.md"
summary_wide_csv="${results_root}/summary_wide.csv"
summary_wide_md="${results_root}/summary_wide.md"
summary_lock="${results_root}/summary.lock"
logs_dir="${results_root}/logs"

# ========================
# Multi-GPU config
# ========================
AVAILABLE_GPUS=(0 1)
MAX_PARALLEL=${#AVAILABLE_GPUS[@]}
declare -A gpu_usage

# Scenes
scenes=("bicycle" "bonsai" "counter" "garden" "kitchen" "room" "stump")

# Mixed-quality datasets
exp_names=("compress_uniform" "compress_gaussian" "compress_descending")

expected_header="scene,exp_name,status,psnr,ssim,lpips,time_s_per_img,num_gs,duration_s,result_dir,ckpt_dir,ckpt_path,val_json,log_path"

mkdir -p "${results_root}" "${logs_dir}"

# Initialize summary header
if [[ ! -f "${summary_csv}" ]]; then
    echo "${expected_header}" > "${summary_csv}"
else
    current_header="$(head -n 1 "${summary_csv}" || true)"
    if [[ "${current_header}" != "${expected_header}" ]]; then
        mv "${summary_csv}" "${summary_csv}.bak.$(date +%Y%m%d_%H%M%S)"
        if [[ -f "${summary_md}" ]]; then
            mv "${summary_md}" "${summary_md}.bak.$(date +%Y%m%d_%H%M%S)"
        fi
        echo "${expected_header}" > "${summary_csv}"
    fi
fi

write_summary_files() {
    local row="$1"
    (
        flock 200
        echo "${row}" >> "${summary_csv}"
        python3 - "${summary_csv}" "${summary_md}" "${summary_wide_csv}" "${summary_wide_md}" <<'PY'
import csv
import os
import sys
from collections import defaultdict

csv_path, md_path, wide_csv_path, wide_md_path = sys.argv[1:5]
rows = list(csv.reader(open(csv_path, newline="", encoding="utf-8")))
if not rows:
    raise SystemExit(0)

def esc(s: str) -> str:
    return s.replace("|", "\\|")

lines = [
    "| " + " | ".join(esc(h) for h in rows[0]) + " |",
    "| " + " | ".join(["---"] * len(rows[0])) + " |",
]
for row in rows[1:]:
    lines.append("| " + " | ".join(esc(str(x)) for x in row[: len(rows[0])]) + " |")

os.makedirs(os.path.dirname(md_path), exist_ok=True)
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

header = rows[0]
data_rows = rows[1:]
idx = {name: i for i, name in enumerate(header)}

exp_names = []
scenes = []
by_scene = defaultdict(dict)

for row in data_rows:
    scene = row[idx["scene"]]
    exp_name = row[idx["exp_name"]]
    if scene not in scenes:
        scenes.append(scene)
    if exp_name not in exp_names:
        exp_names.append(exp_name)
    by_scene[scene][exp_name] = row

wide_header = ["scene"]
for exp_name in exp_names:
    wide_header.extend([
        f"{exp_name}_status",
        f"{exp_name}_psnr",
        f"{exp_name}_ssim",
        f"{exp_name}_lpips",
    ])

wide_rows = []
for scene in scenes:
    out = [scene]
    for exp_name in exp_names:
        row = by_scene.get(scene, {}).get(exp_name)
        if row is None:
            out.extend(["", "", "", ""])
        else:
            out.extend([
                row[idx["status"]],
                row[idx["psnr"]],
                row[idx["ssim"]],
                row[idx["lpips"]],
            ])
    wide_rows.append(out)

mean_row = ["mean"]
for exp_name in exp_names:
    psnr_vals = []
    ssim_vals = []
    lpips_vals = []
    status_vals = []
    for scene in scenes:
        row = by_scene.get(scene, {}).get(exp_name)
        if row is None:
            continue
        status_vals.append(row[idx["status"]])
        for values, col in (
            (psnr_vals, "psnr"),
            (ssim_vals, "ssim"),
            (lpips_vals, "lpips"),
        ):
            try:
                values.append(float(row[idx[col]]))
            except Exception:
                pass
    all_ok = "OK" if status_vals and all(x == "OK" for x in status_vals) else ""
    mean_row.extend([
        all_ok,
        f"{sum(psnr_vals) / len(psnr_vals):.6f}" if psnr_vals else "",
        f"{sum(ssim_vals) / len(ssim_vals):.6f}" if ssim_vals else "",
        f"{sum(lpips_vals) / len(lpips_vals):.6f}" if lpips_vals else "",
    ])
wide_rows.append(mean_row)

with open(wide_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(wide_header)
    writer.writerows(wide_rows)

wide_lines = [
    "| " + " | ".join(esc(h) for h in wide_header) + " |",
    "| " + " | ".join(["---"] * len(wide_header)) + " |",
]
for row in wide_rows:
    wide_lines.append("| " + " | ".join(esc(str(x)) for x in row) + " |")

with open(wide_md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(wide_lines))
PY
    ) 200>"${summary_lock}"
}

# Task queue
tasks=()
for scene in "${scenes[@]}"; do
    for exp_name in "${exp_names[@]}"; do
        tasks+=("${scene}|${exp_name}")
    done
done

echo "Results root: ${results_root}"
echo "Data root   : ${data_root}"
echo "Scenes      : ${scenes[*]}"
echo "Exp names   : ${exp_names[*]}"
echo "GPUs        : ${AVAILABLE_GPUS[*]}"

# Run tasks in parallel
for task in "${tasks[@]}"; do
    # Wait for a free GPU slot
    while true; do
        gpu_idx=""
        running_jobs=0
        for i in "${!AVAILABLE_GPUS[@]}"; do
            if [[ -v gpu_usage[$i] ]] && kill -0 "${gpu_usage[$i]}" 2>/dev/null; then
                running_jobs=$((running_jobs + 1))
            fi
        done

        if (( running_jobs < MAX_PARALLEL )); then
            for i in "${!AVAILABLE_GPUS[@]}"; do
                if [[ ! -v gpu_usage[$i] ]] || ! kill -0 "${gpu_usage[$i]}" 2>/dev/null; then
                    gpu_idx=$i
                    break
                fi
            done
        fi

        if [[ -n "${gpu_idx}" ]]; then
            break
        fi
        sleep 2
    done

    # Assign GPU
    gpu=${AVAILABLE_GPUS[$gpu_idx]}
    IFS='|' read -r scene exp_name <<< "$task"

    # Task config
    train_result_dir="${results_root}/${scene}_${exp_name}out"
    result_dir="${train_result_dir}E"
    data_dir="${data_root}/${scene}/"
    ckpt_dir="${train_result_dir}/ckpts"
    ckpt_path="$(ls -1t "${ckpt_dir}"/ckpt_*.pt 2>/dev/null | head -n 1 || true)"
    log_path="${logs_dir}/${scene}_${exp_name}_$(date +%Y%m%d_%H%M%S).log"

    echo "=== Launch task: scene=${scene} exp_name=${exp_name} GPU=${gpu} ==="
    echo "    train_dir : ${train_result_dir}"
    echo "    result_dir: ${result_dir}"
    echo "    ckpt_dir  : ${ckpt_dir}"
    echo "    ckpt_path : ${ckpt_path:-<missing>}"
    echo "    log_path  : ${log_path}"

    # Background execution
    (
        export CUDA_VISIBLE_DEVICES="${gpu}"
        mkdir -p "$(dirname "${log_path}")"
        exec > >(tee -a "${log_path}") 2>&1

        start_ts=$(date +%s)
        status="OK"
        val_json=""

        echo "===== Task Start ====="
        echo "scene=${scene}"
        echo "exp_name=${exp_name}"
        echo "gpu=${gpu}"
        echo "train_result_dir=${train_result_dir}"
        echo "result_dir=${result_dir}"
        echo "data_dir=${data_dir}"
        echo "ckpt_dir=${ckpt_dir}"
        echo "ckpt_path=${ckpt_path:-}"
        echo "start_time=$(date '+%Y-%m-%d %H:%M:%S')"

        if [[ -z "${ckpt_path}" ]]; then
            echo "No checkpoint found under ${ckpt_dir}"
            status="FAIL"
        elif python3 "${train_script}" \
            --data_dir "${data_dir}" \
            --exp_name "${exp_name}" \
            --data_factor "${data_factor}" \
            --result_dir "${result_dir}" \
            --ckpt "${ckpt_path}"; then
            status="OK"
            stats_dir="${result_dir}/stats"
            val_json="$(ls -1t "${stats_dir}"/val_step*.json 2>/dev/null | head -n 1 || true)"
        else
            status="FAIL"
        fi

        end_ts=$(date +%s)
        duration_s=$((end_ts - start_ts))

        metrics_csv=$(python3 - "${val_json}" <<'PY'
import json
import os
import sys

val_json = sys.argv[1] if len(sys.argv) > 1 else ""
if not val_json or not os.path.isfile(val_json):
    print(",,,,")
    raise SystemExit(0)

with open(val_json, "r", encoding="utf-8") as f:
    data = json.load(f)

print(
    f"{data.get('psnr','')},"
    f"{data.get('ssim','')},"
    f"{data.get('lpips','')},"
    f"{data.get('ellipse_time','')},"
    f"{data.get('num_GS','')}"
)
PY
)

        row="${scene},${exp_name},${status},${metrics_csv},${duration_s},${result_dir},${ckpt_dir},${ckpt_path},${val_json},${log_path}"
        write_summary_files "${row}"

        echo "end_time=$(date '+%Y-%m-%d %H:%M:%S')"
        echo "duration_s=${duration_s}"
        echo "status=${status}"
        echo "val_json=${val_json}"
        echo "===== Task End ====="
        echo "Completed: scene=${scene} exp_name=${exp_name} GPU=${gpu} status=${status}"
    ) &

    # Record PID
    gpu_usage[$gpu_idx]=$!
done

# Wait for all tasks
wait

echo "All scenes and mixed-quality ckpt evaluations have finished."

#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
train_script="${script_dir}/simple_trainer_3dgs.py"
data_factor=8

# Training folders:
#   ${results_root}/${scene}_${exp_name}out
# Eval folders:
#   ${results_root}/${scene}_${exp_name}outE
results_root="/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/Resultbasemix"
data_root="/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/360_v2"

summary_gt_csv="${results_root}/summary_GT.csv"
summary_gt_md="${results_root}/summary_GT.md"
summary_gt_wide_csv="${results_root}/summary_GT_wide.csv"
summary_gt_wide_md="${results_root}/summary_GT_wide.md"
summary_lock="${results_root}/summary_GT.lock"
logs_dir="${results_root}/logs"

AVAILABLE_GPUS=(0 1)
MAX_PARALLEL=${#AVAILABLE_GPUS[@]}
declare -A gpu_usage

scenes=("bicycle" "bonsai" "counter" "garden" "kitchen" "room" "stump")
exp_names=("compress_uniform" "compress_gaussian" "compress_descending")

mkdir -p "${results_root}" "${logs_dir}"

rebuild_gt_tables() {
    local scenes_csv exp_csv
    scenes_csv="$(IFS=,; echo "${scenes[*]}")"
    exp_csv="$(IFS=,; echo "${exp_names[*]}")"
    (
        flock 200
        python3 - \
            "${results_root}" \
            "${logs_dir}" \
            "${summary_gt_csv}" \
            "${summary_gt_md}" \
            "${summary_gt_wide_csv}" \
            "${summary_gt_wide_md}" \
            "${scenes_csv}" \
            "${exp_csv}" <<'PY'
import csv
import glob
import json
import os
import sys

results_root, logs_dir, summary_csv, summary_md, summary_wide_csv, summary_wide_md, scenes_csv, exp_csv = sys.argv[1:9]
scenes = [x for x in scenes_csv.split(",") if x]
exp_names = [x for x in exp_csv.split(",") if x]

header = [
    "scene",
    "exp_name",
    "status",
    "psnr",
    "ssim",
    "lpips",
    "time_s_per_img",
    "num_gs",
    "duration_s",
    "result_dir",
    "ckpt_dir",
    "ckpt_path",
    "val_json",
    "log_path",
]

rows = []

def esc(s: str) -> str:
    return s.replace("|", "\\|")

def newest(pattern: str) -> str:
    matches = glob.glob(pattern)
    if not matches:
        return ""
    return max(matches, key=os.path.getmtime)

def parse_duration(log_path: str) -> str:
    if not log_path or not os.path.isfile(log_path):
        return ""
    duration = ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("duration_s="):
                    duration = line.strip().split("=", 1)[1]
    except Exception:
        return ""
    return duration

for scene in scenes:
    for exp_name in exp_names:
        train_result_dir = os.path.join(results_root, f"{scene}_{exp_name}out")
        result_dir = train_result_dir + "E"
        ckpt_dir = os.path.join(train_result_dir, "ckpts")
        ckpt_path = newest(os.path.join(ckpt_dir, "ckpt_*.pt"))
        val_json = os.path.join(result_dir, "stats", "val_step9999.json")
        log_path = newest(os.path.join(logs_dir, f"{scene}_{exp_name}_*.log"))
        duration_s = parse_duration(log_path)

        row = {
            "scene": scene,
            "exp_name": exp_name,
            "status": "FAIL",
            "psnr": "",
            "ssim": "",
            "lpips": "",
            "time_s_per_img": "",
            "num_gs": "",
            "duration_s": duration_s,
            "result_dir": result_dir,
            "ckpt_dir": ckpt_dir,
            "ckpt_path": ckpt_path,
            "val_json": val_json if os.path.isfile(val_json) else "",
            "log_path": log_path,
        }

        if os.path.isfile(val_json):
            try:
                with open(val_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                row["status"] = "OK"
                row["psnr"] = data.get("psnr", "")
                row["ssim"] = data.get("ssim", "")
                row["lpips"] = data.get("lpips", "")
                row["time_s_per_img"] = data.get("ellipse_time", "")
                row["num_gs"] = data.get("num_GS", "")
            except Exception:
                row["status"] = "FAIL"

        rows.append([row[h] for h in header])

os.makedirs(os.path.dirname(summary_csv), exist_ok=True)
with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

lines = [
    "| " + " | ".join(esc(h) for h in header) + " |",
    "| " + " | ".join(["---"] * len(header)) + " |",
]
for row in rows:
    lines.append("| " + " | ".join(esc(str(x)) for x in row) + " |")
with open(summary_md, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

idx = {name: i for i, name in enumerate(header)}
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
        row = next(
            (r for r in rows if r[idx["scene"]] == scene and r[idx["exp_name"]] == exp_name),
            None,
        )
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
        row = next(
            (r for r in rows if r[idx["scene"]] == scene and r[idx["exp_name"]] == exp_name),
            None,
        )
        if row is None:
            continue
        status_vals.append(row[idx["status"]])
        for bag, key in (
            (psnr_vals, "psnr"),
            (ssim_vals, "ssim"),
            (lpips_vals, "lpips"),
        ):
            try:
                bag.append(float(row[idx[key]]))
            except Exception:
                pass
    mean_row.extend([
        "OK" if status_vals and all(x == "OK" for x in status_vals) else "",
        f"{sum(psnr_vals) / len(psnr_vals):.6f}" if psnr_vals else "",
        f"{sum(ssim_vals) / len(ssim_vals):.6f}" if ssim_vals else "",
        f"{sum(lpips_vals) / len(lpips_vals):.6f}" if lpips_vals else "",
    ])
wide_rows.append(mean_row)

with open(summary_wide_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(wide_header)
    writer.writerows(wide_rows)

wide_lines = [
    "| " + " | ".join(esc(h) for h in wide_header) + " |",
    "| " + " | ".join(["---"] * len(wide_header)) + " |",
]
for row in wide_rows:
    wide_lines.append("| " + " | ".join(esc(str(x)) for x in row) + " |")
with open(summary_wide_md, "w", encoding="utf-8") as f:
    f.write("\n".join(wide_lines))
PY
    ) 200>"${summary_lock}"
}

tasks=()
for scene in "${scenes[@]}"; do
    for exp_name in "${exp_names[@]}"; do
        tasks+=("${scene}|${exp_name}")
    done
done

echo "Results root : ${results_root}"
echo "Data root    : ${data_root}"
echo "Summary GT   : ${summary_gt_csv}"
echo "Summary wide : ${summary_gt_wide_csv}"
echo "Scenes       : ${scenes[*]}"
echo "Exp names    : ${exp_names[*]}"
echo "GPUs         : ${AVAILABLE_GPUS[*]}"

for task in "${tasks[@]}"; do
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

    gpu=${AVAILABLE_GPUS[$gpu_idx]}
    IFS='|' read -r scene exp_name <<< "$task"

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

    (
        export CUDA_VISIBLE_DEVICES="${gpu}"
        mkdir -p "$(dirname "${log_path}")"
        exec > >(tee -a "${log_path}") 2>&1

        start_ts=$(date +%s)
        status="OK"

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
            --exp_name "gt" \
            --data_factor "${data_factor}" \
            --result_dir "${result_dir}" \
            --ckpt "${ckpt_path}"; then
            status="OK"
        else
            status="FAIL"
        fi

        end_ts=$(date +%s)
        duration_s=$((end_ts - start_ts))
        echo "duration_s=${duration_s}"
        echo "status=${status}"
        echo "end_time=$(date '+%Y-%m-%d %H:%M:%S')"
        echo "===== Task End ====="

        rebuild_gt_tables
    ) &

    gpu_usage[$gpu_idx]=$!
done

wait
rebuild_gt_tables

echo "All GT evaluations have finished."
echo "GT table     : ${summary_gt_csv}"
echo "GT markdown  : ${summary_gt_md}"
echo "GT wide csv  : ${summary_gt_wide_csv}"
echo "GT wide md   : ${summary_gt_wide_md}"

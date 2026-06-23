#!/usr/bin/env bash
set -euo pipefail

data_factor=8
train_script="abcgs.py"
results_root="/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/ResultABC"
data_root="/data/cjh/ABCGS/Luminance-GS-main/Luminance-GS/examples/datasets/360_v2"
exp_prefix="compress"
q_start=5
q_end=95
q_step=5
q_list=""
gpu_csv="0"
max_parallel=""
wait_seconds=2
dry_run=0
cuda_alloc_conf="expandable_segments:True"
extra_args=()

default_scenes=("bicycle" "bonsai" "counter" "garden" "kitchen" "room" "stump")
scenes=("${default_scenes[@]}")

usage() {
    cat <<'EOF'
Usage:
  bash abcgs.sh [options] [-- extra trainer args...]

Options:
  --script PATH           Python trainer script to run.
  --data-root PATH        Dataset root that contains per-scene folders.
  --results-root PATH     Root directory for outputs, summaries, and logs.
  --data-factor INT       Value passed to --data_factor.
  --exp-prefix STR        Prefix used for exp_name. Default: compress
  --scenes LIST           Comma-separated scene list. Example: bicycle,garden
  --q-list LIST           Comma-separated quality list. Example: 15,20,25
  --q-start INT           Quality range start. Ignored if --q-list is set.
  --q-end INT             Quality range end. Ignored if --q-list is set.
  --q-step INT            Quality range step. Ignored if --q-list is set.
  --gpus LIST             Comma-separated GPU ids. Example: 0,1
  --max-parallel INT      Limit concurrent jobs. Default: number of GPUs.
  --wait-seconds INT      Polling interval while waiting for a free GPU.
  --cuda-alloc-conf STR   Value exported to PYTORCH_CUDA_ALLOC_CONF.
  --dry-run               Print commands without executing them.
  -h, --help              Show this help.

Examples:
  bash abcgs.sh --gpus 0,1 --q-list 15,20 --scenes bicycle,garden
  bash abcgs.sh --script gs44_clean.py --scenes bicycle --q-start 15 --q-end 20 --q-step 5 -- --max_steps 2000
EOF
}

split_csv() {
    local input="$1"
    local -n out_ref="$2"
    local old_ifs="$IFS"
    IFS=',' read -r -a out_ref <<< "$input"
    IFS="$old_ifs"
}

join_by() {
    local sep="$1"
    shift
    local first=1
    for item in "$@"; do
        if [[ $first -eq 1 ]]; then
            printf '%s' "$item"
            first=0
        else
            printf '%s%s' "$sep" "$item"
        fi
    done
}

quote_cmd() {
    local out=()
    for arg in "$@"; do
        out+=("$(printf '%q' "$arg")")
    done
    join_by " " "${out[@]}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --script)
            train_script="$2"
            shift 2
            ;;
        --data-root)
            data_root="$2"
            shift 2
            ;;
        --results-root)
            results_root="$2"
            shift 2
            ;;
        --data-factor)
            data_factor="$2"
            shift 2
            ;;
        --exp-prefix)
            exp_prefix="$2"
            shift 2
            ;;
        --scenes)
            split_csv "$2" scenes
            shift 2
            ;;
        --q-list)
            q_list="$2"
            shift 2
            ;;
        --q-start)
            q_start="$2"
            shift 2
            ;;
        --q-end)
            q_end="$2"
            shift 2
            ;;
        --q-step)
            q_step="$2"
            shift 2
            ;;
        --gpus)
            gpu_csv="$2"
            shift 2
            ;;
        --max-parallel)
            max_parallel="$2"
            shift 2
            ;;
        --wait-seconds)
            wait_seconds="$2"
            shift 2
            ;;
        --cuda-alloc-conf)
            cuda_alloc_conf="$2"
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            extra_args+=("$@")
            break
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

AVAILABLE_GPUS=()
split_csv "$gpu_csv" AVAILABLE_GPUS
if [[ ${#AVAILABLE_GPUS[@]} -eq 0 ]]; then
    echo "No GPUs configured." >&2
    exit 1
fi

if [[ -z "$max_parallel" ]]; then
    max_parallel=${#AVAILABLE_GPUS[@]}
fi

summary_csv="${results_root}/summary.csv"
summary_md="${results_root}/summary.md"
logs_dir="${results_root}/logs"
summary_lock="${results_root}/summary.lock"
expected_header="scene,q,exp_name,status,psnr,ssim,lpips,time_s_per_img,num_gs,duration_s,gpu,result_dir,val_json,log_path,train_script"

mkdir -p "${results_root}" "${logs_dir}"

if [[ -f "${summary_csv}" ]]; then
    current_header="$(head -n 1 "${summary_csv}" || true)"
    if [[ "${current_header}" != "${expected_header}" ]]; then
        backup_csv="${summary_csv}.bak.$(date +%Y%m%d_%H%M%S)"
        backup_md="${summary_md}.bak.$(date +%Y%m%d_%H%M%S)"
        mv "${summary_csv}" "${backup_csv}"
        if [[ -f "${summary_md}" ]]; then
            mv "${summary_md}" "${backup_md}"
        fi
        echo "${expected_header}" > "${summary_csv}"
    fi
else
    echo "${expected_header}" > "${summary_csv}"
fi

tasks=()
if [[ -n "${q_list}" ]]; then
    q_values=()
    split_csv "${q_list}" q_values
else
    q_values=()
    for q in $(seq "${q_start}" "${q_step}" "${q_end}"); do
        q_values+=("${q}")
    done
fi

for scene in "${scenes[@]}"; do
    for q in "${q_values[@]}"; do
        tasks+=("${scene} ${q}")
    done
done

declare -A gpu_usage

write_summary_files() {
    local row="$1"
    (
        flock 200
        echo "${row}" >> "${summary_csv}"
        python3 - "${summary_csv}" "${summary_md}" <<'PY'
import csv
import os
import sys

csv_path, md_path = sys.argv[1], sys.argv[2]
rows = list(csv.reader(open(csv_path, newline="", encoding="utf-8")))
if not rows:
    raise SystemExit(0)

def esc(text: str) -> str:
    return text.replace("|", "\\|")

lines = [
    "| " + " | ".join(esc(h) for h in rows[0]) + " |",
    "| " + " | ".join(["---"] * len(rows[0])) + " |",
]
for row in rows[1:]:
    lines.append("| " + " | ".join(esc(str(x)) for x in row[: len(rows[0])]) + " |")

os.makedirs(os.path.dirname(md_path), exist_ok=True)
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
PY
    ) 200>"${summary_lock}"
}

echo "Using script      : ${train_script}"
echo "Using data root   : ${data_root}"
echo "Using results root: ${results_root}"
echo "Scenes            : $(join_by "," "${scenes[@]}")"
echo "Qualities         : $(join_by "," "${q_values[@]}")"
echo "GPUs              : $(join_by "," "${AVAILABLE_GPUS[@]}")"
echo "CUDA alloc conf   : ${cuda_alloc_conf}"
if [[ ${#extra_args[@]} -gt 0 ]]; then
    echo "Extra trainer args: $(quote_cmd "${extra_args[@]}")"
fi

for task in "${tasks[@]}"; do
    while true; do
        gpu_idx=""
        running_jobs=0
        for i in "${!AVAILABLE_GPUS[@]}"; do
            if [[ -v gpu_usage[$i] ]] && kill -0 "${gpu_usage[$i]}" 2>/dev/null; then
                running_jobs=$((running_jobs + 1))
            fi
        done

        if (( running_jobs < max_parallel )); then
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
        sleep "${wait_seconds}"
    done

    gpu="${AVAILABLE_GPUS[$gpu_idx]}"
    read -r scene q <<< "${task}"

    exp_name="${exp_prefix}_q${q}"
    result_dir="${results_root}/${scene}_out${q}"
    data_dir="${data_root}/${scene}/"
    log_path="${logs_dir}/${scene}_q${q}_$(date +%Y%m%d_%H%M%S).log"

    cmd=(
        python3 "${train_script}"
        --data_dir "${data_dir}"
        --exp_name "${exp_name}"
        --data_factor "${data_factor}"
        --result_dir "${result_dir}"
    )
    if [[ ${#extra_args[@]} -gt 0 ]]; then
        cmd+=("${extra_args[@]}")
    fi

    echo "=== Launching task: scene=${scene} q=${q} gpu=${gpu} ==="
    echo "    log: ${log_path}"
    echo "    cmd: $(quote_cmd "${cmd[@]}")"

    (
        export CUDA_VISIBLE_DEVICES="${gpu}"
        if [[ -n "${cuda_alloc_conf}" ]]; then
            export PYTORCH_CUDA_ALLOC_CONF="${cuda_alloc_conf}"
        fi
        mkdir -p "$(dirname "${log_path}")"
        exec > >(tee -a "${log_path}") 2>&1

        echo "===== Task Start ====="
        echo "scene=${scene}"
        echo "q=${q}"
        echo "gpu=${gpu}"
        echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}"
        echo "result_dir=${result_dir}"
        echo "data_dir=${data_dir}"
        echo "command=$(quote_cmd "${cmd[@]}")"
        echo "start_time=$(date '+%Y-%m-%d %H:%M:%S')"

        start_ts=$(date +%s)
        status="OK"

        if (( dry_run )); then
            echo "[DRY-RUN] Skip execution."
        elif "${cmd[@]}"; then
            status="OK"
        else
            status="FAIL"
        fi

        end_ts=$(date +%s)
        duration_s=$((end_ts - start_ts))
        stats_dir="${result_dir}/stats"
        val_json=$(ls -1t "${stats_dir}"/val_step*.json 2>/dev/null | head -n 1 || true)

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

        row="${scene},${q},${exp_name},${status},${metrics_csv},${duration_s},${gpu},${result_dir},${val_json},${log_path},${train_script}"
        write_summary_files "${row}"

        echo "end_time=$(date '+%Y-%m-%d %H:%M:%S')"
        echo "duration_s=${duration_s}"
        echo "status=${status}"
        echo "val_json=${val_json}"
        echo "===== Task End ====="
        echo "Completed: scene=${scene} q=${q} gpu=${gpu} status=${status}"
    ) &

    gpu_usage[$gpu_idx]=$!
done

wait
echo "All scheduled tasks have finished."

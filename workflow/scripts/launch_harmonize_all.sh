#!/usr/bin/env bash
set -euo pipefail

storage_root="${1:-/mnt/d/3D_RPFM/storage}"
parallel_jobs="${2:-2}"
project_root="${3:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
environment_bin="${4:-/home/xionghao/miniforge3/envs/rpfm/bin}"
run_dir="${storage_root}/interim/qc_reports"
pid_file="${run_dir}/harmonize_all.pid"
stdout_log="${run_dir}/harmonize_all.master.stdout.log"
stderr_log="${run_dir}/harmonize_all.master.stderr.log"

mkdir -p "${run_dir}"
if [[ -s "${pid_file}" ]]; then
  previous_pid="$(cat "${pid_file}")"
  if kill -0 "${previous_pid}" 2>/dev/null; then
    echo "harmonization is already running with PID ${previous_pid}" >&2
    exit 2
  fi
fi

setsid nohup env \
  "PATH=${environment_bin}:/usr/bin:/bin" \
  bash "${project_root}/workflow/scripts/run_harmonize_all.sh" \
  "${storage_root}" "${parallel_jobs}" \
  >"${stdout_log}" 2>"${stderr_log}" </dev/null &
pid="$!"
printf '%s\n' "${pid}" > "${pid_file}"
echo "started harmonization PID ${pid}"
echo "PID file: ${pid_file}"
echo "master stderr: ${stderr_log}"

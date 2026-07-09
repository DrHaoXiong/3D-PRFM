#!/usr/bin/env bash
set -euo pipefail

request_s3_uri="${1:?usage: run_locus_job.sh REQUEST_S3_URI OUTPUT_S3_URI WORK_DIR}"
output_s3_uri="${2:?missing S3 output URI}"
work_dir="${3:?missing local work directory}"
project_root="${RPFM_PROJECT_ROOT:?set RPFM_PROJECT_ROOT to the checked-out source tree}"

region="${AWS_REGION:-${AWS_DEFAULT_REGION:-}}"
if [[ "${region}" != "us-east-1" ]]; then
  echo "Pan-UKBB extraction must run in AWS us-east-1; observed region=${region:-unset}" >&2
  exit 1
fi
if [[ "${request_s3_uri}" != s3://* || "${output_s3_uri}" != s3://* ]]; then
  echo "request and output locations must be S3 URIs" >&2
  exit 1
fi
if [[ -e "${work_dir}" ]]; then
  echo "refusing existing work directory: ${work_dir}" >&2
  exit 1
fi

mkdir -p "${work_dir}/input"
aws sts get-caller-identity >/dev/null
aws s3 cp --only-show-errors "${request_s3_uri}" "${work_dir}/input/request.tsv.gz"

python "${project_root}/workflow/scripts/extract_panukbb_locus.py" \
  --request "${work_dir}/input/request.tsv.gz" \
  --output-dir "${work_dir}/output" \
  --tmp-dir "${work_dir}/hail-tmp" \
  --hail-log "${work_dir}/hail.log" \
  --max-variants 5000 \
  --minimum-coverage 0.95

aws s3 sync --only-show-errors "${work_dir}/output/" "${output_s3_uri%/}/"
aws s3 cp --only-show-errors "${work_dir}/hail.log" "${output_s3_uri%/}/hail.log"

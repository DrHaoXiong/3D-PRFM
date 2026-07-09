#!/usr/bin/env bash
set -euo pipefail

storage_root="${1:-/mnt/d/3D_RPFM/storage}"
parallel_jobs="${2:-2}"
stage1_dir="${storage_root}/interim/qc_grch37"
output_dir="${storage_root}/interim/harmonized"
report_dir="${storage_root}/interim/qc_reports"
fasta37="${storage_root}/reference/grch37/ucsc_hg19/hg19.fa"
fasta38="${storage_root}/reference/grch38/ucsc_hg38/hg38.fa"
chain="${storage_root}/reference/chains/hg19ToHg38.over.chain.gz"

mkdir -p "${output_dir}" "${report_dir}"

harmonize_accession() {
  local accession="$1"
  local stdout_log="${report_dir}/${accession}.harmonize.stdout.log"
  local stderr_log="${report_dir}/${accession}.harmonize.stderr.log"
  rpfm harmonize \
    --input "${stage1_dir}/${accession}.stage1.parquet" \
    --output "${output_dir}/${accession}.grch38.parquet" \
    --report "${report_dir}/${accession}.harmonize.json" \
    --grch37-fasta "${fasta37}" \
    --grch38-fasta "${fasta38}" \
    --chain "${chain}" \
    >"${stdout_log}" 2>"${stderr_log}"
}

export -f harmonize_accession
export stage1_dir output_dir report_dir fasta37 fasta38 chain
printf '%s\n' GCST90002316 GCST90002357 GCST90002388 GCST90002402 | \
  xargs -n 1 -P "${parallel_jobs}" bash -c 'harmonize_accession "$1"' _

#!/usr/bin/env bash
set -euo pipefail

pfile_prefix="${1:?usage: run_locus_ld.sh PFILE_PREFIX EXTRACT_IDS OUTPUT_PREFIX [THREADS]}"
extract_ids="${2:?missing ordered normalized variant ID list}"
output_prefix="${3:?missing output prefix}"
threads="${4:-4}"

mkdir -p "$(dirname "${output_prefix}")"

if [[ -s "${pfile_prefix}.pvar" && -s "${pfile_prefix}.pvar.zst" ]]; then
  echo "both uncompressed and compressed PVAR exist for ${pfile_prefix}" >&2
  exit 1
elif [[ -s "${pfile_prefix}.pvar.zst" ]]; then
  pfile_args=(--pfile "${pfile_prefix}" vzs)
elif [[ -s "${pfile_prefix}.pvar" ]]; then
  pfile_args=(--pfile "${pfile_prefix}")
else
  echo "missing PVAR or PVAR.ZST for ${pfile_prefix}" >&2
  exit 1
fi

plink2 \
  "${pfile_args[@]}" \
  --extract "${extract_ids}" \
  --maf 0.01 \
  --r-unphased square \
  --threads "${threads}" \
  --out "${output_prefix}"

cp "${output_prefix}.log" "${output_prefix}.ld.log"

plink2 \
  "${pfile_args[@]}" \
  --extract "${extract_ids}" \
  --maf 0.01 \
  --freq \
  --threads "${threads}" \
  --out "${output_prefix}"

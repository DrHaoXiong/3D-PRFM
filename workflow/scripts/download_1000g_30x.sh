#!/usr/bin/env bash
set -euo pipefail

destination="${1:?usage: download_1000g_30x.sh DESTINATION [PARALLEL_DOWNLOADS]}"
parallel_downloads="${2:-4}"
base_url="https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV"
metadata_dir="$(dirname "${destination}")/metadata"
manifest="${metadata_dir}/20220804_manifest.txt"

mkdir -p "${destination}" "${metadata_dir}"

curl -L --fail --retry 8 --retry-delay 10 -C - \
  -o "${manifest}" "${base_url}/20220804_manifest.txt"
curl -L --fail --retry 8 --retry-delay 10 -C - \
  -o "${metadata_dir}/integrated_call_samples_v3.20130502.ALL.panel" \
  "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"

download_chromosome() {
  local chromosome="$1"
  local stem="1kGP_high_coverage_Illumina.chr${chromosome}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
  download_verified "${stem}"
  download_verified "${stem}.tbi"
}

download_verified() {
  local name="$1"
  local expected
  local destination_path="${destination}/${name}"
  local partial="${destination_path}.partial"
  expected="$(awk -v name="${name}" '$1 == name {print $2}' "${manifest}")"
  if [[ -z "${expected}" ]]; then
    echo "missing manifest checksum for ${name}" >&2
    return 2
  fi
  if [[ -f "${destination_path}" ]] && \
     [[ "$(md5sum "${destination_path}" | awk '{print $1}')" == "${expected}" ]]; then
    echo "${name}: already verified"
    return 0
  fi
  for attempt in 1 2 3; do
    curl -L --fail --retry 8 --retry-all-errors --retry-delay 10 -C - \
      -o "${partial}" "${base_url}/${name}"
    if [[ "$(md5sum "${partial}" | awk '{print $1}')" == "${expected}" ]]; then
      mv -f "${partial}" "${destination_path}"
      echo "${name}: verified"
      return 0
    fi
    echo "${name}: checksum mismatch on attempt ${attempt}" >&2
    rm -f "${partial}"
  done
  return 3
}

export -f download_chromosome
export -f download_verified
export destination base_url manifest
seq 1 22 | xargs -n 1 -P "${parallel_downloads}" bash -c 'download_chromosome "$1"' _

expected="${destination}/expected_autosomal_md5.txt"
awk '$1 ~ /chr([1-9]|1[0-9]|2[0-2])\.filtered/ {print $2 "  " $1}' \
  "${manifest}" > "${expected}"
(
  cd "${destination}"
  md5sum --check "$(basename "${expected}")"
)

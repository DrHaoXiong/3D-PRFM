#!/usr/bin/env bash
set -euo pipefail

vcf_dir="${1:?usage: build_1000g_eur_panel.sh VCF_DIR PANEL_FILE OUTPUT_DIR [PARALLEL_JOBS] [CHROMOSOMES] [THREADS_PER_JOB]}"
panel_file="${2:?missing Phase 3 population panel}"
output_dir="${3:?missing output directory}"
parallel_jobs="${4:-2}"
chromosomes="${5:-$(seq 1 22)}"
threads_per_job="${6:-4}"
expected_eur_samples=503

mkdir -p "${output_dir}"
keep_file="${output_dir}/phase3.EUR.keep"
awk 'BEGIN {print "#IID"} NR > 1 && $3 == "EUR" {print $1}' "${panel_file}" > "${keep_file}"
observed_samples="$(( $(wc -l < "${keep_file}") - 1 ))"
if [[ "${observed_samples}" -ne "${expected_eur_samples}" ]]; then
  echo "expected ${expected_eur_samples} EUR samples, observed ${observed_samples}" >&2
  exit 2
fi

build_chromosome() {
  local chromosome="$1"
  local stem="1kGP_high_coverage_Illumina.chr${chromosome}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
  local output="${output_dir}/1000G_30x_GRCh38.EUR.chr${chromosome}"
  pvar_ready=false
  afreq_ready=false
  [[ -s "${output}.pvar" || -s "${output}.pvar.zst" ]] && pvar_ready=true
  [[ -s "${output}.afreq" || -s "${output}.afreq.zst" ]] && afreq_ready=true
  if [[ -s "${output}.pgen" && -s "${output}.psam" && "${pvar_ready}" == true && "${afreq_ready}" == true ]]; then
    echo "chr${chromosome}: complete outputs already exist; skipping"
    return 0
  fi
  plink2 \
    --vcf "${vcf_dir}/${stem}" \
    --keep "${keep_file}" \
    --max-alleles 2 \
    --set-all-var-ids '@:#:$r:$a' \
    --new-id-max-allele-len 100 missing \
    --rm-dup exclude-mismatch \
    --threads "${threads_per_job}" \
    --make-pgen \
    --freq \
    --out "${output}"
}

export -f build_chromosome
export vcf_dir output_dir keep_file threads_per_job
for chromosome in ${chromosomes}; do
  if [[ ! "${chromosome}" =~ ^([1-9]|1[0-9]|2[0-2])$ ]]; then
    echo "invalid autosomal chromosome: ${chromosome}" >&2
    exit 2
  fi
done
printf '%s\n' ${chromosomes} | \
  xargs -n 1 -P "${parallel_jobs}" bash -c 'build_chromosome "$1"' _

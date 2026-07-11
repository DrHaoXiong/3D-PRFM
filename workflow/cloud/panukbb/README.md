# AWS-local Pan-UKBB extractor

The cloud worker must run in `us-east-1` with an IAM instance/job role. Static
AWS access keys must not be copied into the project. The role needs read access
to the public `pan-ukb-us-east-1` bucket and write access only to the selected
user-owned staging prefix.

Create the frozen environment from `environment.yml`, then install the local
3D-RPFM source package into that environment with `pip install /path/to/private`.
Each job processes one request:

`environment.resolved.yml` records the dependency versions used by the local
end-to-end smoke test. It deliberately excludes the editable `rpfm` package;
the checked-out source snapshot must be installed separately.

```bash
export AWS_REGION=us-east-1
export RPFM_PROJECT_ROOT=/opt/3D_RPFM/private
bash workflow/cloud/panukbb/run_locus_job.sh \
  s3://YOUR-STAGING-BUCKET/panukbb-pilot/requests/pilot_000....tsv.gz \
  s3://YOUR-STAGING-BUCKET/panukbb-pilot/results/pilot_000... \
  /mnt/rpfm-job/pilot_000
```

Use an EC2/Batch worker with at least 16 GiB RAM and local scratch sized for a
5000-by-5000 float64 matrix. Do not run this wrapper from WSL: it checks only
the configured region, while the operator remains responsible for ensuring the
worker is physically in AWS `us-east-1`.

After all 30 jobs finish, sync only their result directories to
`storage/processed/ld/panukbb_eur/pilot_20260621/` and run
`qc_panukbb_locus.py` on every bundle. Expansion beyond the pilot is prohibited
until the aggregate QC report passes the frozen gates.

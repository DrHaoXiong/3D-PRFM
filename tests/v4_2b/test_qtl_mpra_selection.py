from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_2b.qtl_mpra_selection import (
    V42BQtlMpraDryRunConfig,
    inspect_mpra_portals,
    run_v4_2b_qtl_mpra_file_selection_dry_run,
    select_eqtl_catalogue_files,
)


def _probe_payload(url: str, *, config: V42BQtlMpraDryRunConfig, verify_tls: bool = True) -> dict[str, object]:
    del config, verify_tls
    return {
        "fetch_url": url.replace("ftp://ftp.ebi.ac.uk/", "http://ftp.ebi.ac.uk/"),
        "http_status": 200,
        "content_length_bytes": 1234,
        "content_type": "application/x-gzip",
        "size_probe_status": "HEAD_OK",
        "size_probe_error": "",
    }


def test_eqtl_selector_uses_ge_credible_sets_as_primary(monkeypatch) -> None:
    from rpfm.domain.v4_2b import qtl_mpra_selection

    monkeypatch.setattr(qtl_mpra_selection, "_probe_url", _probe_payload)
    manifest = pd.DataFrame(
        [
            {
                "study_id": "QTS1",
                "dataset_id": "QTD1",
                "study_label": "Alasoo_2018",
                "sample_group": "macrophage_naive",
                "tissue_id": "CL_0000235",
                "tissue_label": "macrophage",
                "condition_label": "naive",
                "sample_size": 84,
                "quant_method": "ge",
                "ftp_cs_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS1/QTD1/QTD1.credible_sets.tsv.gz",
                "ftp_lbf_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS1/QTD1/QTD1.lbf_variable.txt.gz",
            },
            {
                "study_id": "QTS1",
                "dataset_id": "QTD2",
                "study_label": "Alasoo_2018",
                "sample_group": "macrophage_naive",
                "tissue_id": "CL_0000235",
                "tissue_label": "macrophage",
                "condition_label": "naive",
                "sample_size": 84,
                "quant_method": "tx",
                "ftp_cs_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS1/QTD2/QTD2.credible_sets.tsv.gz",
                "ftp_lbf_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS1/QTD2/QTD2.lbf_variable.txt.gz",
            },
            {
                "study_id": "QTS2",
                "dataset_id": "QTD3",
                "study_label": "Unrelated",
                "sample_group": "adipose",
                "tissue_id": "UBER",
                "tissue_label": "adipose",
                "condition_label": "naive",
                "sample_size": 100,
                "quant_method": "ge",
                "ftp_cs_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS2/QTD3/QTD3.credible_sets.tsv.gz",
                "ftp_lbf_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS2/QTD3/QTD3.lbf_variable.txt.gz",
            },
        ]
    )
    rows = select_eqtl_catalogue_files(
        manifest,
        config=V42BQtlMpraDryRunConfig(probe_optional_lbf_sizes=False),
    )
    primary = rows.loc[
        (rows["file_role"] == "credible_sets") & (rows["selection_tier"] == "primary_minimal")
    ]
    optional_lbf = rows.loc[rows["file_role"] == "lbf_variable"]
    secondary = rows.loc[
        (rows["file_role"] == "credible_sets")
        & (rows["selection_tier"] == "secondary_exact_candidate")
    ]
    assert len(primary) == 1
    assert len(optional_lbf) == 1
    assert len(secondary) == 1
    assert bool(primary.iloc[0]["auto_download_eligible"]) is True
    assert optional_lbf.iloc[0]["size_probe_status"] == "SIZE_NOT_PROBED_BY_POLICY"


def test_mpra_portals_without_static_bulk_urls_are_manual_blockers(monkeypatch) -> None:
    from rpfm.domain.v4_2b import qtl_mpra_selection

    def fake_page_probe(
        url: str,
        *,
        config: V42BQtlMpraDryRunConfig,
        verify_tls: bool = True,
    ) -> dict[str, object]:
        del url, config, verify_tls
        return {
            "http_status": 200,
            "content_type": "text/html",
            "page_bytes_read": 100,
            "file_like_links": [],
            "link_count": 5,
            "page_probe_status": "PAGE_OK",
            "page_probe_error": "",
        }

    monkeypatch.setattr(qtl_mpra_selection, "_probe_html_links", fake_page_probe)
    rows = inspect_mpra_portals(V42BQtlMpraDryRunConfig())
    assert set(rows["selection_tier"]) == {"manual_blocker"}
    assert set(rows["download_action"]) == {"manual_required_no_download"}


def test_v42b_dryrun_writes_required_outputs(monkeypatch, tmp_path: Path) -> None:
    from rpfm.domain.v4_2b import qtl_mpra_selection

    monkeypatch.setattr(qtl_mpra_selection, "_probe_url", _probe_payload)

    eqtl = pd.DataFrame(
        [
            {
                "study_id": "QTS1",
                "dataset_id": "QTD1",
                "study_label": "BLUEPRINT",
                "sample_group": "monocyte",
                "tissue_id": "CL",
                "tissue_label": "monocyte",
                "condition_label": "naive",
                "sample_size": 191,
                "quant_method": "ge",
                "ftp_cs_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS1/QTD1/QTD1.credible_sets.tsv.gz",
                "ftp_lbf_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS1/QTD1/QTD1.lbf_variable.txt.gz",
            }
        ]
    )
    imported = pd.DataFrame(
        [
            {
                "study": "GTEx_V8",
                "qtl_group": "Whole_Blood",
                "tissue_ontology_id": "UBER",
                "tissue_ontology_term": "venous blood",
                "tissue_label": "Whole Blood",
                "condition_label": "naive",
                "quant_method": "ge",
                "ftp_path": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/imported/GTEx_V8/ge/Whole_Blood.tsv.gz",
            }
        ]
    )

    def fake_reader(url: str, timeout_seconds: int, user_agent: str) -> pd.DataFrame:
        del timeout_seconds, user_agent
        if "imported" in url:
            return imported
        return eqtl

    monkeypatch.setattr(qtl_mpra_selection, "_read_remote_table", fake_reader)

    def fake_mpra(config: V42BQtlMpraDryRunConfig) -> pd.DataFrame:
        del config
        return pd.DataFrame(
            [
                {
                    "resource_id": "mpravardb_portal",
                    "source": "MPRAVarDB portal",
                    "source_manifest_url": "https://mpravardb.rc.ufl.edu/",
                    "dataset_id": "",
                    "study_label": "MPRAVarDB portal",
                    "sample_group": "",
                    "tissue_label": "",
                    "condition_label": "",
                    "context_id": "",
                    "quant_method": "",
                    "resource_class": "mpra_variant_effect",
                    "evidence_class": "variant_level_regulatory_effect",
                    "expected_role": "variant_level_regulatory_effect_denominator_rescue",
                    "file_role": "portal_or_manual_export",
                    "selection_tier": "manual_blocker",
                    "exact_file_url": "",
                    "fetch_url": "https://mpravardb.rc.ufl.edu/",
                    "local_target": "",
                    "build": "unknown",
                    "auto_download_eligible": False,
                    "requires_user_approval": True,
                    "download_action": "manual_required_no_download",
                    "http_status": 200,
                    "content_length_bytes": None,
                    "content_type": "text/html",
                    "size_probe_status": "NO_EXACT_BULK_URL_DISCOVERED",
                    "size_probe_error": "",
                    "reason_codes": "NO_EXACT_BULK_URL_DISCOVERED",
                    "notes": "fixture",
                }
            ]
        )

    monkeypatch.setattr(qtl_mpra_selection, "inspect_mpra_portals", fake_mpra)
    output = tmp_path / "out"
    summary = run_v4_2b_qtl_mpra_file_selection_dry_run(
        V42BQtlMpraDryRunConfig(output_dir=output),
        command=["pytest"],
    )
    assert summary["overall_status"] == "PARTIAL_READY_QTL_EXACT_MPRA_MANUAL_BLOCKED"
    for name in [
        "v4_2b_exact_file_selection_manifest.tsv",
        "v4_2b_qtl_selected_files.tsv",
        "v4_2b_mpra_selected_files.tsv",
        "v4_2b_manual_blockers.tsv",
        "v4_2b_selection_summary.json",
        "v4_2b_exact_file_selection_report.md",
        "v4_2b_freeze_manifest.json",
        "provenance.json",
    ]:
        assert (output / name).exists()

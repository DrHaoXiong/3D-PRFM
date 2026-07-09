from __future__ import annotations

import pandas as pd

from .denominator_builder import V41BaseTables
from .resource_discovery import build_resource_discovery


def build_resource_inventory(config, tables: V41BaseTables) -> pd.DataFrame:
    discovery = build_resource_discovery(config)
    rows = []
    positive_count = int(tables.label_registry.label_status.eq("positive").sum()) if not tables.label_registry.empty else 0
    nonhit_count = (
        int(tables.label_registry.label_status.eq("assayed_nonhit").sum()) if not tables.label_registry.empty else 0
    )
    for row in discovery.to_dict(orient="records"):
        rid = str(row["resource_id"])
        has_positive = rid in {"previous_v4_registry", "CRISPRi_element_gene", "STING_seq", "beeSTING_seq"} and positive_count > 0
        has_nonhit = rid in {"previous_v4_registry", "CRISPRi_element_gene"} and nonhit_count > 0
        has_candidate = rid in {"previous_v4_registry", "CRISPRi_element_gene"} and not tables.candidate_universe.empty
        has_abc = rid == "ABC" and int(row["files_detected"]) > 0
        has_contact = rid == "contact_map" and int(row["files_detected"]) > 0
        has_variant_effect = rid in {
            "base_editing_variant_effect",
            "MPRA_variant_effect",
            "caQTL",
            "hQTL",
            "asQTL",
            "allele_specific_accessibility",
            "motif_disruption",
            "sequence_model_delta",
            "beeSTING_seq",
        } and row["ingestion_status"] == "LOADED"
        records_loaded = 0
        if rid == "previous_v4_registry":
            records_loaded = len(tables.label_registry)
        elif rid == "ABC":
            records_loaded = int(row["files_detected"])
        elif rid == "contact_map":
            records_loaded = int(row["files_detected"])
        item = dict(row)
        item.update(
            {
                "records_loaded": records_loaded,
                "coordinate_build": config.canonical_build if rid == "previous_v4_registry" else "",
                "unit": "query_gene_pair" if rid in {"previous_v4_registry", "CRISPRi_element_gene"} else "resource_file",
                "has_positive_label": has_positive,
                "has_assayed_nonhit": has_nonhit,
                "has_candidate_universe": has_candidate,
                "has_variant_effect": has_variant_effect,
                "has_element_gene_effect": rid in {"previous_v4_registry", "CRISPRi_element_gene"} and positive_count > 0,
                "has_gene_expression_readout": rid in {"previous_v4_registry", "CRISPRi_element_gene"},
                "has_abc_score": has_abc,
                "has_contact": has_contact,
                "has_context": rid in {"previous_v4_registry", "CRISPRi_element_gene", "ABC", "contact_map"},
                "train_allowed": rid not in {"STING_seq", "beeSTING_seq"},
                "heldout_allowed": rid in {"STING_seq", "beeSTING_seq", "previous_v4_registry"},
                "leakage_risk": (
                    "do_not_use_as_feature_and_heldout_truth_without_split_controls"
                    if rid in {"STING_seq", "beeSTING_seq"}
                    else ""
                ),
            }
        )
        if rid in {"STING_seq", "beeSTING_seq"} and item["ingestion_status"] == "LOADED" and not has_nonhit:
            item["ingestion_status"] = "DENOMINATOR_INCOMPLETE"
            item["failure_reason"] = "processed_STING_scaffold_available_but_positive_nonhit_pair_table_not_loaded"
        rows.append(item)
    columns = [
        "resource_id",
        "resource_name",
        "resource_class",
        "expected_role",
        "configured_path",
        "path_exists",
        "files_detected",
        "file_types",
        "records_loaded",
        "coordinate_build",
        "unit",
        "has_positive_label",
        "has_assayed_nonhit",
        "has_candidate_universe",
        "has_variant_effect",
        "has_element_gene_effect",
        "has_gene_expression_readout",
        "has_abc_score",
        "has_contact",
        "has_context",
        "train_allowed",
        "heldout_allowed",
        "leakage_risk",
        "ingestion_status",
        "failure_reason",
        "notes",
    ]
    return pd.DataFrame(rows).loc[:, columns]

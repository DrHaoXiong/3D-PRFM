import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from rpfm.ingest import qc_sumstats_file


class SummaryStatisticsQCTests(unittest.TestCase):
    def test_ukb_profile_applies_maf_info_mhc_and_duplicate_rules(self):
        rows = pd.DataFrame(
            [
                {
                    "VARIANT": "1:100_A_G",
                    "variant_id": "rs1",
                    "chromosome": "1",
                    "CHR_num": 1,
                    "base_pair_location": 100,
                    "GENPOS": 0,
                    "other_allele": "A",
                    "effect_allele": "G",
                    "beta": 0.02,
                    "p_value": 0.0455,
                    "MLOG10P": 1.341,
                    "standard_error": 0.01,
                    "effect_allele_frequency": 0.2,
                    "ALT_MINOR": True,
                    "MA_FREQ": 0.2,
                    "R2": 0.000128,
                    "GWSIG": False,
                    "INFO": 0.95,
                },
                {
                    "VARIANT": "1:200_A_T",
                    "variant_id": "rs2",
                    "chromosome": "1",
                    "CHR_num": 1,
                    "base_pair_location": 200,
                    "GENPOS": 0,
                    "other_allele": "A",
                    "effect_allele": "T",
                    "beta": 0.02,
                    "p_value": 0.0455,
                    "MLOG10P": 1.341,
                    "standard_error": 0.01,
                    "effect_allele_frequency": 0.005,
                    "ALT_MINOR": True,
                    "MA_FREQ": 0.005,
                    "R2": 0.000004,
                    "GWSIG": False,
                    "INFO": 0.95,
                },
                {
                    "VARIANT": "6:26000000_C_G",
                    "variant_id": "rs3",
                    "chromosome": "6",
                    "CHR_num": 6,
                    "base_pair_location": 26_000_000,
                    "GENPOS": 0,
                    "other_allele": "C",
                    "effect_allele": "G",
                    "beta": 0.02,
                    "p_value": 0.0455,
                    "MLOG10P": 1.341,
                    "standard_error": 0.01,
                    "effect_allele_frequency": 0.2,
                    "ALT_MINOR": True,
                    "MA_FREQ": 0.2,
                    "R2": 0.000128,
                    "GWSIG": False,
                    "INFO": 0.95,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.tsv"
            output = root / "output.parquet"
            report = root / "report.json"
            rows.to_csv(source, sep="\t", index=False)
            qc_sumstats_file(
                source,
                output,
                report,
                accession="GCST90002388",
                chunk_size=2,
            )
            result = pd.read_parquet(output)
            self.assertEqual(len(result), 3)
            self.assertEqual(result.loc[0, "source_ref"], "A")
            self.assertEqual(result.loc[0, "source_alt"], "G")
            self.assertEqual(result.loc[0, "source_ref_alt_status"], "provided")
            self.assertTrue(bool(result.loc[0, "stage1_pass"]))
            self.assertFalse(bool(result.loc[1, "stage1_pass"]))
            self.assertIn("maf_below_threshold", result.loc[1, "qc_reasons"])
            self.assertTrue(bool(result.loc[2, "stage1_pass"]))
            self.assertFalse(bool(result.loc[2, "primary_analysis_pass"]))
            self.assertTrue(bool(result.loc[2, "is_mhc"]))
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["totals"]["rows"], 3)

    def test_meta_profile_does_not_invent_info(self):
        rows = pd.DataFrame(
            [
                {
                    "chromosome": 1,
                    "base_pair_location": 100,
                    "effect_allele": "G",
                    "other_allele": "A",
                    "effect_allele_frequency": 0.2,
                    "beta": 0.02,
                    "standard_error": 0.01,
                    "p_value": 0.0455,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.tsv.gz"
            output = root / "output.parquet"
            report = root / "report.json"
            rows.to_csv(source, sep="\t", index=False, compression="gzip")
            qc_sumstats_file(
                source,
                output,
                report,
                accession="GCST90002316",
                chunk_size=2,
            )
            result = pd.read_parquet(output)
            self.assertEqual(result.loc[0, "info_status"], "source_qc_only")
            self.assertTrue(pd.isna(result.loc[0, "source_info"]))
            self.assertTrue(bool(result.loc[0, "stage1_pass"]))

    def test_symbolic_indel_is_flagged_as_unresolvable(self):
        rows = pd.DataFrame(
            [
                {
                    "chromosome": 1,
                    "base_pair_location": 101,
                    "effect_allele": "I",
                    "other_allele": "D",
                    "effect_allele_frequency": 0.2,
                    "beta": 0.02,
                    "standard_error": 0.01,
                    "p_value": 0.0455,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.tsv.gz"
            output = root / "output.parquet"
            report = root / "report.json"
            rows.to_csv(source, sep="\t", index=False, compression="gzip")
            qc_sumstats_file(
                source,
                output,
                report,
                accession="GCST90002316",
                chunk_size=2,
            )
            result = pd.read_parquet(output)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(bool(result.loc[0, "is_indel"]))
            self.assertFalse(bool(result.loc[0, "stage1_pass"]))
            self.assertEqual(
                result.loc[0, "qc_reasons"], "unresolvable_symbolic_indel"
            )
            self.assertEqual(
                payload["exclusion_counts_nonexclusive"][
                    "unresolvable_symbolic_indel"
                ],
                1,
            )


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.loci import discover_distance_loci, export_locus_variant_ids


class LocusDiscoveryTests(unittest.TestCase):
    def test_distance_loci_merge_overlapping_significant_windows(self):
        frame = pd.DataFrame(
            {
                "accession": ["TEST"] * 4,
                "grch38_chrom": ["1"] * 4,
                "grch38_pos": [1_000_000, 1_500_000, 4_000_000, 8_000_000],
                "p_value": [1e-10, 2e-9, 3e-12, 0.2],
                "normalized_variant_id": ["v1", "v2", "v3", "v4"],
                "harmonization_pass": [True, True, True, True],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "harmonized.parquet"
            output = root / "loci.parquet"
            report = root / "loci.json"
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), source)
            payload = discover_distance_loci(
                source,
                output,
                report,
                p_value_threshold=5e-8,
                flank_bp=1_000_000,
            )
            loci = pd.read_parquet(output)
            self.assertEqual(payload["locus_count"], 2)
            self.assertEqual(loci.loc[0, "n_significant_variants"], 2)
            self.assertEqual(loci.loc[1, "lead_variant_id"], "v3")
            self.assertEqual(json.loads(report.read_text())["significant_variant_count"], 3)
            ids_path = root / "locus.ids"
            count = export_locus_variant_ids(
                source,
                ids_path,
                chrom="1",
                start=1,
                end=2_000_000,
            )
            self.assertEqual(count, 2)
            self.assertEqual(ids_path.read_text().splitlines(), ["v1", "v2"])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Contract tests for the v0 endpoint-cache adapter."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from endpoint_adapter import (
    FEATURE_WIDTH,
    SEQUENCE_LENGTH,
    build_design_cache,
    deterministic_digest,
    require_allowed_sources,
    sanitise_arrival_targets,
    split_for_design,
    validate_cache,
    write_cache,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SPM_GRAPH = REPO_ROOT / "data/8_rat/spm.graph.bin"


class EndpointAdapterContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = build_design_cache("spm", SPM_GRAPH)

    def test_shape_dtype_mask_and_endpoint_invariants(self) -> None:
        cache = self.cache
        self.assertEqual(cache["features"].shape[1:], (SEQUENCE_LENGTH, FEATURE_WIDTH))
        self.assertEqual(cache["features"].dtype, torch.float32)
        self.assertEqual(cache["mask"].dtype, torch.bool)
        self.assertIn("truncation_rate", cache["metadata"])
        self.assertIn("retained_cone_size", cache["metadata"])
        self.assertTrue(torch.equal(cache["mask"], cache["node_ids"] != -1))
        self.assertTrue(torch.all(cache["features"][~cache["mask"]] == 0))
        for nodes, endpoint, mask in zip(cache["node_ids"], cache["endpoint_ids"], cache["mask"]):
            valid = nodes[mask]
            self.assertEqual(valid.unique().numel(), valid.numel())
            self.assertEqual(int(valid[-1]), int(endpoint))
        validate_cache(cache)

    def test_determinism_and_split_isolation(self) -> None:
        duplicate = build_design_cache("spm", SPM_GRAPH)
        self.assertEqual(deterministic_digest(self.cache), deterministic_digest(duplicate))
        self.assertEqual(self.cache["metadata"]["split"], split_for_design("spm"))
        self.assertEqual(split_for_design("spm"), "test")

    def test_prohibited_sources_are_rejected(self) -> None:
        for source in ("ndata.n_ats", "ndata.n_net_delays", "edges.cell_out.e_cell_delays"):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "not allowlisted"):
                    require_allowed_sources([source])

    def test_uninitialised_targets_are_zero_filled_without_dropping_samples(self) -> None:
        raw = torch.tensor([[1.0, float("inf"), -float("inf"), 2.0], [3.0, 4.0, 5.0, 6.0]])
        targets, value_count, endpoint_count = sanitise_arrival_targets(raw)
        torch.testing.assert_close(targets, torch.tensor([[1.0, 0.0, 0.0, 2.0], [3.0, 4.0, 5.0, 6.0]]))
        self.assertEqual(value_count, 2)
        self.assertEqual(endpoint_count, 1)

    def test_saved_data_card_records_required_cache_facts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path, card_path = write_cache(self.cache, Path(directory))
            self.assertTrue(cache_path.is_file())
            self.assertTrue(card_path.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Correctness checks for padding-aware CNN inference."""

from __future__ import annotations

import unittest

import torch

from cnn_model import EndpointCNN, parameter_count


class EndpointCNNTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = EndpointCNN().eval()
        self.mask = torch.tensor([[True, True, True, False, False], [True, False, False, False, False]])
        self.features = torch.randn(2, 5, 31)

    def test_output_shape_and_parameter_count(self) -> None:
        prediction = self.model(self.features, self.mask)
        self.assertEqual(prediction.shape, (2, 4))
        self.assertEqual(parameter_count(self.model), 4836)

    def test_padding_values_cannot_change_prediction(self) -> None:
        changed_padding = self.features.clone()
        changed_padding[~self.mask] = 1_000_000
        torch.testing.assert_close(
            self.model(self.features, self.mask),
            self.model(changed_padding, self.mask),
            rtol=0,
            atol=0,
        )

    def test_rejects_empty_samples(self) -> None:
        empty_mask = self.mask.clone()
        empty_mask[1] = False
        with self.assertRaisesRegex(ValueError, "at least one valid token"):
            self.model(self.features, empty_mask)


if __name__ == "__main__":
    unittest.main(verbosity=2)

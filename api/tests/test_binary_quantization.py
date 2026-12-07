"""Tests for Binary Quantization module.

Tests cover:
- Float32 to binary conversion
- Bit packing/unpacking
"""

import numpy as np
import pytest

from app.core.binary_quantization import (
    BQ_VERSION,
    BQConfig,
    batch_float32_to_binary,
    binary_to_bits,
    float32_to_binary,
)


class TestBQConfig:
    def test_to_dict(self):
        config = BQConfig(normalize=True)
        d = config.to_dict()
        assert d["rule"] == "sign_threshold_0"
        assert d["normalize"] is True
        assert d["version"] == BQ_VERSION


class TestFloat32ToBinary:
    def test_basic_conversion(self):
        # Simple case: 8 values, half positive, half negative
        vector = [1.0, -1.0, 0.5, -0.5, 0.0, -0.1, 0.1, -0.01]
        result = float32_to_binary(vector)

        # Expected: [1, 0, 1, 0, 1, 0, 1, 0] -> 0b10101010 = 170
        assert len(result) == 1
        assert result[0] == 170

    def test_invalid_dimension_raises(self):
        vector = [1.0] * 7  # Not divisible by 8
        with pytest.raises(ValueError, match="divisible by 8"):
            float32_to_binary(vector)


class TestBinaryToBits:
    def test_768_dim_roundtrip(self):
        np.random.seed(42)
        original = np.random.randn(768)
        binary = float32_to_binary(original)
        bits = binary_to_bits(binary, 768)

        # Verify bits match sign of original
        expected_bits = (original >= 0).astype(np.uint8)
        np.testing.assert_array_equal(bits, expected_bits)


class TestBatchFloat32ToBinary:
    def test_batch_conversion(self):
        vectors = [
            [1.0] * 8,
            [-1.0] * 8,
            [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        ]
        results = batch_float32_to_binary(vectors)

        assert len(results) == 3
        assert results[0][0] == 255  # All positive
        assert results[1][0] == 0    # All negative
        assert results[2][0] == 170  # Alternating

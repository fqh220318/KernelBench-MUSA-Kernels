"""CPU-only checks for MUSA build cache identity and environment isolation."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelbench.candidate import parse_candidate_source
from kernelbench.extension import _setup_source, extension_cache_key, scrubbed_environment


SOURCE = r'''
MUSA_CPP_SRC = """
torch::Tensor relu(torch::Tensor x);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("relu", &relu); }
"""
MUSA_DEVICE_SRC = "torch::Tensor relu(torch::Tensor x) { return x; }"
MUSA_FUNCTIONS = ["relu"]
class ModelNew:
    def forward(self, x):
        return MUSA_EXTENSION.relu(x)
'''


class ExtensionBuilderTests(unittest.TestCase):
    def setUp(self):
        self.candidate = parse_candidate_source(SOURCE)
        self.runtime = {"python": "3.10", "torch": "2.2", "torch_musa": "1.3", "device_arch": "mp_22"}

    def test_host_and_device_sources_have_distinct_object_stems(self):
        setup = _setup_source("module", (), (), ())
        self.assertIn("candidate_binding.cpp", setup)
        self.assertIn("candidate_device.mu", setup)

    def test_cache_key_is_deterministic_and_tracks_flags_and_runtime(self):
        first = extension_cache_key(self.candidate, self.runtime)
        self.assertEqual(first, extension_cache_key(self.candidate, dict(self.runtime)))
        self.assertNotEqual(first, extension_cache_key(self.candidate, self.runtime, musa_flags=["-O2"]))
        changed = {**self.runtime, "device_arch": "mp_23"}
        self.assertNotEqual(first, extension_cache_key(self.candidate, changed))

    def test_flags_are_validated_and_never_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "single-line"):
            extension_cache_key(self.candidate, self.runtime, musa_flags=["-O2\nmalicious"])
        with self.assertRaises(TypeError):
            extension_cache_key(self.candidate, self.runtime, musa_flags="-O2")

    def test_compile_environment_drops_credentials_and_sets_isolated_cache(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "OPENAI_API_KEY": "secret", "RELAY_TOKEN": "secret",
            "CUSTOM_BASE_URL": "secret", "MUSA_HOME": "/opt/musa",
        }):
            env = scrubbed_environment(Path(directory), 3)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("RELAY_TOKEN", env)
        self.assertNotIn("CUSTOM_BASE_URL", env)
        self.assertEqual(env["MUSA_HOME"], "/opt/musa")
        self.assertEqual(env["MAX_JOBS"], "3")
        self.assertTrue(env["TORCH_EXTENSIONS_DIR"].endswith("torch_extensions"))


if __name__ == "__main__":
    unittest.main()

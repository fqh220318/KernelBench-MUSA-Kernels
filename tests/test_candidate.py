"""CPU-only validation of the candidate submission contract."""
import unittest
from kernelbench.candidate import CandidateValidationError, parse_candidate_source

VALID = r'''
import torch
import torch.nn as nn
MUSA_CPP_SRC = r"""
torch::Tensor relu(torch::Tensor x);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("relu", &relu); }
"""
MUSA_DEVICE_SRC = r"""
torch::Tensor relu(torch::Tensor x) { return x; }
"""
MUSA_FUNCTIONS = ["relu"]
class ModelNew(nn.Module):
    def forward(self, x):
        return MUSA_EXTENSION.relu(x)
'''

class CandidateContractTests(unittest.TestCase):
    def test_valid_literal_submission_and_custom_call(self):
        candidate = parse_candidate_source(VALID)
        self.assertEqual(candidate.functions, ("relu",))
        self.assertEqual(len(candidate.source_sha256), 64)

    def test_missing_declaration_is_rejected(self):
        with self.assertRaisesRegex(CandidateValidationError, "Missing candidate declarations"):
            parse_candidate_source(VALID.replace('MUSA_FUNCTIONS = ["relu"]', ""))

    def test_nonliteral_extension_source_is_rejected(self):
        source = VALID.replace(
            'MUSA_DEVICE_SRC = r"""\ntorch::Tensor relu(torch::Tensor x) { return x; }\n"""',
            'MUSA_DEVICE_SRC = make_source()',
        )
        with self.assertRaisesRegex(CandidateValidationError, "must be a literal"):
            parse_candidate_source(source)

    def test_wrong_binding_or_forward_call_is_rejected(self):
        with self.assertRaisesRegex(CandidateValidationError, "does not export"):
            parse_candidate_source(VALID.replace('module.def("relu"', 'module.def("wrong"'))
        with self.assertRaisesRegex(CandidateValidationError, "must call an exported"):
            parse_candidate_source(VALID.replace("return MUSA_EXTENSION.relu(x)", "return torch.relu(x)"))

    def test_declared_function_must_be_called(self):
        source = VALID.replace('MUSA_FUNCTIONS = ["relu"]', 'MUSA_FUNCTIONS = ["relu", "other"]')
        source = source.replace('module.def("relu", &relu);', 'module.def("relu", &relu); module.def("other", &relu);')
        with self.assertRaisesRegex(CandidateValidationError, "unused by forward"):
            parse_candidate_source(source)

    def test_forbidden_python_import_and_file_access_are_rejected(self):
        with self.assertRaisesRegex(CandidateValidationError, "import is not allowed"):
            parse_candidate_source(VALID.replace("import torch", "import os\nimport torch"))
        with self.assertRaisesRegex(CandidateValidationError, "call is not allowed"):
            parse_candidate_source(VALID.replace("return MUSA_EXTENSION.relu(x)", "open('/tmp/x', 'w')\n        return MUSA_EXTENSION.relu(x)"))

    def test_size_limit_and_duplicate_constant(self):
        with self.assertRaisesRegex(CandidateValidationError, "exceeds"):
            parse_candidate_source(VALID + "#" + ("x" * (512 * 1024)))
        with self.assertRaisesRegex(CandidateValidationError, "Duplicate"):
            parse_candidate_source(VALID + '\nMUSA_FUNCTIONS = ["relu"]\n')

if __name__ == "__main__":
    unittest.main()

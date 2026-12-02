"""Fallback classification and dispatcher observations, using CPU tensors only."""
import unittest
from unittest.mock import patch

import torch

from kernelbench.fallback import backend_registration, classify_dispatch, fallback_warnings, observe_forward


class FallbackTests(unittest.TestCase):
    def item(self, device, n=32):
        return {'device':device,'numel':n}

    def test_accelerator_host_dispatch_is_not_cpu_compute(self):
        obs=classify_dispatch('aten::add',[self.item('musa:0'),self.item('cpu',1)],[self.item('musa:0')])
        self.assertFalse(obs['cpu_tensor_compute'])
        self.assertFalse(obs['device_to_host_tensor_copy'])

    def test_metadata_views_are_not_cpu_compute(self):
        obs=classify_dispatch('aten::view',[self.item('cpu')],[self.item('cpu')])
        self.assertFalse(obs['cpu_tensor_compute'])

    def test_cpu_tensor_arithmetic_and_d2h_are_observed(self):
        self.assertTrue(classify_dispatch('aten::sin',[self.item('cpu')],[self.item('cpu')])['cpu_tensor_compute'])
        self.assertTrue(classify_dispatch('aten::_to_copy',[self.item('musa:0')],[self.item('cpu')])['device_to_host_tensor_copy'])
        self.assertTrue(classify_dispatch('aten::copy_',[self.item('cpu'),self.item('musa:0')],[self.item('cpu')])['device_to_host_tensor_copy'])

    def test_scalar_sync_and_cpu_factory_are_separate(self):
        obs=classify_dispatch('aten::_local_scalar_dense',[self.item('musa:0',1)],[])
        self.assertTrue(obs['host_scalar_sync'])
        self.assertFalse(obs['cpu_tensor_compute'])
        self.assertTrue(classify_dispatch('aten::empty',[],[self.item('cpu')])['cpu_tensor_creation'])
        self.assertTrue(classify_dispatch('aten::add',[self.item('cpu',1)],[self.item('cpu',1)])['host_scalar_compute'])

    def test_native_fallback_registration_requires_actual_backend_row(self):
        table='CPU: registered at cpu.cpp [kernel]\nPrivateUse1: registered at CPUFallback.cpp [backend fallback]'
        with patch.object(torch._C,'_dispatch_dump_table',return_value=table):
            self.assertTrue(backend_registration(torch,'aten::test')['cpu_fallback_registration'])
        with patch.object(torch._C,'_dispatch_dump_table',return_value='CPU: registered at cpu.cpp [kernel]\nPrivateUse1: registered at musa.cpp [kernel]'):
            self.assertFalse(backend_registration(torch,'aten::test')['cpu_fallback_registration'])

    def test_warning_detection(self):
        warning='Operator aten::test is falling back to CPU'
        self.assertEqual(fallback_warnings(warning+'\n'+warning),[warning])
        self.assertEqual(fallback_warnings('ordinary host dispatch on CPU'),[])

    def test_real_torch_dispatch_mode_observes_cpu_arithmetic(self):
        class Runtime:
            @staticmethod
            def synchronize():pass
        runtime=Runtime();runtime.torch=torch
        report=observe_forward(lambda x: x*2+1,[torch.ones(8)],runtime)
        self.assertEqual(report['status'],'cpu_work_observed')
        self.assertGreater(report['operator_calls'],0)
        self.assertFalse(report['measurement_forward_instrumented'])
        self.assertFalse(report['native_backend_internals_verified'])


if __name__=='__main__':unittest.main()

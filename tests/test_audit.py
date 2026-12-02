"""Audit tests use CPU tensors and subprocess fixtures; never initialize MUSA."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from kernelbench.audit import main as audit_main, run_isolated, select_tasks, worker_environment
from kernelbench.audit_worker import ReferenceInstabilityError, classify_failure, execute_reference
from kernelbench.trees import OutputContractError, repeated_values_equal, require_finite, same_metadata, summarize, tensor_chunks

ROOT = Path(__file__).resolve().parents[1]


class CpuTestRuntime:
    timing_method = "cpu_test_host"
    evidence_level = "cpu_test_only"
    device = torch.device("cpu")

    def __init__(self):
        self.torch = torch

    def seed(self, value):
        torch.manual_seed(value)

    def synchronize(self):
        pass

    def timed_call(self, model, inputs):
        start = time.perf_counter()
        output = model(*inputs)
        elapsed = max((time.perf_counter()-start)*1000, 1e-9)
        return output, elapsed, elapsed

    def metadata(self):
        return {"test_runtime": True}


class TreeTests(unittest.TestCase):
    def test_mixed_output_integer_gate_is_exact(self):
        left = (torch.tensor([1.0]), torch.tensor([100000], dtype=torch.int64))
        right = (torch.tensor([1.00001]), torch.tensor([100001], dtype=torch.int64))
        self.assertFalse(repeated_values_equal(left,right,torch,atol=1,rtol=1))

    def test_nested_tree_dtype_shape_and_structure(self):
        a = {'result': [torch.ones(2), (torch.zeros(1,dtype=torch.int64),)]}
        facts = summarize(a,torch,torch.device('cpu'))
        require_finite(facts)
        self.assertTrue(same_metadata(facts,summarize(a,torch)))
        self.assertFalse(same_metadata(summarize((torch.ones(2),),torch),summarize([torch.ones(2)],torch)))
        self.assertFalse(same_metadata(summarize(torch.ones(2),torch),summarize(torch.ones(2,dtype=torch.float64),torch)))

    def test_nan_inf_and_wrong_device_are_rejected(self):
        with self.assertRaisesRegex(OutputContractError,'Non-finite'):
            require_finite(summarize(torch.tensor([float('nan'),float('inf')]),torch))
        with self.assertRaisesRegex(OutputContractError,'Expected tensor'):
            summarize(torch.ones(1),torch,torch.device('meta'))

    def test_noncontiguous_chunks_do_not_copy_entire_tensor(self):
        x=torch.arange(77).reshape(7,11).T
        chunks=list(tensor_chunks(x,max_elements=5))
        self.assertEqual(sum(v.numel() for v in chunks),x.numel())
        self.assertTrue(all(v.numel()<=5 for v in chunks))
        self.assertTrue(all(v.untyped_storage().data_ptr()==x.untyped_storage().data_ptr() for v in chunks))


class WorkerTests(unittest.TestCase):
    source = """import torch
class Model(torch.nn.Module):
    def forward(self,x): return {'values':x*2,'indices':torch.argmax(x,dim=1)}
def get_init_inputs(): return []
def get_inputs(): return [torch.rand(3,4)]
"""

    def run_source(self,directory,source=None,**updates):
        path=Path(directory)/'reference.py'
        path.write_text(source or self.source)
        job={'source_path':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'seed':0,'input_trials':2,'warmup':2,'repeats':3,'snapshot_limit_bytes':1024,
             'stability_atol':1e-3,'stability_rtol':1e-3}
        job.update(updates)
        return execute_reference(job,CpuTestRuntime())

    def test_real_worker_logic_cold_warm_multi_seed_and_int_output(self):
        with tempfile.TemporaryDirectory() as d:
            result=self.run_source(d)
        self.assertEqual(result['evidence_level'],'cpu_test_only')
        self.assertEqual(len(result['trials']),2)
        self.assertTrue(all(t['value_stability']['matches'] for t in result['trials']))
        self.assertNotEqual(result['trials'][0]['seed'],result['trials'][1]['seed'])
        self.assertEqual(result['fallback_check']['internal_cpu_fallback'],'native_backend_internals_not_proven')

    def test_snapshot_skip_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            result=self.run_source(d,snapshot_limit_bytes=0)
        self.assertFalse(result['trials'][0]['value_stability']['checked'])
        self.assertIn('reason',result['trials'][0]['value_stability'])

    def test_wrong_hash_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'hash changed'):
                self.run_source(d,source_sha256='wrong')

    def test_stateful_wrong_after_warmup_is_detected(self):
        source=self.source.replace("def forward(self,x): return {'values':x*2,'indices':torch.argmax(x,dim=1)}",
            "def __init__(self): super().__init__(); self.calls=0\n    def forward(self,x): self.calls+=1; return x+self.calls")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ReferenceInstabilityError):
                self.run_source(d,source)

    def test_failure_classes_do_not_call_everything_unsupported(self):
        self.assertEqual(classify_failure(RuntimeError('MUSA out of memory'))[0],'resource_error')
        self.assertEqual(classify_failure(ModuleNotFoundError('einops'))[0],'environment_error')
        self.assertEqual(classify_failure(RuntimeError('op not implemented for MUSA'))[0],'unsupported')
        self.assertEqual(classify_failure(ValueError('oops'))[0],'runtime_error')


class IsolationTests(unittest.TestCase):
    def test_secret_scrubbing_retains_runtime_paths(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'test','RELAY_TOKEN':'test','OTHER_ENV_FILE':'secret','MUSA_HOME':'/sdk'}):
            env=worker_environment(Path('/tmp/test'))
        self.assertNotIn('OPENAI_API_KEY',env)
        self.assertNotIn('RELAY_TOKEN',env)
        self.assertNotIn('OTHER_ENV_FILE',env)
        self.assertEqual(env['MUSA_HOME'],'/sdk')

    def test_timeout_then_next_worker_still_runs(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d)
            result=run_isolated([sys.executable,'-B','-c','import time; time.sleep(10)'],env=dict(os.environ),log_path=directory/'timeout.log',timeout=0.2,cwd=directory)
            self.assertTrue(result['timed_out'])
            result=run_isolated([sys.executable,'-B','-c','print(123)'],env=dict(os.environ),log_path=directory/'ok.log',timeout=5,cwd=directory)
            self.assertEqual(result,{'returncode':0,'timed_out':False})
            self.assertIn('123',(directory/'ok.log').read_text())

    def test_crash_returncode_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            result=run_isolated([sys.executable,'-B','-c','raise SystemExit(7)'],env=dict(os.environ),log_path=Path(d)/'fail.log',timeout=5,cwd=d)
        self.assertEqual(result['returncode'],7)

    def test_task_selection_rejects_malformed_or_duplicate_ids(self):
        self.assertEqual([(t.level,t.problem_id) for t in select_tasks(ROOT,explicit=['1:25','2:12'])],[(1,25),(2,12)])
        for ids in [['0:1'],['1:25','1:25'],['invalid']]:
            with self.assertRaises(ValueError):select_tasks(ROOT,explicit=ids)

    def test_batch_continues_after_failure_and_freezes_worker_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            out=base/'run'
            calls=[]
            def fake_worker(command, **kwargs):
                kwargs['log_path'].write_text('')
                job=json.loads(Path(command[-2]).read_text())
                status='unsupported' if not calls else 'supported'
                calls.append(job)
                result={'status':status,'failure_type':'unsupported_operator' if status!='supported' else None}
                Path(command[-1]).write_text(json.dumps(result))
                source_path=Path(kwargs['env']['PYTHONPATH'])/'kernelbench/audit_worker.py'
                self.assertTrue(source_path.is_file())
                return {'returncode':1 if status!='supported' else 0,'timed_out':False}
            driver=subprocess.CompletedProcess(['mthreads-gmi'],0,'No running processes found','')
            with patch('kernelbench.audit.subprocess.run',return_value=driver), \
                 patch('kernelbench.audit.run_isolated',side_effect=fake_worker),patch('builtins.print'):
                code=audit_main(['--root',str(ROOT),'--tasks','1:1','2:12','--output-dir',str(out),'--cache-root',str(base/'cache')])
            manifest=json.loads((out/'manifest.json').read_text())
            self.assertEqual(code,1)
            self.assertEqual(len(calls),2)
            self.assertTrue(manifest['complete'])
            self.assertEqual(manifest['status_counts'],{'unsupported':1,'supported':1})
            self.assertIn('audit_worker.py',manifest['auditor_sha256'])
    
    def test_busy_device_starts_no_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            driver=subprocess.CompletedProcess(['mthreads-gmi'],0,'GPU process is running','')
            with patch('kernelbench.audit.subprocess.run',return_value=driver), \
                 patch('kernelbench.audit.run_isolated') as worker,patch('sys.stderr'):
                with self.assertRaises(SystemExit):
                    audit_main(['--root',str(ROOT),'--tasks','1:1','--output-dir',str(base/'run'),'--cache-root',str(base/'cache')])
                worker.assert_not_called()

if __name__=='__main__':
    unittest.main()

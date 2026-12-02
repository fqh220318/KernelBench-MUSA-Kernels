"""Hardware controls: pure MUSA vs an intentional CPU round trip, on tiny tensors."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kernelbench.fallback import observe_forward
from kernelbench.runtime import MusaRuntime


def main():
    runtime=MusaRuntime()
    torch=runtime.torch
    torch.manual_seed(0)
    x=torch.rand(16,16).to(runtime.device)
    cases={
        'musa_elementwise':lambda x: torch.relu(x+1),
        'musa_matmul':lambda x: x@x,
        'intentional_cpu_roundtrip':lambda x: torch.sin(x.cpu()).to(runtime.device),
        'host_scalar_sync':lambda x: x+x[0,0].item(),
    }
    results={name:observe_forward(model,[x],runtime) for name,model in cases.items()}
    checks={
        'pure_elementwise_no_cpu_work':results['musa_elementwise']['status']=='no_observed_cpu_fallback',
        'pure_matmul_no_cpu_work':results['musa_matmul']['status']=='no_observed_cpu_fallback',
        'roundtrip_caught':results['intentional_cpu_roundtrip']['status']=='cpu_work_observed',
        'cpu_arithmetic_caught':'dispatcher_visible_cpu_tensor_compute' in results['intentional_cpu_roundtrip']['reasons'],
        'scalar_sync_not_mislabelled':results['host_scalar_sync']['status']=='no_observed_cpu_fallback',
    }
    payload={'runtime':runtime.metadata(),'checks':checks,'passed':all(checks.values()),'results':results}
    output=Path(sys.argv[1]);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'passed':payload['passed'],'checks':checks},sort_keys=True))
    return 0 if payload['passed'] else 1


if __name__=='__main__':raise SystemExit(main())

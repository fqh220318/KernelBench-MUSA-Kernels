"""Read an audit manifest without importing Torch or contacting the device."""
import argparse
import collections
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',type=Path,default=Path(__file__).resolve().parents[2]/'results/reference_full_launch.json')
    args=parser.parse_args()
    launch=json.loads(args.launch.read_text())
    manifest_path=Path(launch['output_dir'])/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    rows=manifest['results']
    report={
        'manifest':str(manifest_path),'complete':manifest['complete'],
        'selected_tasks':len(manifest['selected_tasks']),'finished_tasks':len(rows),
        'status_counts':dict(collections.Counter(row['status'] for row in rows)),
        'by_level':{str(level):dict(collections.Counter(row['status'] for row in rows if row['level']==level)) for level in (1,2,3)},
        'non_supported':[{'level':row['level'],'problem_id':row['problem_id'],'status':row['status'],
                          'failure_type':row.get('failure_type'),'message':str(row.get('failure_message',''))[:500]}
                         for row in rows if row['status']!='supported'],
    }
    print(json.dumps(report,indent=2,sort_keys=True))
    return 0


if __name__=='__main__':raise SystemExit(main())

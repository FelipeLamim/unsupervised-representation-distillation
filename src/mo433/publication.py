"""Portable, checksummed exports of scientific records; never modifies originals.

The full local export gate checks weights and feature caches. Consumers of the
compact export verify record integrity/completeness, not omitted model binaries.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path
from mo433.ioutil import atomic_write_json, sha256_file
from mo433.paths import project_root, resolve_inside
from mo433.pipeline.manifest import verify_study

PATTERNS = (
    'locked_config.json', 'benchmark/benchmark.json', 'splits/splits.json',
    'splits/splits.npz', 'init_states/registry.json', 'features/*.json',
    'runs/*/spec.json', 'runs/*/complete.json', 'runs/*/epochs.jsonl',
    'runs/*/attempts.jsonl', 'results/probes/*.json', 'results/diagnostics/*.json',
    'results/clustering/*.json', 'results/tsne/*.json', 'results/tsne/*.npz',
    'results/svm_hyperparameters.json', 'results/efficiency.json',
    'results/superseded_budget.json', 'teacher/*.json',
    'data_checks/stl10_verification.json', 'provenance/latest.json', 'provenance/revision.json',
)

def portable(value):
    if isinstance(value, dict):
        return {k: portable(v) for k,v in value.items() if k not in ('traceback_tail', 'hostname')}
    if isinstance(value, list): return [portable(v) for v in value]
    if isinstance(value, str):
        root=str(project_root())
        value=value.replace(root+'/', '').replace(root, '.')
        home=str(Path.home())
        return value.replace(home+'/', '<user>/').replace(home, '<user>')
    return value

def export_results(cfg, destination='artifacts'):
    src=resolve_inside(cfg['paths']['output_root']); dst=resolve_inside(destination)
    if dst == src or src in dst.parents or dst in src.parents:
        raise ValueError('export must be separate from the experiment output root')
    verification=verify_study(cfg,src,require_real=True)
    files={}
    for pattern in PATTERNS:
        for p in sorted(src.glob(pattern)):
            rel=p.relative_to(src).as_posix(); q=dst/rel; q.parent.mkdir(parents=True,exist_ok=True)
            if p.suffix in ('.json','.jsonl'):
                records = [json.loads(x) for x in p.read_text().splitlines()] if p.suffix=='.jsonl' else json.loads(p.read_text())
                clean=portable(records)
                if p.suffix=='.jsonl': q.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in clean))
                else: atomic_write_json(q,clean)
            else: shutil.copyfile(p,q)
            files[rel]={'source_sha256':sha256_file(p),'export_sha256':sha256_file(q)}
    assets=resolve_inside(cfg['paths']['asset_manifest'])
    if assets.exists():
        q=dst/'provenance/assets.json'; atomic_write_json(q,portable(json.loads(assets.read_text())))
        files[q.relative_to(dst).as_posix()]={'source_sha256':sha256_file(assets),'export_sha256':sha256_file(q)}
    manifest={'schema_version':1,'full_artifact_verification':verification,
              'scope':'Compact scientific records; original checkpoints, features and datasets remain local. Source hashes refer to original records; export hashes refer to portable copies.',
              'sanitization':'Project paths made relative; user-home paths replaced; hostname and traceback tails omitted. Numeric measurements are unchanged.',
              'files':files}
    atomic_write_json(dst/'publication_manifest.json',manifest)
    return verify_export(dst)

def verify_export(root):
    root=Path(root); m=json.loads((root/'publication_manifest.json').read_text())
    if m.get('schema_version')!=1: raise ValueError('unsupported publication manifest')
    for name, entry in m['files'].items():
        p=root/name
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('unsafe export path')
        if not p.is_file() or sha256_file(p)!=entry['export_sha256']:
            raise ValueError('missing or modified compact record: '+name)
    return {'verified_export_files':len(m['files']), 'scope':'record integrity; excluded weights/features not rechecked'}

if __name__=='__main__':
    from mo433.config import load_config
    print(export_results(load_config()))

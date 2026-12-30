"""Check the staged public file set without printing secret-like content."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    names=[p for p in subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().split(chr(0)) if p]
    forbidden=('.cache/','.vendor/','.venv/','models/','private_inputs/','__pycache__/')
    patterns=[re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
              re.compile(rb'gh[pousr]_[A-Za-z0-9]{25,}'),re.compile(rb'github_pat_[A-Za-z0-9_]{30,}')]
    for name in names:
        assert not any(p in name for p in forbidden), name
        assert name not in ('data/samples.jsonl','data/variants.jsonl')
        assert not name.endswith(('.pfx','.key','.pyc')),name
        payload=(ROOT/name).read_bytes()
        if not name.endswith('.png'):
            assert not any(p.search(payload) for p in patterns), 'Secret-like pattern in '+name
    for line in (ROOT/'data/sample_manifest.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        assert not {'text','question','human_answers','chatgpt_answers'} & row.keys()
    output={'tracked_files_checked':len(names),'raw_text_excluded':True,'cache_and_model_files_excluded':True,
        'sample_manifest_has_no_full_text':True,'secret_patterns_found':0}
    (ROOT/'results/publication_audit.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output))


if __name__=='__main__':main()

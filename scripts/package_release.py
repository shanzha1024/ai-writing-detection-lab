"""Package only Git-indexed public artifacts, excluding cached and private text."""
from __future__ import annotations
import hashlib
import argparse
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def tracked():
    content=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z'])
    return sorted(s for s in content.decode('utf-8').split(chr(0)) if s)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', default='AI文本检测与透明编辑_实验提交包.zip')
    args=parser.parse_args()
    paths=tracked()
    forbidden=('.cache/','.vendor/','.venv/','models/','private_inputs/','__pycache__/')
    for relative in paths:
        assert not any(part in relative for part in forbidden),relative
        assert relative not in ('data/samples.jsonl','data/variants.jsonl')
        assert not relative.endswith(('.pfx','.key','.pyc'))
    validation=json.loads((ROOT/'results/artifact_validation.json').read_text(encoding='utf-8'))
    checksums=[]
    for relative in paths:
        if relative=='SHA256SUMS':continue
        checksums.append(hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()+'  '+relative)
    (ROOT/'SHA256SUMS').write_text('\n'.join(checksums)+'\n',encoding='utf-8')
    subprocess.run(['git','-C',str(ROOT),'add','SHA256SUMS'],check=True)
    paths=tracked()
    output=ROOT.parent/args.output
    if output.exists():
        raise FileExistsError('提交包已存在，请另存旧包或更换输出名称。')
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as archive:
        for relative in paths:
            archive.write(ROOT/relative,'ai-writing-detection-lab/'+relative)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==len(paths)
    print(json.dumps({'package':str(output),'bytes':output.stat().st_size,'files':len(paths),
        'prediction_rows':validation['verified_prediction_rows'],'private_or_raw_text_files':0,
        'remote_published':json.loads((ROOT/'PUBLICATION_STATUS.json').read_text(encoding='utf-8'))['remote_published']},ensure_ascii=False))


if __name__=='__main__':main()

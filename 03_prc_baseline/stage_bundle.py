"""Freeze explicit PRC scientific source; never submits jobs."""
from pathlib import Path
import shutil
import base_runtime as base

HERE=Path(__file__).resolve().parent
NAMES=("base_runtime.py","modulation.py","codec.py","native_backend.py","run_prc.py",
       "integrity.py","verify_result.py","analyze.py","test_codec.py","test_design.py",
       "protocol.json","parent_protocol.json","README.md","katana_prc.pbs","stage_bundle.py")


def stage():
    names=sorted(list(NAMES)+[p.relative_to(HERE).as_posix() for p in (HERE/"vendor").rglob("*")
                            if p.is_file() and "__pycache__" not in p.parts])
    records=[{"bundle_path":n,"size":(HERE/n).stat().st_size,"sha256":base.sha256_file(HERE/n)} for n in names]
    digest=base.digest_json(records)
    tag=digest[:16]
    target=HERE/"staged"/tag
    run=HERE/"runs"/("prc-"+tag)
    if target.exists() or run.exists(): raise FileExistsError("Existing frozen bundle")
    target.mkdir(parents=True)
    run.mkdir(parents=True)
    for name in names:
        (target/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(HERE/name,target/name)
    (target/"source.sha256").write_bytes("".join(f"{r['sha256']}  {r['bundle_path']}\n" for r in records).encode())
    manifest={"run_id":"prc-"+tag,"bundle_id":tag,"code_sha256":digest,"bundle":str(target),"source_files":records,
        "remote_root":"/path/to/scratch/esm-iclr2027-reviewer-response-prc-20260920",
        "resources":{"cpus":2,"memory_gb":12,"gpus":1,"walltime_minutes":120,"gpu_exclude_only":"RP6000"},
        "common":{"cases":128,"shards":32,"records":640},"native":{"pairs":32,"shards":32,"records":320},
        "cpu_tests":"pending","logic_review":"pending","systems_review":"pending","submission":"not_submitted"}
    base.write_json(run/"manifest.json",manifest)
    (run/"review.md").write_text(f"# PRC frozen bundle review\n\n- code-sha256: {digest}\n- logic-review: pending\n- systems-review: pending\n",encoding="utf-8")
    base.write_json(HERE/"freeze-current.json",manifest)
    print(base.canonical_json(manifest))


if __name__=="__main__": stage()

"""Create a local immutable source candidate; never submit or update paper/gates."""
from datetime import datetime,timezone
from pathlib import Path
import shutil
import common


def freeze():
    common.check_vendor()
    inventory=common.inventory();digest=common.digest(inventory);bundle=digest[:16]
    stage=common.HERE/'staged'/bundle;run=common.HERE/'runs'/('sw-author-'+bundle)
    if stage.exists() or run.exists():raise FileExistsError('Keep previous frozen candidate unchanged')
    stage.mkdir(parents=True);run.mkdir(parents=True)
    for name in inventory:
        target=stage/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(common.HERE/name,target)
    if common.inventory(stage)!=inventory:raise ValueError('Staged bytes differ')
    common.write(run/'manifest.json',{'study':'sw-archived-author-validation','bundle':bundle,'code_sha256':digest,
        'frozen_at':datetime.now(timezone.utc).isoformat(),'status':'local preparation; not admitted',
        'source_files':[{'bundle_path':n,'path':str((common.HERE/n).resolve()),'sha256':h} for n,h in inventory.items()],
        'local_tests':'pending','logic_review':'pending','systems_review':'pending','remote_submission':'prohibited in this task',
        'planned_smoke_command':'python -B run_validation.py images --mode smoke --signature 9001 --start 0 --model-path PINNED_LOCAL_F32_SD15 --output FRESH_OUTPUT',
        'formal_matrix':'2 signatures x16 fixed captions,2 complete signature groups of16 images,clean/jpeg70/jpeg50;32generations96inversions'})
    print(common.canonical({'bundle':bundle,'digest':digest,'staged':str(stage),'run':str(run)}))


if __name__=='__main__':freeze()

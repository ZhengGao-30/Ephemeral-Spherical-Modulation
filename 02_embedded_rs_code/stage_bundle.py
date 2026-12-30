"""Freeze immutable local source; admission and reviews are separate."""
from datetime import datetime,timezone
from pathlib import Path
import json,shutil
import integrity
from deps import base_runtime as base


def main():
    integrity.verify_dependencies()
    inventory=integrity.inventory();full=base.digest_json(inventory);prefix=full[:16]
    staged=integrity.HERE/'staged'/prefix;run=integrity.HERE/'runs'/('ecc-'+prefix)
    if staged.exists() or run.exists():raise FileExistsError('Digest already frozen; preserve history')
    staged.mkdir(parents=True);run.mkdir(parents=True)
    for name in inventory:
        target=staged/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(integrity.HERE/name,target)
    if integrity.inventory(staged)!=inventory:raise ValueError('Staged bytes differ')
    manifest={'study':'same-rs-ecc','bundle':prefix,'code_sha256':full,'frozen_at':datetime.now(timezone.utc).isoformat(),
              'source_files':[{'bundle_path':n,'path':str((integrity.HERE/n).resolve()),'sha256':h} for n,h in inventory.items()],
              'local_tests':'pending','review_status':'pending','logic_review':'pending','systems_review':'pending'}
    base.write_json(run/'manifest.json',manifest)
    (run/'review.md').write_text('# Frozen source review\n\nTwo fresh independent reviews pending. No remote admission.\n',encoding='utf-8')
    print(json.dumps({'bundle':prefix,'digest':full,'staged':str(staged),'run':str(run)},indent=2))


if __name__=='__main__':main()

"""Capture actual author-version schedules from a content-bound model scheduler."""
import argparse
from pathlib import Path
import common
from author import snapshot


def probe(config_path, output):
    common.runtime(require_author=True)
    common.configure_cache(Path(output).parent)
    from diffusers import DPMSolverMultistepScheduler, DDIMInverseScheduler
    config_path = Path(config_path)
    config = common.read(config_path)
    schedules = {}
    for label, cls in (('generation', DPMSolverMultistepScheduler), ('inversion', DDIMInverseScheduler)):
        scheduler = cls.from_config(config)
        scheduler.set_timesteps(50, device='cpu')
        schedules[label] = snapshot(scheduler)
    result = {'source_digest': common.source_digest(), 'runtime': common.runtime(),
              'input_config_sha256': common.sha(config_path), 'schedules': schedules}
    common.write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); probe(a.config, a.output)

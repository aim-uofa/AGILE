"""Run the existing estimators on a prepared custom-video directory."""
import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
from pathlib import Path
import os
import re
import shutil
import subprocess

from preprocessing.check_inputs import check_sequence
from preprocessing.prepare_video import digest, validate_masks

PROJECT = Path(__file__).resolve().parents[1]
STAGES = ('wilor', 'selection', 'depth', 'alignment', 'object')
OUTPUTS = dict(zip(STAGES, ('wilor_raw', 'wilor', 'moge', 'hand_processed', 'object_pose')))


def tree_hash(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if not files:
        raise ValueError(f'Empty stage output: {root}')
    return {str(p.relative_to(root)): digest(p) for p in files}


def commands(sequence, mesh, config):
    root, mesh = Path(sequence).resolve(), Path(mesh).resolve()
    required = {'mano_model_root', 'wilor_path', 'moge_path', 'foundationpose_path'}
    allowed = required | {'wilor_env', 'moge_env', 'foundationpose_env', 'optimization_env', 'register_interval'}
    if required - config.keys() or config.keys() - allowed:
        raise ValueError(f'Invalid toolchain keys: missing={sorted(required-config.keys())}, unknown={sorted(config.keys()-allowed)}')
    cfg = dict(config)
    for key in required:
        cfg[key] = str(Path(cfg[key]).expanduser().resolve())
    interval = cfg.get('register_interval', 1)
    if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
        raise ValueError('register_interval must be a positive integer')
    # The FoundationPose fork still interpolates these paths into shell commands.
    for value in (str(mesh), str(root), cfg['foundationpose_path']):
        if not re.fullmatch(r'[A-Za-z0-9_./-]+', value):
            raise ValueError('FoundationPose requires paths without spaces or shell characters')
    optim = cfg.get('optimization_env', 'agile-optim')
    steps = [
        ('wilor', cfg.get('wilor_env', 'wilor'), cfg['wilor_path'],
         ['demo_vid.py', '--img_folder', root/'rgb', '--out_folder', root/'wilor_raw']),
        ('selection', optim, PROJECT,
         ['-m', 'preprocessing.filter_wilor', '--sequence-dir', root,
          '--input-dir', root/'wilor_raw', '--output-dir', root/'wilor']),
        ('depth', cfg.get('moge_env', 'moge'), PROJECT,
         [PROJECT/'preprocessing/export_moge.py', '--moge-repo', cfg['moge_path'], '--version', 'v2',
          '--img-path', root/'rgb', '--outdir', root, '--scene-name', 'moge']),
        ('alignment', optim, PROJECT,
         ['-m', 'preprocessing.process_hand', '--data-dir', root, '--mano-model-path', cfg['mano_model_root']]),
        ('object', cfg.get('foundationpose_env', 'foundationpose'), cfg['foundationpose_path'],
         ['run_demo.py', '--mesh_file', mesh, '--depth_dir', root/'moge', '--rgb_dir', root/'rgb',
          '--mask_dir', root/'mask', '--debug_dir', root/'object_pose', '--scale_mesh',
          '--periodic_register', '--register_interval', interval, '--register_cone_angle', '30.0',
          '--global_register_only', '--scale_all'])]
    return [{'stage': stage, 'cwd': str(cwd),
             'command': ['conda', 'run', '--no-capture-output', '-n', env, 'python', *map(str, args)]}
            for stage, env, cwd, args in steps]


@contextmanager
def workflow_lock(root):
    import fcntl
    with (root / '.preprocessing.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another preprocessing process holds this sequence') from exc
        yield


def save_state(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(path)


def run(sequence, mesh, config, *, resume=False):
    root, mesh = Path(sequence).resolve(strict=True), Path(mesh).resolve(strict=True)
    validate_masks(root)
    plan = commands(root, mesh, config)
    assets = {p.name: digest(p) for p in sorted(mesh.parent.iterdir())
              if p.is_file() and p.suffix.lower() in {'.obj', '.mtl', '.png', '.jpg', '.jpeg'}}
    identity = {'plan': plan, 'rgb': tree_hash(root/'rgb'), 'masks': tree_hash(root/'mask'),
                'mesh': str(mesh), 'mesh_directory_assets': assets,
                'orchestrator_sha256': digest(__file__)}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    with workflow_lock(root):
        state_path = root/'pipeline-state.json'
        if state_path.exists():
            if not resume:
                raise FileExistsError('Existing pipeline state; pass --resume to continue verified stages')
            state = json.loads(state_path.read_text())
            if state['fingerprint'] != fingerprint:
                raise ValueError('Inputs, mesh, commands or workflow code changed; use a fresh sequence')
        else:
            if any((root/name).exists() for name in OUTPUTS.values()):
                raise FileExistsError('Untracked estimator outputs already exist; use a fresh prepared sequence')
            state = {'fingerprint': fingerprint, 'inputs': identity, 'stages': {}}
            save_state(state_path, state)
        for step in plan:
            name = step['stage']
            record = state['stages'].get(name, {})
            target = root/OUTPUTS[name]
            if record.get('status') == 'success':
                if tree_hash(target) != record['output_sha256']:
                    raise ValueError(f'Completed stage output changed: {name}')
                continue
            attempt = len(record.get('attempts', [])) + 1
            attempt_dir = root/'.preprocessing-attempts'/name/f'attempt_{attempt:02d}'
            attempt_dir.mkdir(parents=True)
            if target.exists():
                # Failed partial outputs remain available for diagnosis.
                shutil.move(str(target), str(attempt_dir/'previous_partial_output'))
            item = {'attempt': attempt, 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'command': step['command'], 'log': str(attempt_dir/'run.log'), 'returncode': None}
            record.setdefault('attempts', []).append(item)
            record['status'] = 'running'
            state['stages'][name] = record
            save_state(state_path, state)
            with (attempt_dir/'run.log').open('w') as log:
                result = subprocess.run(step['command'], cwd=step['cwd'], stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, 'PYTHONNOUSERSITE': '1'})
            item['returncode'] = result.returncode
            record['status'] = 'failed'
            save_state(state_path, state)
            if result.returncode:
                raise RuntimeError(f'{name} failed; inspect {item["log"]}; completed stages are retained')
            record['output_sha256'] = tree_hash(target)
            record['status'] = 'success'
            save_state(state_path, state)
        report = check_sequence(root, root/'object_pose')
        report.update({'pipeline_fingerprint': fingerprint, 'dataset': 'custom'})
        (root/'preprocessing.json').write_text(json.dumps(report, indent=2)+'\n')
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence-dir', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, required=True, help='Selected textured OBJ with its MTL and textures')
    parser.add_argument('--config', type=Path, required=True, help='Tool locations and Conda environments')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    result = commands(args.sequence_dir, args.mesh, cfg) if args.dry_run else run(
        args.sequence_dir, args.mesh, cfg, resume=args.resume)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

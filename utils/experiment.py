"""Experiment metadata, CSV logging and checkpoint bookkeeping."""
import csv
import json
import hashlib
import platform
import shutil
import subprocess
import warnings
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import torch
import config
from utils.evaluation import DETAIL_FIELDS, SUMMARY_FIELDS

TRAIN_FIELDS = ['step', 'episode', 'score', 'return', 'epsilon', 'loss']


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git_info():
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], stderr=subprocess.DEVNULL,
                                           text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = git('status', '--porcelain')
    return {'commit': git('rev-parse', 'HEAD'),
            'dirty': bool(status) if status is not None else None}


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    files = list(root.glob("*.py")) + [root / "requirements.txt"]
    for directory in ("agents", "environments", "utils"):
        files.extend((root / directory).rglob("*.py"))
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files) if p.is_file()}


def software_versions():
    packages = ['torch', 'numpy', 'gymnasium', 'flappy-bird-gymnasium',
                'opencv-python', 'matplotlib', 'pygame']
    versions = {'python': platform.python_version()}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def save_run_config(path, args, algorithm, start_step):
    """Keep the original protocol and append one metadata entry per session."""
    path = Path(path)
    # Effective evaluation settings are recorded separately from defaults.
    excluded = {'EVAL_EVERY', 'EVAL_EPISODES', 'EVAL_SEED', 'PIPE_GAP'}
    # Do not add unused extension settings to legacy algorithms' protocols.
    components = algorithm.split('_')
    if 'nstep' not in components:
        excluded.add('N_STEP')
    if 'per' not in components:
        excluded.update(k for k in vars(config) if k.startswith('PER_'))
    hyperparameters = {k: v for k, v in vars(config).items()
                       if k.isupper() and k not in excluded}
    protocol = {'algorithm': algorithm, 'training_seed': args.seed,
                'train_pipe_gap': args.pipe_gap, 'eval_pipe_gap': args.pipe_gap,
                'eval_seed': args.eval_seed, 'eval_episodes': args.eval_episodes,
                'environment': 'FlappyBird-v0', 'use_lidar': False,
                'render_mode': 'rgb_array', 'preprocessing': 'grayscale, resize, frame stack',
                'reward_negative_events': 'unchanged from environment',
                'hyperparameters': hyperparameters}
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['protocol'] != protocol:
            changed = [key for key in protocol if data['protocol'].get(key) != protocol[key]]
            raise SystemExit('Resume configuration differs: ' + ', '.join(changed) +
                             '. Restore the original settings or start a new run.')
    else:
        data = {'schema_version': 1, 'run': args.run, 'protocol': protocol,
                'legacy_history_unverified': bool(args.resume), 'sessions': []}
        if args.resume:
            warnings.warn('Legacy checkpoint has no run_config.json. Earlier settings cannot be verified.')
    session = {'started_at_utc': utc_now(), 'resume': args.resume,
               'start_step': start_step, 'target_steps': args.steps,
               'eval_every': args.eval_every, 'device': args.device,
               'platform': platform.platform(), 'software': software_versions(),
               'git': git_info(), 'source_sha256': source_hashes(),
               'arguments': vars(args).copy()}
    if torch.device(args.device).type == 'cuda':
        session['gpu'] = torch.cuda.get_device_name(torch.device(args.device))
    data['sessions'].append(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_rows(path, fields, rows):
    """Replace a CSV atomically so an interrupted write cannot truncate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def upsert_evaluation(folder, summary, details):
    """One evaluation batch per step; retrying a step replaces that batch."""
    step = summary['step']
    for name, fields, batch in [('evaluation_episodes.csv', DETAIL_FIELDS, details),
                                 ('evaluation_log.csv', SUMMARY_FIELDS, [summary])]:
        path = folder / name
        rows = [r for r in read_rows(path) if int(r['step']) != step]
        rows.extend(batch)
        rows.sort(key=lambda r: (int(r['step']), int(r.get('eval_episode', 0))))
        write_rows(path, fields, rows)


def evaluation_complete(folder, step, count, seed, pipe_gap):
    summary = [r for r in read_rows(folder / 'evaluation_log.csv') if int(r['step']) == step]
    raw = [r for r in read_rows(folder / 'evaluation_episodes.csv') if int(r['step']) == step]
    return (len(summary) == 1 and int(summary[0]['eval_episodes']) == count
            and len(raw) == count
            and {int(r['eval_seed']) for r in raw} == set(range(seed, seed + count))
            and all(int(r['pipe_gap']) == pipe_gap for r in raw))


def milestone_path(directory, step):
    return directory / 'milestones' / f'step_{step:09d}.pth'


def atomic_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp')
    shutil.copy2(source, tmp)
    tmp.replace(target)


def refresh_best(directory, folder, current_step, episodes, seed, pipe_gap):
    """Best among evaluated, available milestones using this validation protocol."""
    raw_by_step = {}
    for row in read_rows(folder / 'evaluation_episodes.csv'):
        raw_by_step.setdefault(int(row['step']), []).append(row)
    candidates = []
    for row in read_rows(folder / 'evaluation_log.csv'):
        step = int(row['step'])
        raw = raw_by_step.get(step, [])
        if (step <= current_step and milestone_path(directory, step).exists()
                and int(row['eval_episodes']) == episodes and len(raw) == episodes
                and {int(r['eval_seed']) for r in raw} == set(range(seed, seed + episodes))
                and all(int(r['pipe_gap']) == pipe_gap for r in raw)):
            candidates.append((float(row['mean_score']), -step))
    if candidates:
        # Ties prefer the earlier checkpoint.
        score, negative_step = max(candidates)
        atomic_copy(milestone_path(directory, -negative_step), directory / 'dqn_best.pth')
        return -negative_step, score
    return None


def reconcile_resume(directory, folder, step):
    """Archive records newer than the restored checkpoint before appending."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for name, fields in [('training_log.csv', TRAIN_FIELDS),
                         ('evaluation_log.csv', SUMMARY_FIELDS),
                         ('evaluation_episodes.csv', DETAIL_FIELDS)]:
        path = folder / name
        rows = read_rows(path)
        kept = [r for r in rows if int(r['step']) <= step]
        if len(kept) != len(rows):
            backup = folder / 'recovery' / stamp / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
            write_rows(path, fields, kept)
            print(f'Archived rows beyond restored checkpoint: {backup}')
    for path in (directory / 'milestones').glob('step_*.pth'):
        if int(path.stem.split('_')[-1]) > step:
            backup = directory / 'recovery' / stamp / path.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            path.replace(backup)
    # These aliases will be recreated from the resumed run's valid milestones.
    for name in ('dqn_best.pth', 'dqn_final.pth'):
        path = directory / name
        if path.exists():
            backup = directory / 'recovery' / stamp / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            path.replace(backup)

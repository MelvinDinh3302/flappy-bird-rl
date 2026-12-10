"""Rename a trained RL run without changing its checkpoints or results."""
import argparse
import json
import re
from pathlib import Path
import tempfile


def valid_name(name):
    # Portable directory names; prevent paths and Windows device names.
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or name.endswith('.'):
        raise ValueError(f'Invalid run name: {name!r}')
    reserved = {'CON', 'PRN', 'AUX', 'NUL'} | {
        f'{prefix}{n}' for prefix in ('COM', 'LPT') for n in range(1, 10)
    }
    if name.split('.')[0].upper() in reserved:
        raise ValueError(f'Reserved directory name: {name!r}')


def rename_run(old_name, new_name, root=None, dry_run=False):
    valid_name(old_name)
    valid_name(new_name)
    if old_name.casefold() == new_name.casefold():
        raise ValueError('Choose a different name (case-only renames are not supported).')

    root = Path(root) if root is not None else Path(__file__).resolve().parent
    pairs = [(root / folder / old_name, root / folder / new_name)
             for folder in ('checkpoints', 'results')]

    # Check both folders before changing either one.
    for source, destination in pairs:
        if not source.is_dir() or source.is_symlink():
            raise ValueError(f'Source directory missing or not a regular directory: {source}')
        if destination.exists() or destination.is_symlink():
            raise ValueError(f'Destination already exists: {destination}')

    metadata = pairs[1][0] / 'run_config.json'
    data = None
    if metadata.exists() or metadata.is_symlink():
        if not metadata.is_file() or metadata.is_symlink():
            raise ValueError(f'Invalid metadata file: {metadata}')
        data = json.loads(metadata.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('run_config.json must contain a JSON object.')
        data['run'] = new_name

    for source, destination in pairs:
        print(f'{source.relative_to(root)} -> {destination.relative_to(root)}')
    if data is not None:
        print(f'Update results/{new_name}/run_config.json: run = {new_name!r}')
    else:
        print('No run_config.json found; skipping metadata update (legacy run).')
    if dry_run:
        print('Dry run: no files changed.')
        return

    moved = []
    temporary = None
    try:
        for source, destination in pairs:
            source.rename(destination)
            moved.append((source, destination))

        if data is not None:
            metadata = pairs[1][1] / 'run_config.json'
            # Write atomically, leaving the original intact if writing fails.
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                             dir=metadata.parent, delete=False) as f:
                temporary = Path(f.name)
                json.dump(data, f, indent=2, sort_keys=True)
                f.write('\n')
            temporary.replace(metadata)
    except (Exception, KeyboardInterrupt):
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as error:
                print(f'Could not remove temporary file: {error}')
        # Best-effort rollback if a move or metadata update fails.
        for source, destination in reversed(moved):
            try:
                if source.exists() or source.is_symlink():
                    raise OSError(f'Original path already exists: {source}')
                destination.rename(source)
            except OSError as error:
                print(f'Rollback failed for {destination}: {error}')
        raise

    print(f'Renamed {old_name!r} to {new_name!r}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old_name', help='Existing run name')
    parser.add_argument('new_name', help='New run name')
    parser.add_argument('--dry-run', action='store_true', help='Preview without changing files')
    args = parser.parse_args()
    try:
        rename_run(args.old_name, args.new_name, dry_run=args.dry_run)
    except (ValueError, OSError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()

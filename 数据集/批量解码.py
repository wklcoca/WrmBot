#!/usr/bin/env python3
"""批量解码 .gior → .gioreplay（断点续传）
用法: python3 批量解码.py --budget 420"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..'))
LOSSLESS_DECODER = os.path.join(REPO, 'wrmbot', 'tools', 'lossless_replay_decoder.py')
FAILURES = os.path.join(ROOT, 'meta', 'decode_failures.json')
_CORE_KEYS = (
    'version', 'id', 'mapWidth', 'mapHeight', 'usernames', 'generals',
    'mountains', 'cities', 'cityArmies', 'moves', 'afks', 'teams', 'map_title',
)


class BatchDecodeError(ValueError):
    def __init__(self, reason, detail=''):
        self.reason = reason
        super().__init__(detail or reason)


def _load_lossless_decoder():
    spec = importlib.util.spec_from_file_location('wrmbot_lossless_replay_decoder', LOSSLESS_DECODER)
    if spec is None or spec.loader is None:
        raise RuntimeError('lossless_decoder_not_found')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LOSSLESS = _load_lossless_decoder()

def ls(d):
    """Enumerate files portably; never depend on a Unix shell command."""
    return sorted(entry.name for entry in os.scandir(d))


def atomic_json(path, value):
    directory = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(prefix='.decoded-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(value, handle, ensure_ascii=False, separators=(',', ':'))
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

def _load_failures():
    try:
        with open(FAILURES, encoding='utf-8') as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, list):
        return {}
    failures = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        source = item.get('source')
        file = item.get('file')
        if isinstance(source, str) and isinstance(file, str):
            failures[(source, file)] = item
    return failures


def _write_failures(failures):
    atomic_json(FAILURES, [failures[key] for key in sorted(failures)])


def _decoded_is_valid(path):
    if not os.path.exists(path) or os.path.getsize(path) <= 0:
        return False
    try:
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and 'moves' in payload and 'mapWidth' in payload


def _load_json_object(path):
    try:
        with open(path, encoding='utf-8') as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _core_fields_match(previous, current):
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return True
    for key in _CORE_KEYS:
        if key in previous and previous.get(key) != current.get(key):
            return False
    return True


def _decode_atomic(source, destination, *, fail_on_unknown=False):
    directory = os.path.dirname(destination) or '.'
    fd, temp_path = tempfile.mkstemp(prefix='.decoded-', suffix='.gioreplay', dir=directory)
    os.close(fd)
    try:
        replay = _LOSSLESS.decode_file(source, temp_path, fail_on_unknown=fail_on_unknown)
        if 'moves' not in replay or 'mapWidth' not in replay:
            raise ValueError('lossless_decoder_missing_core_fields')
        previous = _load_json_object(destination)
        if previous is not None and not _core_fields_match(previous, replay):
            raise BatchDecodeError('lossless_decoder_core_field_mismatch')
        os.replace(temp_path, destination)
        return replay
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def main(
    budget,
    node_executable='node',
    *,
    refresh=False,
    fail_on_unknown=False,
    output_root=None,
):
    # node_executable is retained for CLI compatibility with older runbooks.
    # The current decoder is first-party Python and does not call converter.js.
    output_root = output_root or os.path.join(ROOT, 'decoded_lossless')
    t0 = time.time()
    done_count = 0
    failures = _load_failures()
    for ds in sorted(ls(os.path.join(ROOT, 'raw'))):
        rawdir = os.path.join(ROOT, 'raw', ds)
        if not os.path.isdir(rawdir):
            continue
        outdir = os.path.join(output_root, ds)
        os.makedirs(outdir, exist_ok=True)
        for f in sorted(ls(rawdir)):
            if not f.endswith('.gior'):
                continue
            out = os.path.join(outdir, f[:-5] + '.gioreplay')
            key = (ds, f)
            if not refresh and _decoded_is_valid(out) and key not in failures:
                failures.pop(key, None)
                continue
            if time.time() - t0 > budget:
                print(f'时间到，本轮解码 {done_count} 局')
                _write_failures(failures)
                return
            try:
                _decode_atomic(os.path.join(rawdir, f), out, fail_on_unknown=fail_on_unknown)
                failures.pop(key, None)
                done_count += 1
                if done_count % 100 == 0:
                    print(f'[{ds}] 已解码 {done_count}...', flush=True)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                reason = getattr(exc, 'reason', 'lossless_decoder_failed')
                failures[key] = {
                    'source': ds,
                    'file': f,
                    'reason': reason,
                    'detail': str(exc),
                }
                print(f'失败 {ds}/{f}: {reason}', flush=True)
    _write_failures(failures)
    print(f'✅ 全部解码完成，本轮 {done_count} 局')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=float, default=420)
    ap.add_argument('--node', default='node', help='Explicit Node.js executable path.')
    ap.add_argument('--refresh', action='store_true', help='Re-decode existing outputs instead of skipping valid files.')
    ap.add_argument('--fail-on-unknown', action='store_true', help='Fail closed when decoded replay has non-empty unknown fields.')
    ap.add_argument(
        '--output-root',
        help='Decoded output directory (default: 数据集/decoded_lossless, which is Git-ignored).',
    )
    args = ap.parse_args()
    main(
        args.budget,
        args.node,
        refresh=args.refresh,
        fail_on_unknown=args.fail_on_unknown,
        output_root=args.output_root,
    )

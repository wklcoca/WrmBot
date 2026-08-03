#!/usr/bin/env python3
"""generals.io replay 批量下载器（可断点续传）
用法: python3 下载器.py --budget 420   # 跑 budget 秒后自动保存进度退出
"""
import json, os, sys, time, argparse, urllib.parse, tempfile
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
META = os.path.join(ROOT, 'meta')
RAW = os.path.join(ROOT, 'raw')
os.makedirs(META, exist_ok=True)

API = 'https://generals.io/api/replaysForUsername?u={}&count=200&offset={}'
S3 = 'https://generalsio-replays-na.s3.amazonaws.com/{}.gior'
LIST_REQUEST_TIMEOUT_SECONDS = 20.0
LIST_MAX_RETRIES = 3
LIST_RETRY_BASE_SECONDS = 2.0


class ListFetchError(RuntimeError):
    """A player-list request failed with a stable, machine-readable reason."""

    def __init__(self, username: str, reason: str) -> None:
        super().__init__(f"{reason}: {username}")
        self.username = username
        self.reason = reason

def _atomic_json(path, value):
    """Write metadata without leaving a truncated queue after interruption."""
    directory = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(prefix='.queue-', suffix='.tmp', dir=directory)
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


def fetch_list(
    username,
    *,
    refresh=False,
    timeout=LIST_REQUEST_TIMEOUT_SECONDS,
    max_retries=LIST_MAX_RETRIES,
):
    """拉取某玩家全部 replay 列表（带缓存）"""
    if timeout <= 0 or type(max_retries) is not int or max_retries <= 0:
        raise ValueError("timeout must be positive and max_retries must be a positive int")
    cache = os.path.join(META, 'list_%s.json' % urllib.parse.quote(username, safe=''))
    if os.path.exists(cache) and not refresh:
        return json.load(open(cache))
    out = []
    for off in range(0, 100000, 200):
        last_reason = 'list_request_error'
        for retry in range(max_retries):
            try:
                r = requests.get(
                    API.format(urllib.parse.quote(username), off), timeout=timeout
                )
                if getattr(r, 'status_code', 200) >= 400:
                    last_reason = f"http_status_{r.status_code}"
                    raise requests.RequestException(last_reason)
                j = r.json()
                break
            except requests.Timeout:
                last_reason = 'list_timeout'
            except requests.RequestException:
                # Keep the HTTP status category when available; otherwise use
                # the stable request-error category.
                if not last_reason.startswith('http_status_'):
                    last_reason = 'list_request_error'
            except (ValueError, TypeError):
                last_reason = 'list_invalid_json'
            if retry + 1 < max_retries:
                time.sleep(LIST_RETRY_BASE_SECONDS * (retry + 1))
        else:
            raise ListFetchError(username, last_reason)
        if not isinstance(j, list) or not j:
            break
        out.extend(j)
        if len(j) < 200:
            break
    _atomic_json(cache, out)
    return out

def queue_path(name):
    return os.path.join(META, 'queue_%s.json' % name)

def build_queue(name, games):
    q = queue_path(name)
    existing = json.load(open(q)) if os.path.exists(q) else []
    have = {g['id'] for g in existing}
    for g in games:
        if g['id'] not in have:
            existing.append({'id': g['id'], 'done': False})
    _atomic_json(q, existing)
    return existing

def _fetch_one(args):
    fp, rid = args
    if os.path.exists(fp) and os.path.getsize(fp) > 0:
        return True, None
    last_reason = 'download_failed'
    for retry in range(4):
        try:
            r = requests.get(S3.format(rid), timeout=30)
            if r.status_code == 200 and len(r.content) > 0:
                # Never expose a partially downloaded replay to the decoder.
                # The temporary file is colocated with the destination so
                # os.replace remains atomic on Windows as well as POSIX.
                directory = os.path.dirname(fp) or "."
                fd, temp_path = tempfile.mkstemp(prefix='.download-', suffix='.tmp', dir=directory)
                try:
                    with os.fdopen(fd, 'wb') as handle:
                        handle.write(r.content)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temp_path, fp)
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
                return True, None
            last_reason = f'http_status_{r.status_code}'
        except requests.Timeout:
            last_reason = 'http_timeout'
        except requests.RequestException:
            last_reason = 'http_request_error'
        except OSError:
            last_reason = 'write_error'
        if retry < 3:
            time.sleep(2 + retry * 2)
    return False, last_reason

def download(name, budget, workers=16, *, refresh=False):
    """Download an existing queue; list refresh belongs to queue building."""
    if refresh:
        raise ValueError('refresh_requires_queue_builder')
    from concurrent.futures import ThreadPoolExecutor
    q = json.load(open(queue_path(name)))
    outdir = os.path.join(RAW, name)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    n_done = sum(1 for g in q if g['done'])
    todo = [g for g in q if not g['done']]
    batch = 200
    for i in range(0, len(todo), batch):
        if time.time() - t0 > budget:
            break
        chunk = todo[i:i + batch]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_fetch_one, [(os.path.join(outdir, g['id'] + '.gior'), g['id']) for g in chunk]))
        for g, result in zip(chunk, results):
            ok, reason = result
            g['attempts'] = int(g.get('attempts', 0)) + 1
            if ok:
                g['done'] = True
                g.pop('failure_reason', None)
                n_done += 1
            else:
                g['done'] = False
                g['failure_reason'] = reason or 'download_failed'
        _atomic_json(queue_path(name), q)
    _atomic_json(queue_path(name), q)
    total = len(q)
    print(f'[{name}] {n_done}/{total} 完成' + (' ✅ 全部下完' if n_done == total else f'（还剩 {total - n_done}）'))
    return n_done == total

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=float, default=420)
    ap.add_argument('--only', type=str, default=None, help='只跑指定数据集')
    args = ap.parse_args()
    names = [args.only] if args.only else sorted(
        f[6:-5] for f in os.listdir(META) if f.startswith('queue_'))
    for n in names:
        if not download(n, args.budget):
            break  # 时间预算用完，下轮继续

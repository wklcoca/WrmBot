#!/usr/bin/env python3
"""构建下载队列：按玩家+赛事日期精确筛选"""
import hashlib, json, os, sys, time, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 下载器 import ListFetchError, fetch_list, build_queue, META

def ts(y, m, d):
    return datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000

SEASONS = {
    'S30': ts(2023,11,11), 'S31': ts(2024,1,20), 'S32': ts(2024,3,30),
    'S33': ts(2024,6,8),   'S34': ts(2024,8,17), 'S35': ts(2024,10,26),
    'S36': ts(2025,1,4),   'S37': ts(2025,3,15), 'S38': ts(2025,5,24),
    'S39': ts(2025,8,2),   'S40': ts(2025,10,11),'S41': ts(2025,12,20),
    'S42': ts(2026,2,28),  'S43': ts(2026,5,9),  'S44': ts(2026,7,18),
}
WINDOW = 40 * 3600 * 1000  # 赛事开始后 40 小时内

OFFICIAL_REPLAY_FILE = os.path.join(META, 'official_championship_replays.json')
DISCOVERY_FILE = os.path.join(META, 'discovery_champions.json')
STATUS_FILE = os.path.join(META, 'champions_queue_status.json')
DETAIL_FILE = os.path.join(META, 'champions明细.json')
REFRESH_FAILURE_FILE = os.path.join(META, 'refresh_failures.json')
REFRESH_STATUS_FILE = os.path.join(META, 'refresh_status.json')

def in_season(g, s):
    return SEASONS[s] - 3600*1000 <= g['started'] <= SEASONS[s] + WINDOW


def _atomic_json(path, value):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(',', ':'))
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _load_json(path, default):
    try:
        with open(path, encoding='utf-8') as handle:
            value = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return default
    return value


def _failure_key(item):
    if not isinstance(item, dict):
        return None, None
    return item.get('source'), item.get('stage')


def _record_failure(failures, *, source, stage, reason, detail=''):
    """Merge one failure without losing failures from previous refresh runs."""
    existing = [item for item in failures if _failure_key(item) != (source, stage)]
    previous = next((item for item in failures if _failure_key(item) == (source, stage)), None)
    entry = {
        'source': source,
        'stage': stage,
        'reason': reason,
        'detail': detail,
        'attempts': int(previous.get('attempts', 0)) + 1 if previous else 1,
    }
    existing.append(entry)
    return sorted(existing, key=lambda item: (str(item.get('source')), str(item.get('stage'))))


def _clear_failure(failures, *, source, stage):
    return [item for item in failures if _failure_key(item) != (source, stage)]


def _write_refresh_status(status, *, source=None, completed=None, failed=None):
    payload = dict(status)
    if source is not None:
        payload['current_source'] = source
    if completed is not None:
        payload['completed_sources'] = sorted(set(completed))
    if failed is not None:
        payload['failed_sources'] = sorted(set(failed))
    _atomic_json(REFRESH_STATUS_FILE, payload)


def _official_ids():
    """Return exact replay IDs only when backed by an explicit evidence file."""
    if not os.path.isfile(OFFICIAL_REPLAY_FILE):
        return None
    try:
        payload = json.load(open(OFFICIAL_REPLAY_FILE, encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get('schema_version') != 1:
        return None
    payload = payload.get('events')
    if not isinstance(payload, dict):
        return None
    result = {}
    for event_id, item in payload.items():
        if not isinstance(event_id, str) or not isinstance(item, dict):
            return None
        excerpt = item.get('evidence_excerpt')
        evidence_hash = item.get('evidence_sha256')
        if (
            not isinstance(item.get('event_url'), str) or not item['event_url']
            or not isinstance(item.get('evidence_url'), str) or not item['evidence_url']
            or not isinstance(excerpt, str) or not excerpt
            or not isinstance(evidence_hash, str)
            or hashlib.sha256(excerpt.encode('utf-8')).hexdigest() != evidence_hash
        ):
            return None
        ids = item.get('replay_ids')
        if not isinstance(ids, list) or any(not isinstance(value, str) or not value for value in ids):
            return None
        result[event_id] = sorted(set(ids))
    return result

AJ = ['Average Joe', 'L_7d_gae90_30k_ema']

CHAMPIONS = {  # 玩家 -> 要抓的赛季
    'im srry..': ['S40'], 'Caxpjn': ['S32','S39'], 'Love in a Puff': ['S44'],
    'GoldenKela': ['S42'], 'steals leader3': ['S43'], 'so far away': ['S41'],
    'inuianguan': ['S35'], 'picnocels': ['S36'], 'Mithraaaa': ['S30','S37'],
    '5v5 player': ['S38'], 'Panda Rongrong': ['S33'],
    'zzd233': ['S36'], 'peacemaker 2': ['S31','S32','S33','S34','S35','S36','S37','S39','S40'],
    'Yhebzvan': ['S40'],
}

def main(
    *,
    refresh=False,
    list_timeout=20.0,
    list_retries=3,
):
    failures = _load_json(REFRESH_FAILURE_FILE, [])
    if not isinstance(failures, list):
        failures = []
    status = {
        'schema_version': 1,
        'status': 'running',
        'refresh': bool(refresh),
        'started_at_ms': int(time.time() * 1000),
        'completed_sources': [],
        'failed_sources': [],
    }
    completed_sources = []
    failed_sources = []
    _write_refresh_status(status)
    _atomic_json(REFRESH_FAILURE_FILE, failures)

    def fetch_source(source):
        nonlocal failures
        _write_refresh_status(status, source=source, completed=completed_sources, failed=failed_sources)
        try:
            games = fetch_list(
                source,
                refresh=refresh,
                timeout=list_timeout,
                max_retries=list_retries,
            )
        except KeyboardInterrupt:
            status['status'] = 'interrupted'
            _write_refresh_status(status, source=source, completed=completed_sources, failed=failed_sources)
            _atomic_json(REFRESH_FAILURE_FILE, failures)
            raise
        except Exception as exc:
            reason = getattr(exc, 'reason', 'list_fetch_failed')
            detail = type(exc).__name__
            failures = _record_failure(
                failures, source=source, stage='player_list', reason=reason, detail=detail
            )
            if source not in failed_sources:
                failed_sources.append(source)
            _atomic_json(REFRESH_FAILURE_FILE, failures)
            _write_refresh_status(status, source=source, completed=completed_sources, failed=failed_sources)
            print(f'  !! {source} list failed: {exc}')
            return None
        failures = _clear_failure(failures, source=source, stage='player_list')
        if source in failed_sources:
            failed_sources.remove(source)
        if source not in completed_sources:
            completed_sources.append(source)
        _atomic_json(REFRESH_FAILURE_FILE, failures)
        _write_refresh_status(status, source=source, completed=completed_sources, failed=failed_sources)
        return games

    # 1) AverageJoe 主教师集（两个账号全部 1v1）。失败的来源不参与
    # 本轮写入，避免一次离线刷新把已有队列重排或清空。
    aj_games, anti_aj = [], []
    aj_successes = 0
    try:
      for acc in AJ:
        account_games = fetch_source(acc)
        if account_games is None:
            continue
        aj_successes += 1
        for g in account_games:
            if g['type'] != '1v1':
                continue
            aj_games.append(g)
            winner = g['ranking'][0]['name'] if g['ranking'] else None
            if winner and winner not in AJ:
                anti_aj.append(g)
    except KeyboardInterrupt:
        status['status'] = 'interrupted'
        _write_refresh_status(status, completed=completed_sources, failed=failed_sources)
        _atomic_json(REFRESH_FAILURE_FILE, failures)
        raise
    if aj_successes:
        build_queue('averagejoe', aj_games)
        build_queue('antiaj_人类胜AJ', anti_aj)
    print(f'averagejoe: {len(aj_games)} 场 | 人类胜AJ: {len(anti_aj)} 场')

    # 2) 师傅 S40
    g40_source = fetch_source('im srry..')
    if g40_source is not None:
        g40 = [g for g in g40_source if in_season(g, 'S40')]
        build_queue('imsrry_S40', g40)
    else:
        g40 = None
    print(f'im srry.. S40: {len(g40 or [])} 场')

    # 3) 吐司 S30–S37 锦标赛
    mt_source = fetch_source('MeltedToast')
    if mt_source is not None:
        mt = [g for g in mt_source
              if any(in_season(g, s) for s in ['S30','S31','S32','S33','S34','S35','S36','S37'])]
        build_queue('meltedtoast_锦标赛', mt)
    else:
        mt = None
    print(f'MeltedToast S30-S37 锦标赛: {len(mt or [])} 场')

    # 4) 现役冠军锦标赛合集。日期窗口只建立发现池；没有官方精确
    # replay ID 证据时，绝不把发现结果写入教师队列。
    allch, detail = [], {}
    discovery_successes = 0
    try:
      for p, seasons in CHAMPIONS.items():
        source_games = fetch_source(p)
        if source_games is None:
            continue
        discovery_successes += 1
        games = [g for g in source_games if any(in_season(g, s) for s in seasons)]
        detail[p] = len(games)
        allch.extend(games)
        time.sleep(0.2)
    except KeyboardInterrupt:
        status['status'] = 'interrupted'
        _write_refresh_status(status, completed=completed_sources, failed=failed_sources)
        _atomic_json(REFRESH_FAILURE_FILE, failures)
        raise
    uniq = {g['id']: g for g in allch}
    previous_discovery = _load_json(DISCOVERY_FILE, None)
    if isinstance(previous_discovery, dict) and isinstance(previous_discovery.get('games'), list):
        # Discovery is a cumulative evidence pool.  A partial network refresh
        # may add newer results, but must not erase results from a player whose
        # API request failed in this run.
        for item in previous_discovery['games']:
            if isinstance(item, dict) and isinstance(item.get('id'), str):
                uniq.setdefault(item['id'], item)
    if discovery_successes:
        previous_detail = previous_discovery.get('detail', {}) if isinstance(previous_discovery, dict) else {}
        if not isinstance(previous_detail, dict):
            previous_detail = {}
        merged_discovery_detail = dict(previous_detail)
        merged_discovery_detail.update(detail)
        _atomic_json(DISCOVERY_FILE, {
            'schema_version': 1,
            'source': 'player_date_window_discovery_only',
            'games': sorted(uniq.values(), key=lambda item: str(item.get('id', ''))),
            'detail': merged_discovery_detail,
        })
    else:
        # A fully offline refresh must not erase a previously discovered pool.
        # The failure manifest and refresh status remain the authoritative
        # record that this run did not obtain new discovery data.
        # The union above already preserves the previous pool.
        pass
    _atomic_json(REFRESH_FAILURE_FILE, failures)
    official = _official_ids()
    if official is None:
        _atomic_json(STATUS_FILE, {
            'schema_version': 1,
            'status': 'missing_official_replay_ids',
            'discovery_count': len(uniq),
            'official_file': os.path.basename(OFFICIAL_REPLAY_FILE),
        })
        print('champions: missing_official_replay_ids（日期窗口仅写 discovery pool）')
        status['status'] = 'completed'
        status['finished_at_ms'] = int(time.time() * 1000)
        _write_refresh_status(status, completed=completed_sources, failed=failed_sources)
        return
    # With no successful player-list request, preserve the existing official
    # queue and per-player detail. The status/failure files still record that
    # this run could not refresh the source.
    if not discovery_successes:
        print('champions: all player lists failed; preserving existing official queue')
        status['status'] = 'completed'
        status['finished_at_ms'] = int(time.time() * 1000)
        _write_refresh_status(status, completed=completed_sources, failed=failed_sources)
        return
    official_ids = {replay_id for ids in official.values() for replay_id in ids}
    selected = [game for game in uniq.values() if game.get('id') in official_ids]
    build_queue('champions_锦标赛', selected)
    previous_detail = _load_json(DETAIL_FILE, {})
    if not isinstance(previous_detail, dict):
        previous_detail = {}
    merged_detail = dict(previous_detail)
    merged_detail.update(detail)
    _atomic_json(DETAIL_FILE, merged_detail)
    _atomic_json(STATUS_FILE, {
        'schema_version': 1,
        'status': 'official_ids_applied',
        'official_events': len(official),
        'official_replay_ids': len(official_ids),
        'matched_discovery_ids': len(selected),
    })
    print('champions 逐人:', detail)
    print(f'champions_锦标赛（官方 ID 命中）: {len(selected)} 场')
    status['status'] = 'completed'
    status['finished_at_ms'] = int(time.time() * 1000)
    _write_refresh_status(status, completed=completed_sources, failed=failed_sources)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--list-timeout', type=float, default=20.0)
    parser.add_argument('--list-retries', type=int, default=3)
    args = parser.parse_args()
    main(
        refresh=args.refresh,
        list_timeout=args.list_timeout,
        list_retries=args.list_retries,
    )

"""Settled turn results of one long-lived session stay bounded (RIG-16048)."""
import pytest

from gateway.session_results import admission_result, retain_result
from hermes_state import SessionDB
import hermes_state_runtime as rt

RESULT_GLOB = 'gateway.admission.result.v1.*'
TURNS = 1000
# Today a turn result of this fixture keeps its suffix messages (about 5.5 KB), so 1,000 turns
# store about 5.5 MB. The retained window keeps full transcripts for recent turns only.
RESULT_BYTES_BOUND = 1_000_000


def _turn_result(i, text):
    messages = [
        {'role': 'user', 'content': text, 'api_content': f'memory {i} ' + 'm' * 2000},
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': f'c{i}', 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': f'c{i}', 'content': f'tool {i} ' + 'o' * 3000},
        {'role': 'assistant', 'content': f'reply {i}'},
    ]
    return {'result': {'final_response': f'reply {i}', 'messages': messages}, 'usage': {'input_tokens': 10}}


def _settle_turns(db, count):
    """Run *count* settled turns on one session; return their admission ids in order."""
    db.create_session('long', source='api_server')
    epoch = rt.begin_runtime_epoch(db, instance_id='owner')
    ids = []
    for i in range(count):
        text = f'turn {i}'
        rt.admit_session_input(db, epoch=epoch, principal_id='api', session_id='long',
                               request_id=f'r{i}', payload={'text': text})
        row = rt.claim_session_input(db, epoch=epoch, session_id='long')
        retain_result(db, epoch=epoch, row=row, result=_turn_result(i, text))
        ids.append(row['admission_id'])
    return ids


def _result_bytes(db):
    with db._read_ctx() as conn:
        return conn.execute('SELECT COALESCE(SUM(LENGTH(value)), 0) FROM state_meta WHERE key GLOB ?',
                            (RESULT_GLOB,)).fetchone()[0]


def test_thousand_turns_keep_result_rows_bounded(tmp_path):
    with SessionDB(tmp_path / 'state.db') as db:
        _settle_turns(db, TURNS)
        # The startup/nightly maintenance entry point, as the gateway runs it.
        db.maybe_auto_prune_and_vacuum(retention_days=90, vacuum=False)
        size = _result_bytes(db)
        assert size < RESULT_BYTES_BOUND, f'result rows hold {size} bytes after {TURNS} turns'


def test_retained_results_still_serve_exact_retry(tmp_path):
    with SessionDB(tmp_path / 'state.db') as db:
        ids = _settle_turns(db, TURNS)
        db.maybe_auto_prune_and_vacuum(retention_days=90, vacuum=False)
        old = admission_result(db, ids[0])
        assert old['result']['final_response'] == 'reply 0'
        assert old['usage'] == {'input_tokens': 10}
        newest = admission_result(db, ids[-1])
        assert newest['result']['messages'][-1] == {'role': 'assistant', 'content': f'reply {TURNS - 1}'}

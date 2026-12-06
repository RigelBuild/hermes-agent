"""A settled result the trim pass already stripped is not read again (RIG-16115)."""
import json

import pytest

import hermes_state_runtime as rt
import hermes_state_terminal as terminal
from gateway.session_results import retain_result
from hermes_state import SessionDB
from hermes_state_mutation_retirement import RESULT_KEEP_TURNS, compact_settled_results

RESULT_GLOB = 'gateway.admission.result.v1.*'
STALE = 5  # settled turns beyond the newest RESULT_KEEP_TURNS
TURNS = RESULT_KEEP_TURNS + STALE


def _turn_result(i):
    messages = [
        {'role': 'user', 'content': f'turn {i}', 'api_content': f'memory {i}'},
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': f'c{i}', 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': f'c{i}', 'content': f'tool {i}'},
        {'role': 'assistant', 'content': f'reply {i}'},
    ]
    return {'result': {'final_response': f'reply {i}', 'messages': messages,
                       'last_reasoning': f'thought {i}'}, 'usage': {'input_tokens': 10}}


def _settle_turns(db, count):
    """Run *count* settled turns on one session; return their admission ids in order."""
    db.create_session('long', source='api_server')
    epoch = rt.begin_runtime_epoch(db, instance_id='owner')
    ids = []
    for i in range(count):
        rt.admit_session_input(db, epoch=epoch, principal_id='api', session_id='long',
                               request_id=f'r{i}', payload={'text': f'turn {i}'})
        row = rt.claim_session_input(db, epoch=epoch, session_id='long')
        retain_result(db, epoch=epoch, row=row, result=_turn_result(i))
        ids.append(row['admission_id'])
    return ids


def _run_pass(db):
    return db._execute_write(lambda conn: compact_settled_results(conn))


def _write_result(db, admission_id, value):
    db._execute_write(lambda conn: conn.execute(
        'UPDATE state_meta SET value=? WHERE key=?',
        (json.dumps(value, sort_keys=True), terminal.RESULT_PREFIX + admission_id)))


def _raw_results(db):
    with db._read_ctx() as conn:
        return dict(conn.execute('SELECT key, value FROM state_meta WHERE key GLOB ?', (RESULT_GLOB,)).fetchall())


@pytest.fixture
def decoded(monkeypatch):
    """Every result row the pass decodes in Python. Decoding a row reads its message bodies."""
    calls = []
    real = terminal.load_result

    def counting(text):
        calls.append(text)
        return real(text)

    monkeypatch.setattr(terminal, 'load_result', counting)
    return calls


def test_trimmed_rows_are_skipped_without_reading_bodies(tmp_path, decoded):
    with SessionDB(tmp_path / 'state.db') as db:
        _settle_turns(db, TURNS)
        assert _run_pass(db) == STALE
        trimmed = _raw_results(db)
        decoded.clear()
        # A second pass: every stale row is already in the stripped shape, so none is decoded.
        assert _run_pass(db) == 0
        assert decoded == []
        assert _raw_results(db) == trimmed


def test_first_pass_strips_exactly_the_stale_rows(tmp_path, decoded):
    with SessionDB(tmp_path / 'state.db') as db:
        ids = _settle_turns(db, TURNS)
        decoded.clear()
        assert _run_pass(db) == STALE
        assert len(decoded) == STALE  # only the stale rows are decoded
        raw = _raw_results(db)
        stale = raw[terminal.RESULT_PREFIX + ids[0]]
        assert '"messages":[]' in stale and 'thought' not in stale
        newest = raw[terminal.RESULT_PREFIX + ids[-1]]
        assert '"messages":[{' in newest and 'thought' in newest


def test_rows_outside_the_trimmed_shape_still_go_through_the_pass(tmp_path, decoded):
    with SessionDB(tmp_path / 'state.db') as db:
        ids = _settle_turns(db, TURNS)
        assert _run_pass(db) == STALE
        # Four stale rows get a transcript copy back, each in a shape the stripped form does not match.
        # ids[4] stays stripped and must not be decoded.
        _write_result(db, ids[0], {'result': {'final_response': 'reply 0',
                                              'messages': [{'role': 'user', 'content': 'x'}]}, 'usage': {}})
        _write_result(db, ids[1], {'result': {'final_response': 'reply 1', 'messages': [],
                                              'last_reasoning': 'x'}, 'usage': {}})
        _write_result(db, ids[2], {'result': {'final_response': 'reply 2', 'messages': [],
                                              'tools': None}, 'usage': {}})
        _write_result(db, ids[3], {'result': {'final_response': 'reply 3', 'messages': [],
                                              '_turn_user_row': {'role': 'user'}}, 'usage': {}})
        decoded.clear()
        assert _run_pass(db) == 4
        assert len(decoded) == 4
        raw = _raw_results(db)
        for i in range(4):
            value = raw[terminal.RESULT_PREFIX + ids[i]]
            assert '"messages":[]' in value and 'last_reasoning' not in value
            assert '"tools"' not in value and '_turn_user_row' not in value and '"usage"' in value

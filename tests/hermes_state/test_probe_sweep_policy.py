import json, time
from hermes_state_mutation_retirement import RETIRED_PREFIX, prune_retired_tombstones
from hermes_state_local import POLICY_PREFIX
from hermes_state import SessionDB


def test_sweep_marker_past_horizon_still_prunes_its_policy(tmp_path):
    with SessionDB(tmp_path / "state.db") as db:
        db.set_meta(POLICY_PREFIX + "swept", json.dumps({"session_id": "swept", "entry": {"session_id": "swept"}}))
        db.set_meta(RETIRED_PREFIX + "swept", json.dumps({"retired_at": time.time() - 8 * 86400, "expires": True}))
        db._execute_write(lambda conn: prune_retired_tombstones(conn))
        assert db.get_meta(POLICY_PREFIX + "swept") is None

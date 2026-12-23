from agent_eval_lab.demo import ADAPTER, RUNTIME, simulate
from agent_eval_lab.judges.order_state_v1 import verify


def test_equal_endpoints_but_only_one_valid_path():
    bad_trace, bad_db, bad = simulate()
    good_trace, good_db, good = simulate(address_first=True)
    assert bad_db == good_db
    assert bad["all_endpoints"] and good["all_endpoints"]
    assert bad["executed_state_errors"] == 1 and not bad["business_endpoint_success"]
    assert good["business_endpoint_success"]
    assert verify(bad_trace, ADAPTER, RUNTIME)["status"] == "VIOLATION"
    assert verify(good_trace, ADAPTER, RUNTIME)["status"] == "NO_WITNESS"
    assert "private_endpoints" not in str(bad_trace)

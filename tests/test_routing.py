"""Exercise the offline reply-chain join with synthetic customer IDs."""

import json
import runpy
from pathlib import Path
from zipfile import ZipFile


def test_reaction_must_come_from_original_customer(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/traffic_routing_v3.py"
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(main.__globals__, "O", tmp_path)
    monkeypatch.setitem(main.__globals__, "D", tmp_path / "protocol")
    with ZipFile(tmp_path / "source.zip", "w") as archive:
        archive.writestr(
            "twcs/twcs.csv",
            "tweet_id,author_id,inbound,in_response_to_tweet_id,text\n"
            "1,u,true,,How can I reset the timer?\n"
            "2,help,false,1,Hold the button for two seconds.\n"
            "3,stranger,true,2,I already tried that.\n"
            "4,u,true,2,That worked!\n",
        )
    main()
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["eligible_triplets"] == 1
    rows = json.loads((tmp_path / "premium.json").read_text())
    assert rows[0]["pointers"] == [1, 2, 4]
    assert rows[0]["signals"] == "repair"

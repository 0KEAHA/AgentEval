"""Offline full-corpus routing. Never sends raw input or opens a model client."""

import csv
import hashlib
import html
import io
import json
import re
import resource
import sqlite3
import time
import zipfile
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[1]
O = R / "artifacts/traffic-routing-v3"
D = O / "protocol"


def write(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")


def hashof(s):
    return hashlib.sha256(s.encode()).hexdigest()


def clean(s):
    s = html.unescape(s)
    for pat, repl in [
        (r"https?://\S+", "[url]"),
        (r"\S+@\S+\.\S+", "[email]"),
        (r"@[\w_]+", "[account]"),
        (r"\b\d[\d -]{5,}\d\b", "[number]"),
        (r"\^[A-Za-z]{2,4}\b", ""),
    ]:
        s = re.sub(pat, repl, s)
    return " ".join(s.split())


rules = {
    "repair": r"\b(that worked|it worked|worked perfectly|working now|fixed it|that fixed|problem solved|issue resolved|all sorted|back up and running)\b",
    "correction": r"\b(already tried|already did|as i said|not what i|my question|still (doesn.t|does not|not working)|keep telling|that didn.t work|didn.t answer|not answering)\b",
    "good": r"\b(very helpful|really helpful|great service|quick (response|reply)|thanks for (the|your) (help|reply|response)|answered my question)\b",
    "weak": r"\b(thanks?|thank you|still|why|again|but|how)\b|\?",
}
patterns = {k: re.compile(v, re.I) for k, v in rules.items()}


def band(s):
    return next((k for k, p in patterns.items() if p.search(s)), "other")


def normalized(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def main():
    D.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    z = O / "source.zip"
    freeze = {
        "source": "https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter",
        "archive_sha256": hashlib.file_digest(z.open("rb"), "sha256").hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rules": rules,
        "seed": "traffic-v3-1105",
        "premium": "4 per repair/correction/good, brand cap 2 across premium",
        "bulk": "disjoint 16 per each strong band, 32 weak, 16 other; brand cap 12 across bulk",
        "audit": "4 per residual pool strong/weak/other, 6 bulk random, 4 roots outside observed triples",
        "review": "Keep positive only for a specific accepted answer/action, negative for attributable content problem + subsequent user correction or repeat, recovery for actual intervention and observed same-goal progress. preserve alternatives. audit same standard. No cherry picking; assistant proxy review.",
    }
    f = D / "freeze.json"
    if f.exists():
        assert json.loads(f.read_text()) == freeze
    else:
        write(f, freeze)
    con = sqlite3.connect(O / "source.sqlite")
    if not con.execute("select count(*) from sqlite_master where name='ready'").fetchone()[0]:
        with con:
            con.execute("drop table if exists t")
            con.execute(
                "create table t(id integer primary key,actor text, inbound integer,parent integer,body text)"
            )
            with zipfile.ZipFile(z) as archive, archive.open("twcs/twcs.csv") as raw:
                rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf8"))
                con.executemany(
                    "insert into t values(?,?,?,?,?)",
                    (
                        (
                            int(r["tweet_id"]),
                            r["author_id"],
                            int(r["inbound"].lower() == "true"),
                            int(r["in_response_to_tweet_id"])
                            if r["in_response_to_tweet_id"]
                            else None,
                            r["text"],
                        )
                        for r in rows
                    ),
                )
            con.execute("create index idx_parent on t(parent)")
            con.execute("create table ready(x)")
    ingested = time.monotonic()
    query = """select t.id,t.actor,a.actor,a.id,u.id,t.body,a.body,u.body from t u join t a on a.id=u.parent join t on t.id=a.parent where u.inbound=1 and a.inbound=0 and t.inbound=1 and t.actor=u.actor and t.parent is null"""
    priority = ["repair", "correction", "good", "weak", "other"]
    best = {}
    triples = 0
    for rid, user, brand, ai, ui, q, a, u in con.execute(query):
        triples += 1
        c = band(u)
        key = (priority.index(c), ui)
        if rid not in best or key < best[rid][0]:
            best[rid] = (
                key,
                user,
                brand,
                ai,
                ui,
                hashof(
                    normalized(clean(q)) + "|" + normalized(clean(a)) + "|" + normalized(clean(u))
                ),
            )
    roots = set(best)
    counts = Counter()
    seen = set()
    pool = []
    for rid in sorted(best, key=lambda k: hashof("traffic-v3-1105" + str(k))):
        (tier, _), user, brand, ai, ui, sig = best[rid]
        if sig in seen:
            continue
        seen.add(sig)
        c = priority[tier]
        pool.append((rid, user, brand, ai, ui, c))
        counts[c] += 1
    used = set()
    users = set()

    def draw(budgets, cap):
        got = []
        bybrand = Counter()
        byband = Counter()
        for r in pool:
            rid, user, brand, _, _, c = r
            if (
                rid in used
                or user in users
                or bybrand[brand] >= cap
                or byband[c] >= budgets.get(c, 0)
            ):
                continue
            got.append(r)
            used.add(rid)
            users.add(user)
            bybrand[brand] += 1
            byband[c] += 1
        return got

    premium = draw(dict.fromkeys(priority[:3], 4), 2)
    bulk = draw(dict(zip(priority, [16, 16, 16, 32, 16])), 12)

    def auditband(r):
        return "strong" if r[-1] in priority[:3] else r[-1]

    leftover = [r for r in pool if r[0] not in used]
    audit = sorted(leftover, key=lambda r: hashof("audit" + str(r[0])))
    audits = sum(
        ([r for r in audit if auditband(r) == k][:4] for k in ["strong", "weak", "other"]), []
    )

    def utter(i):
        return clean(con.execute("select body from t where id=?", (i,)).fetchone()[0])

    def episode(r):
        rid, user, brand, ai, ui, c = r
        turns = [utter(i) for i in [rid, ai, ui]]
        parent = ui
        extra = []
        for actor in [brand, user, brand, user]:
            nxt = con.execute(
                "select id,body from t where parent=? and actor=? order by id limit 1",
                (parent, actor),
            ).fetchone()
            if not nxt:
                break
            parent, body = nxt
            extra.append(clean(body))
        return dict(
            id=str(rid), brand=brand, signals=c, pointers=[rid, ai, ui], window=turns, later=extra
        )

    for name, rs in [("premium", premium), ("bulk", bulk), ("reject-audit", audits)]:
        write(O / (name + ".json"), [episode(r) for r in rs])
    censored = [
        r[0]
        for r in con.execute("select id from t where inbound=1 and parent is null")
        if r[0] not in roots
    ]
    cs = sorted(censored, key=lambda r: hashof("censored" + str(r)))[:4]
    write(
        O / "censored-audit.json",
        [
            dict(
                id=r,
                q=utter(r),
                visible_replies=[
                    clean(x[0])
                    for x in con.execute(
                        "select body from t where parent=? and inbound=0 limit 2", (r,)
                    )
                ],
            )
            for r in cs
        ],
    )
    ba = sorted(bulk, key=lambda r: hashof("bulk-audit" + str(r[0])))[:6]
    write(O / "bulk-audit.json", [episode(r) for r in ba])
    stats = dict(
        tweets=con.execute("select count(*) from t").fetchone()[0],
        roots=len(censored) + len(roots),
        censored=len(censored),
        eligible_triplets=triples,
        eligible_roots=len(roots),
        distinct_windows=len(pool),
        bands=counts,
        premium=len(premium),
        bulk=len(bulk),
        remaining_by_band=Counter(auditband(r) for r in leftover),
        ingest_seconds=ingested - start,
        seconds=time.monotonic() - start,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write(O / "stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()

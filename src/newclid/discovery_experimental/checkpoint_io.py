"""Checkpoint, journal, and prefix-reuse I/O for discovery certification."""

import json
import sqlite3
import sys
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .compression import Rule, split


def file_digest(path):
    """Compute SHA-256 hex digest of a file."""
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_certification_checkpoint(source):
    """Load certified rules and coordinates from a completed certification directory."""
    checkpoint = source / "certified-candidates.jsonl"
    summary = json.loads((source / "certification-summary.json").read_text())
    if summary["checkpoint"] != checkpoint.name:
        raise ValueError("Certification summary does not match the checkpoint")
    certified = []
    previous = -1
    with checkpoint.open() as stream:
        for line in stream:
            row = json.loads(line)
            order = row["source_order"]
            if type(order) is not int or order <= previous:
                raise ValueError("Certification checkpoint is out of source order")
            previous = order
            name, premises, conclusions, *guards = row["rule"].split("|")
            if len(guards) > 1:
                raise ValueError("Invalid rule in certification checkpoint")
            rule = Rule(
                name,
                tuple(sys.intern(s) for s in split(premises)),
                tuple(sys.intern(s) for s in split(conclusions)),
                tuple(sys.intern(s) for s in split(next(iter(guards), ""))),
            )
            certified.append(
                (
                    order,
                    rule,
                    [(sys.intern(p), float(x), float(y)) for p, x, y in row["points"]],
                )
            )
    if len(certified) != summary["certified"]:
        raise ValueError(
            "Certification checkpoint rule count does not match the summary"
        )
    return certified, summary, checkpoint


def write_certification_checkpoint(
    output, certified, certification_summary, *, journaled=False
):
    """Atomically write certified-candidates.jsonl and certification-summary.json."""
    checkpoint = output / "certified-candidates.jsonl"
    with TemporaryDirectory(prefix=".certification-", dir=output) as scratch:
        staged = Path(scratch) / checkpoint.name
        with staged.open("w") as stream:
            for index, rule, points in certified:
                stream.write(
                    json.dumps(
                        {"source_order": index, "rule": rule.pipe(), "points": points}
                    )
                    + "\n"
                )
        staged.replace(checkpoint)
    with TemporaryDirectory(prefix=".certification-summary-", dir=output) as scratch:
        staged = Path(scratch) / "certification-summary.json"
        staged.write_text(json.dumps(certification_summary, indent=2) + "\n")
        staged.replace(output / staged.name)
    if journaled:
        (output / "certification-progress.sqlite3").unlink()
    return checkpoint


def reuse_certified_prefix(checkpoint, source, limit, rule_timeout, singular_timeout):
    """Validate and load a byte-identical certified candidate prefix."""
    certified, summary, _ = read_certification_checkpoint(checkpoint)
    count = summary["source"].get("candidates", 0)
    if (
        count < 1
        or set(summary["source"]) != {"candidates"}
        or (limit is not None and count > limit)
        or summary["rule_timeout"] != rule_timeout
        or summary["singular_timeout"] != singular_timeout
        or sum(summary["outcomes"].values()) != count
        or summary["outcomes"].get("certified", 0) != len(certified)
        or sum(summary["certified_backends"].values()) != len(certified)
        or (certified and certified[-1][0] >= count)
    ):
        raise ValueError("Incompatible certification checkpoint for candidate prefix")
    with Path(summary["input"]).open("rb") as old, source.open("rb") as new:
        for line_number in range(1, count + 1):
            prior_line = old.readline()
            if not prior_line or new.readline() != prior_line:
                raise ValueError(f"Candidate prefix differs at line {line_number}")
    return count, certified, summary


def journaled_certification(output, settings, schedule, rows):
    """Yield saved outcomes followed by new, transactionally recorded outcomes."""
    path = output / "certification-progress.sqlite3"
    with closing(sqlite3.connect(path)) as database:
        database.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        database.execute(
            "CREATE TABLE IF NOT EXISTS results (ordinal INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
        )
        stored = database.execute("SELECT value FROM config").fetchone()
        if stored is None:
            with database:
                database.execute(
                    "INSERT INTO config VALUES (?)", (json.dumps(settings),)
                )
        elif json.loads(stored[0]) != settings:
            raise ValueError(
                "Certification resume input or settings differ from the journal"
            )
        processed = set()
        for ordinal, payload in database.execute(
            "SELECT ordinal, payload FROM results"
        ):
            processed.add(ordinal)
            yield False, json.loads(payload)

        pending = (row for row in rows if row["_source_order"] not in processed)
        with closing(schedule(pending)) as jobs:
            try:
                for completed, (ordinal, result) in enumerate(jobs, 1):
                    database.execute(
                        "INSERT INTO results VALUES (?, ?)",
                        (ordinal, json.dumps(result)),
                    )
                    if completed % 128 == 0:
                        database.commit()
                    yield True, result
            finally:
                database.commit()

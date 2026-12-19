"""Local experiment service with immutable run identifiers."""

import json
import math
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Query, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

from .audit import audit
from .model import analyze
from .reference import measurements

RunId = Annotated[str, Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    series: str = "default"
    data: dict


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def lookup(conn, run_id):
    row = (
        conn.execute(text("SELECT * FROM runs WHERE run_id=:run"), {"run": run_id})
        .mappings()
        .first()
    )
    if row is None:
        return None
    return {
        "id": row["run_id"],
        "sequence": row["seq"],
        "series": row["series"],
        "created": row["created"],
        "data": json.loads(row["payload"]),
        "report": json.loads(row["report"]),
    }


def compare(prior, request):
    if prior["series"] != request.series or canonical(prior["data"]) != canonical(
        request.data
    ):
        raise HTTPException(409, "This identifier already names a different experiment")
    return prior


def evaluate(data):
    report = analyze(data)
    report["audit"] = audit(data, report)
    values = measurements(data, report)
    if not values or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite or empty measurements")
    return report, values


def create_app(filename):
    """Use a file database so each worker obtains an independent connection."""
    engine = create_engine(
        "sqlite:///" + str(filename), poolclass=NullPool, connect_args={"timeout": 15}
    )
    from importlib.resources import files

    sql = files(__package__).joinpath("schema.sql").read_text()

    @asynccontextmanager
    async def lifespan(app):
        with engine.connect() as conn:
            conn.connection.driver_connection.executescript(sql)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="Pairwise Reward Model Evaluation", version="0.2.0", lifespan=lifespan
    )

    @app.get("/runs/{run_id}")
    def fetch(run_id: RunId):
        with engine.connect() as conn:
            found = lookup(conn, run_id)
        if found is None:
            raise HTTPException(404, "Unknown experiment")
        return found

    @app.put("/runs/{run_id}")
    def submit(run_id: RunId, request: Submission, response: Response):
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", request.series):
            raise HTTPException(422, "Invalid series")
        with engine.connect() as conn:
            existing = lookup(conn, run_id)
        if existing:
            return compare(existing, request)
        try:
            payload = canonical(request.data)
            if len(payload) > 1_000_000:
                raise ValueError("Experiment exceeds local input budget")
            report, values = evaluate(request.data)
            row = {
                "run": run_id,
                "series": request.series,
                "created": datetime.now(UTC).isoformat(),
                "payload": payload,
                "report": canonical(report),
            }
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            with engine.begin() as conn:
                conn.execute(text("PRAGMA foreign_keys=ON"))
                conn.execute(
                    text(
                        "INSERT INTO runs (run_id,series,created,payload,report) VALUES (:run,:series,:created,:payload,:report)"
                    ),
                    row,
                )
                conn.execute(
                    text(
                        "INSERT INTO metrics(run_id,name,value) VALUES (:run,:name,:value)"
                    ),
                    [
                        {"run": run_id, "name": k, "value": float(v)}
                        for k, v in values.items()
                    ],
                )
                saved = lookup(conn, run_id)
        except IntegrityError:
            # Another writer can win between the read and the insert.
            with engine.connect() as conn:
                winner = lookup(conn, run_id)
            if winner:
                return compare(winner, request)
            raise
        response.status_code = 201
        return saved

    @app.get("/series/{series}/metrics")
    def history(
        series: str, after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)
    ):
        # Filter after the window calculation to retain the previous observation.
        sql = text("""SELECT * FROM changes WHERE series=:series AND seq>:after
            AND seq IN (SELECT seq FROM runs WHERE series=:series AND seq>:after ORDER BY seq LIMIT :n)
            ORDER BY seq,name""")
        with engine.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    sql, {"series": series, "after": after, "n": limit}
                ).mappings()
            ]

    @app.get("/runs/{run_id}/measurements", response_class=PlainTextResponse)
    def export(run_id: RunId):
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT name,value FROM metrics WHERE run_id=:run ORDER BY name"),
                {"run": run_id},
            ).all()
        if not rows:
            raise HTTPException(404, "No measurements")
        return "".join(f"{name}\t{value:.17g}\n" for name, value in rows)

    return app


def local():
    return create_app("experiments.sqlite3")

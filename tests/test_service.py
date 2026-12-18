import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from preferencefit.service import create_app


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(tmp_path / "test.sqlite")) as c:
        yield c


def submission():
    data = json.loads(Path("examples/input.json").read_text())
    return {"series": "s", "data": data}


def test_replay_and_collision(client):
    body = submission()
    first = client.put("/runs/one", json=body)
    assert first.status_code == 201
    second = client.put("/runs/one", json=body)
    assert second.status_code == 200 and first.json() == second.json()
    assert client.put("/runs/one", json=body | {"series": "other"}).status_code == 409
    assert client.get("/runs/one").json() == first.json()
    assert client.get("/runs/one/measurements").text.strip()


def test_pagination_preserves_predecessor(client):
    for name in ["a", "b", "c"]:
        assert client.put("/runs/" + name, json=submission()).status_code == 201
    page = client.get("/series/s/metrics?after=1&limit=1").json()
    assert page and all(r["run_id"] == "b" and r["difference"] == 0 for r in page)


def test_concurrent_retry(client):
    with ThreadPoolExecutor(max_workers=3) as pool:
        calls = list(
            pool.map(lambda _: client.put("/runs/race", json=submission()), range(3))
        )
    assert sorted(c.status_code for c in calls) == [200, 200, 201]
    assert len({c.json()["sequence"] for c in calls}) == 1


def test_invalid_payload(client):
    assert client.put("/runs/bad", json={"data": {}}).status_code == 422
    assert client.get("/runs/bad").status_code == 404
    assert client.get("/series/s/metrics").json() == []

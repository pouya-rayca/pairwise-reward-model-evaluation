# Running a local experiment series

Use the repository root as the working directory. Install the service dependencies once per environment.

```sh
python -m pip install -e '.[service,test]'
python -m uvicorn preferencefit.service:local --factory --host 127.0.0.1 --port 8000
```

In a second terminal, submit the [sample manifest](../examples/batch.jsonl) twice. The manifest contains the entire JSON input, so it remains self-contained when moved.

```sh
go run ./cmd/batch -workers 1 < examples/batch.jsonl
go run ./cmd/batch -workers 1 < examples/batch.jsonl
curl -fsS http://127.0.0.1:8000/runs/preference-fit-01/measurements
curl -fsS 'http://127.0.0.1:8000/series/demo/metrics?after=0&limit=10'
```

The first receipt has status 201 on a fresh database. The second has status 200 and the same sequence. Visit the [local API explorer](http://127.0.0.1:8000/docs) while the service is running.

## Protocol

| Operation | Purpose | Important detail |
| --- | --- | --- |
| PUT /runs/{id} | Evaluate or replay | Send an object containing `data` and an optional `series` |
| GET /runs/{id} | Recover input and output | Includes the stored report and insertion sequence |
| GET /runs/{id}/measurements | Export measurements | Tab-separated names and values sorted by name |
| GET /series/{series}/metrics | Compare runs | Advance `after` to the last sequence received. Limit counts runs, not scalar rows |

## Recovery

| Symptom | Action |
| --- | --- |
| 409 on retry | Retrieve the stored run. Verify its series and payload. Give a changed experiment a new ID |
| 422 before storage | Check field types, required arrays and the input constraints in the methods note |
| Timeout after submission | Fetch the ID before retrying. The server may have committed after the connection closed |
| Database contention | Reduce worker count. Avoid running multiple write-heavy processes against one file |
| Missing predecessor | Check the series and measurement name. The first occurrence has a null previous value |

The client accepts up to 1,000 manifest entries and at most 16 concurrent workers. It buffers receipts to preserve input order. It exits with code 2 for an invalid manifest and 1 for request failures. It does not silently resubmit a failed task.

## Storage

The database is `experiments.sqlite3` in the server working directory. Run each project from its own directory. Keep inputs local and exclude database files from version control. For a live backup, use SQLite’s backup facility instead of copying a single file while write-ahead logging is active.

```sh
sqlite3 experiments.sqlite3 ".backup 'snapshot.sqlite3'"
sqlite3 snapshot.sqlite3 'PRAGMA integrity_check'
sqlite3 snapshot.sqlite3 'SELECT series, name, count(*) FROM changes GROUP BY series, name'
```

The integrity check covers database structure. Replay the input through the CLI separately to investigate changes in scientific behavior.

PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    seq INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    series TEXT NOT NULL,
    created TEXT NOT NULL,
    payload TEXT NOT NULL CHECK (json_valid(payload)),
    report TEXT NOT NULL CHECK (json_valid(report))
);
CREATE INDEX IF NOT EXISTS history ON runs(series,seq);
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT REFERENCES runs(run_id) NOT NULL,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (run_id,name)
) WITHOUT ROWID;

CREATE VIEW IF NOT EXISTS changes AS
WITH history AS (
    SELECT r.seq,r.series,r.run_id,m.name,m.value,
           lag(value) OVER (PARTITION BY r.series,m.name ORDER BY r.seq) AS previous
    FROM runs AS r JOIN metrics AS m USING (run_id)
)
SELECT *, value-previous AS difference FROM history;

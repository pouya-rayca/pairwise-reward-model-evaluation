# Execution and persistence

A run represents a single immutable input and its derived report. The research layer takes ordinary Python objects. Neither the database nor the web server is required to invoke the estimator.

```mermaid
flowchart TD
    F[JSON input] --> CLI[Python CLI]
    G[Go batch workers] --> H[FastAPI request]
    H --> I{Existing ID?}
    I -->|Yes| J[Compare original input and series]
    I -->|No| M["Difference features"]
    CLI --> M
    M --> N["Regularized likelihood"]
    N --> O["Unseen prompt predictions"]
    O --> P[Report and measurements]
    P --> Q[Atomic SQLite transaction]
    Q --> R[Series history with SQL LAG]
    P --> T[Tabular export]
    T --> U[Rust check]
    T --> V[Java comparison]
    U --> V
```

## Write path

1. The endpoint validates a run ID and series label. Lookup uses a bound SQL parameter.
2. An existing row returns immediately when the canonical JSON and series match. Sorting object keys does not reorder arrays. Numeric encodings such as 1 and 1.0 remain distinct.
3. For an unseen ID, the service computes the report before acquiring a write lock. The analysis can run twice during a race.
4. A uniqueness constraint chooses the committed winner. Inserting the report and its measurements in one transaction prevents readers from observing a partial run. A losing writer reloads the winner and applies the same comparison.
5. The client recognizes success only if the receipt identifies the submitted run and a positive sequence number.

```mermaid
sequenceDiagram
    participant A as Worker A
    participant B as Worker B
    participant S as SQLite
    A->>S: Read ID
    B->>S: Read ID
    A->>S: Commit run and metrics
    S-->>A: Created
    B->>S: Insert same ID
    S-->>B: Unique constraint
    B->>S: Read committed winner
    S-->>B: Compare payload and series
```

## Read path

The [schema](../preferencefit/schema.sql) stores the full request and report together. Scalar measurements live under a composite key. The window function partitions by series and metric, then orders by insertion sequence. The service applies its cursor after computing predecessors. Filtering before the window would lose the comparison on the first row of each page.

A sequence orders commits across the entire database. Worker completion can differ from manifest order. The Go client preserves input order in its receipts. Submit serially when a series has a meaningful order.

## Boundaries

This is a local service for trusted experiments. It has no authentication or tenant separation. Keep the listener on loopback. Computation happens in the server process, and SQLite serializes writes. A large numerical job can exhaust memory before persistence. A retry can recover a stored result after a disconnected client, but cannot resume an interrupted model fit.

Use a new ID and a new series after changing the implementation or measurement definition. An existing ID returns its historical report even if the Python code has changed.

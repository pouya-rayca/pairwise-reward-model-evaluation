# Independent calculation and regression checks

Recalculate cross entropy with the softplus identity and Brier loss with a stable logistic function. The logit is formed from the published raw-coordinate weights. A split vote is a fractional observation with target one half.

## Data exchanged between implementations

The [Python projection](../preferencefit/reference.py) exports one tab-separated row per observation. There is no header. The ordered fields are `logit`, `label`. Rows must contain exactly 2 finite numbers. The reference and Rust reports each contain one metric name and one number per line.

```mermaid
flowchart LR
    A[Original JSON] --> B[Python analysis]
    B --> C[Reference values]
    B --> D[Projected observations]
    D --> E[Rust calculation]
    C --> F[Java comparator]
    E --> F
    F --> G{Within tolerance?}
    G -->|No| H[Report all differences]
    G -->|Yes| I[Success]
```

The two paths share the input projection. A bug upstream of the projection can survive this comparison. Use the independent [study](experiment.md) and targeted [regression cases](../tests) alongside the numerical check.

## Run locally

Install Go 1.22 or later, Rust 1.75 or later, a system linker and Java 21. From an activated Python environment with the test and service extras installed, run the following.

```sh
bash scripts/check.sh
python scripts/integration.py
```

The shell script compiles into a temporary directory, runs Rust tests, compares numerical reports, exercises the Java verifier and tests the Go client. Pass a different JSON path as its first argument. The integration script binds an ephemeral loopback port and verifies that the installed service accepts a real batch and its retry.

## Reading a discrepancy

The comparator aligns names, then accepts an absolute difference up to 10⁻⁹ plus 10⁻⁷ times the absolute reference value. The absolute term protects comparisons around zero. Extra, missing, repeated and non-finite fields fail independently of tolerance.

To keep the intermediates for investigation, run these steps from the project root.

```sh
python -m preferencefit.reference examples/input.json inspection
rustc --edition 2021 native/check.rs -o inspection/check
inspection/check < inspection/rows.tsv > inspection/rust.tsv
java native/Compare.java inspection/python.tsv inspection/rust.tsv
```

Check units, field order, row count and normalization before modifying a tolerance. For integer-valued quantities beyond the exact range of binary64, inspect original JSON values directly. Remove temporary reports before committing if they contain private data.

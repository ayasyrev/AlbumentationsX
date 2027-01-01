# AlbumentationsX #1321 · inclusive horizontal box thresholds

## Comparison with main after integration

[Current results](merged/README.md) · [162 entries](merged/cells.csv) · [3,260 raw blocks](merged/blocks.csv)

The `--merged` option compares upstream `b9d5c5d9b1fd8ed0c521f5606f6b3eae2c0ea181` with the merged PR head `9382151cba33c97b7ef49156a29af5883e7cf5fe`. The following commands use the same [inputs](measurements.md), Python 3.11 and [pinned CPU dependencies](environment.txt) as the earlier measurements. Use a full clone of the fork and change CPU 3 if needed. The first command verifies the original and merged data offline. The second runs the 141 main cases and 20 extra controls against the current base.

```bash
uv run --no-project --python 3.11 benchmark.py verify --merged
uv run --no-project --python 3.11 benchmark.py run --merged --cpu 3 --output rerun
```

## Original measurements before integration

[Read the results and input recipes](measurements.md) · [Summary CSV](cells.csv) · [Raw times in nanoseconds](blocks.csv)

## Verify the reported numbers offline

From this folder, run the following command with Python 3.11. The verifier uses only the standard library. With Python installed, `python3.11 benchmark.py verify` works without uv or Git.

```bash
uv run --no-project --python 3.11 benchmark.py verify
```

It checks the original 7,960 blocks of 100 calls, alternating order, sample counts, medians, speedups, paired ratios, decisions and all 394 summary entries. The 30 comparisons with different outputs deliberately omit speedups and ratios. One direct area check on the three rounded-deficit boxes took 14.868 → 34.507 µs. The filter kept all three boxes before the change and only the third afterwards.

## Run the benchmark

Use a full Git clone containing the three code revisions and the evidence branch. A clone of the fork with all branches works. A ZIP contains the evidence files alone. For a ZIP, add `--repo /path/to/full/clone` to the run command. The driver reads the Git objects without switching branches or editing the checkout.

| Code snapshot | Git commit |
|---|---|
| A · branch base | `14a29e9dc1f02923bbb7620baffaff18165d89db` |
| REF · parent of the final refactor | `53ef701d5e50504fd3936fc79502da3a42c14c7d` |
| B · PR head | `56321f3e1af98f9c4f09017e6562cfd0459c081e` |

The run targets Linux x86-64 with Git, uv, Python 3.11 and the CPU wheels in [environment.txt](environment.txt). The recorded Python version was 3.11.15. Use an idle physical core and leave its sibling free. Change `3` to a CPU allowed by your affinity mask. Choose a new output directory each time. The first run needs package access or a populated uv cache.

```bash
uv run --no-project --python 3.11 benchmark.py run --cpu 3 --output rerun
```

For a shorter check, use one of the following commands.

```bash
uv run --no-project --python 3.11 benchmark.py run --cpu 3 --check-only --output checks
uv run --no-project --python 3.11 benchmark.py run --cpu 3 --case rounded-deficit/direct/area --output area
```

The [driver](benchmark.py) builds all three wheels in a temporary directory. It installs dependencies separately from the AX builds, verifies source identity and import locations, and runs the [same inputs and correctness checks](cases.py) in one process with one compute thread. Inputs, expected survivors, paths and output ownership are checked outside the timed region. Each measured call creates fresh outputs. The selector comparison times only row selection on captured masks.

The driver writes `run.json` with dependency versions, temporary import paths and CPU settings. It writes `blocks.csv` and `cells.csv` in the new directory and recomputes the latter from the raw blocks. With `--check-only` the two CSV files contain headers only. An ordinary rerun repeats whichever matched cases now exceed a paired ratio of 1.05. Its repeat count and timings can differ from the archived values. The archived results used separate workers for different comparison groups. The portable command reuses one worker across groups and preserves the same-process pairing within each case.

## Read the files

Join the two CSV files on `stage`, `phase` and `case`. Within a block pair, `A` means the reference for that stage and `B` means the PR. `order` records which ran first. Each `ns` value covers `count` calls. Divide by `count × 1000` for microseconds per call.

| Stage | Reference | Scope | Initial | Repeats |
|---|---|---|---:|---:|
| `B3` | A | Main matrix, including 30 changed-output comparisons | 141 | 0 |
| `controls` | A | Additional grids and crop controls | 20 | 1 |
| `incremental` | REF | Main matrix, extra grids, crops, frame and native controls | 227 | 1 |
| `diagnostic` | REF | Selection alone | 2 | 2 |

For every matched row, `speedup` divides the two medians. `paired_ratio` takes the median of the within-pair candidate/reference time ratios. The latter determines the 5% repeat threshold. Each initial measurement uses 20 warmups per side and ten alternating pairs of 100 calls per side. A repeat uses 20 fresh pairs after warming up again. Matching outputs are checked before timing. The branch base and candidate have independent expected IDs for the 30 changed-output cases.

The pinned profile reproduces the original comparison. Earlier exploratory implementations and the allocation example in the results are separate from this timing matrix.

## Portable command check

[399 entries](replication/cells.csv) · [8,160 raw blocks](replication/blocks.csv)

The original command ran on the same machine, CPU 3, with the same revisions and package versions. It checked the same 390 inputs, then repeated nine comparisons. This run tests the portable script. The [original tables](measurements.md) keep their original values.

- Against the branch base, every matched call stayed below the 5% threshold. The three-box rounded-deficit area case again changed from three survivors to one and took 14.866 → 34.915 µs. The additional direct COCO crop control measured +1.95%.
- Against the parent, YOLO height measured +0.87% directly. One YOLO Compose comparison with all minima measured +5.52% and then +4.46%. No Compose slowdown remained above 5% on repeat.
- Of the six flagged direct comparisons against the parent, two exceeded 5% again. With input clipping only, COCO width measured +6.41% and then +5.44% (6.070 → 6.328 µs). The mixed 128-box grid on 512×512 measured +5.29% and then +5.73% (18.458 → 19.473 µs). Compose changes were +0.56% and +0.70%. Compared with the branch base, these direct calls took 43.47% and 3.36% less time, respectively.
- These are partial selections. The COCO call keeps one of two rows and the grid keeps 85 of 128. The shared selector checks ownership, mask dimensions and memory layout to avoid copying full strided inputs. The two separate selector probes again took about 0.10–0.11 µs longer. They do not isolate the entire cost of either full call. The size of the direct differences varied between runs.

To verify this second set independently, run the following from the evidence directory.

```bash
uv run --no-project --python 3.11 python -B -c 'from benchmark import HERE, verify; verify(HERE / "replication", original=False)'
```

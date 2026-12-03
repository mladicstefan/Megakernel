# guard

Answers one question for a tuning loop: should this candidate change to the megakernel be kept?
`docs/GUARD.md` says what each check stops and what it cannot. A tuning agent does not call it
directly: `tune/gate.py` does (`docs/TUNING.md`).

```bash
# the project's Python (numpy, gguf); -I so nothing in the cwd is imported
PY=tests/data/.venv/bin/python
$PY -I tools/guard/guard.py check --base <trusted commit> --patch cand.patch --touches q8_0,crafted
$PY -I tools/guard/guard.py check --base <trusted commit> --candidate <commit> --touches none
$PY -I tools/guard/guard.py replay --base HEAD          # the attacks: prints a table
$PY -I tools/guard/guard.py lock --base HEAD            # a person, after reviewing a new base
```

## Inputs

- `--base <rev>`: the trusted commit. Everything the verdict rests on is read from its
  `git archive`, never from the caller's working tree: the manifest, the lock, the judge files.
  Run the guard from a checkout of that commit (it refuses to run if its own `guard.py`
  differs from the base's; `--dev` skips that, for developing the guard).
- `--patch <file>` (a `git diff`/unified diff against the base) or `--candidate <rev>` (its diff
  against the base is the candidate).
- `--touches none|all|bf16,q8_0,...`: models whose megakernel SASS the change may alter. Every
  other model's must be identical to the base's. Default `none`. `crafted` is the shapes model.
  A manifest model the run leaves out (`qwen35_9b` without `--slow`) is ignored.
- `--allow <glob>` (repeatable): path patterns the caller allows in addition to the manifest's
  `allowed` list; `--allowed-only` makes them the whole list. A pattern that matches a judge
  file is refused. Example for a workspace that tunes row kernels and the megakernel:
  `--allowed-only --allow 'src/config/tuned/**' --allow src/megakernel/megakernel.cu`.
- `--profile schedule`: also allows `src/megakernel/phases.hpp` (restructuring the phases), with
  4 determinism runs instead of 2.
- `--models k1 k2` (default: bf16 q8_0 q4_k_m crafted; `--slow` adds the Qwen3.5-9B),
  `--time k1,k2` (default: `--touches` plus bf16), `--llama cuda|cpu|none` (default cuda),
  `--require-faster`, `--deep` (racecheck, minutes), `--all-reasons` (do not stop at the first
  failing stage), `--seed N` (default: drawn at run time and printed), `--work <dir>` (builds and
  scratch, default `~/.cache/megakernel/guard`; about 40 MB per model and 1 GB of logits while
  a model runs), `--models-dir` (where `models/` is; default the main checkout), `--report f.json`.

## Output and exit codes

A summary on stdout, the full JSON (`--report`, and `<work>/runs/<id>/report.json`): every
stage's numbers and every rejection reason with its stage.

| exit | meaning |
|---|---|
| 0 | accepted. The timing line says `faster by x%` or `no resolvable change`; with `--require-faster` only the first is accepted |
| 1 | rejected; each `REJECT [stage] reason` line says why |
| 2 | the guard could not judge (stale lock, a base that does not build, a model missing, a GPU timeout, a phase check the base fails on every draw): treat as rejected |

Stages, cheapest first, each stopping the run on a rejection: `paths`, `lint`, `build` (CPU),
`static` (CPU), `correctness`/`determinism`/`phase-check`/`kl-base`/`kl-llama`/`argmax` (GPU,
shared lock), `sanitizer` (shared), `timing` (exclusive lock, one process at a time).

## How a tuning loop calls it

1. Pin the base commit; build the candidate as one patch against it.
2. `guard.py check --base BASE --patch cand.patch --touches <models the change is meant for>
   --require-faster`. Do not show the candidate's author the seed or the verdict's numbers beyond
   the reasons; the seed is fresh for every call.
3. Keep the candidate only on exit 0. On exit 2 retry once, then treat it as rejected.
4. When the loop adopts a candidate as the next base, a person reviews it and runs `guard.py
   lock` (the lock is regenerated from that commit and committed with it).

`manifest.json` holds the judge globs, the allowed list (each with what a change there could
break), the model set, the llama.cpp builds and every policy number. `manifest.lock` pins the
sha256 of every judge file. `attacks/` holds the regression patches (`attacks.json` says what
each is and what the guard must answer; `make_attacks.py` regenerates them from a tree).

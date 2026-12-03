#!/usr/bin/python3 -I
"""The tuning workspace's entry command (docs/TUNING.md): is this candidate faster, and right?

  tune/gate.py <candidate.patch> --model <key> [--touches k1,k2] --note "<hypothesis>" [--promote]
  tune/gate.py --replay [NAME ...]    tools/guard/attacks/ through this command; all must be rejected

A candidate is one patch against HEAD, judged from git archives by tools/guard/guard.py on every
model of its manifest, the Qwen3.5-9B included. This command adds what a tuning loop needs on top:
the candidate must be faster on --model (no resolvable change is a rejection); an ncu profile of
the candidate (a diagnostic, never a gate); one row in the ledger, accepted or not; llama.cpp's
speed printed as the bar; and with --promote, the 10,000-step watchdog, the row kernels' one-hot
oracle and a commit of the patch on HEAD.
Settings: TUNE_SCRATCH (the guard's trees, builds and runs; default ~/.cache/megakernel/tune),
TUNE_LLAMA (cuda, the default, or cpu: the llama.cpp build the KL check measures against),
TUNE_LEDGER (default tune/ledger.tsv). Exit 0 accepted, 1 rejected, 2 could not judge.
"""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = "/tmp/megakernel-gpu.lock"
COLUMNS = ["when", "base", "patch", "model", "touches", "note", "verdict", "stage", "reason",
           "base_ms", "cand_ms", "ratio", "interval", "cand_tokens_s", "llama_tokens_s",
           "kl_llama_base", "kl_llama_cand", "registers", "sass", "shared_bytes", "blocks_per_sm",
           "dram_pct", "top_stall_lines", "gpu_s", "wall_s", "run", "promoted"]


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, check=True).stdout.strip()


REPO = Path(git("rev-parse", "--show-toplevel"))
MAIN = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent  # models/, the venv
PY = next(p for p in (REPO / "tests/data/.venv/bin/python", MAIN / "tests/data/.venv/bin/python") if p.exists())


def say(*a):
    print(*a, flush=True)


def stream(cmd, **kw):
    """Runs cmd with its stderr passed through; returns (exit code, stdout, last stderr line)."""
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    last = ""
    for line in p.stderr:
        sys.stderr.write(line)
        last = line.strip() or last
    out = p.stdout.read()
    return p.wait(), out, last


def profile(work: Path, run: str, key: str, out: Path) -> dict:
    """ncu on the candidate's megakernel, one launch (position 10), exclusive lock: the ledger's
    diagnostics (ncu-megakernel skill). Any failure is "no profile", never a rejection."""
    fw = work / "build" / f"cand-{run}" / key / "forward"
    toks = work / "runs" / run / "logits" / key / "tokens.txt"
    rep = out / "profile"
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["flock", LOCK, "ncu", "--section", "SpeedOfLight", "--section", "LaunchStats", "--section",
           "Occupancy", "--section", "WarpStateStats", "--section", "SourceCounters", "--import-source",
           "yes", "--source-folders", work / "trees" / f"cand-{run}" / "src", "--kernel-name",
           "regex:megakernel", "--launch-skip", "10", "--launch-count", "1", "-o", rep, "-f",
           fw, "--megakernel", "--generate", "8", toks]
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=600)
        if p.returncode or not rep.with_suffix(".ncu-repz").exists():
            err = re.findall(r"ERR_\w+|==ERROR== .*", p.stdout + p.stderr)
            return {"error": (err or [(p.stdout + p.stderr).strip()[-120:]])[0]}
        raw = subprocess.run(["ncu", "--import", f"{rep}.ncu-repz", "--page", "raw", "--csv", "--print-units", "base"],
                             capture_output=True, text=True, check=True).stdout
        names, _, values = list(csv.reader(raw.splitlines()))[:3]
        m = dict(zip(names, values))
        num = lambda k: float(m[k].replace(",", ""))
        src = out / "lines.csv"
        with open(src, "w") as f:
            subprocess.run(["ncu", "--import", f"{rep}.ncu-repz", "--page", "source", "--print-source",
                            "cuda,sass", "--csv"], stdout=f, check=True)
        top = subprocess.run([sys.executable, "-I", REPO / ".claude/skills/ncu-megakernel/scripts/ncu_top.py",
                              src, "3"], capture_output=True, text=True, check=True).stdout
        src.unlink()
        lines = re.findall(r"^\s*([\d.]+)%\s+(\S+:\d+)", top, re.M)
        return {"registers": int(num("launch__registers_per_thread")),
                "shared_bytes": int(num("launch__shared_mem_per_block_static") + num("launch__shared_mem_per_block_dynamic")),
                "blocks_per_sm": num("launch__grid_size") / num("device__attribute_multiprocessor_count"),
                "dram_pct": num("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
                "top": ", ".join(f"{loc} {share}%" for share, loc in lines)}
    except (subprocess.SubprocessError, OSError, KeyError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {str(e)[:120]}"}


def judge(args) -> int:
    t0 = time.time()
    base = git("rev-parse", "HEAD")
    # the path is the last field: git() strips the first line's leading status column
    dirty = [l for l in git("status", "--porcelain", "--untracked-files=no").splitlines() if l.split()[-1] != "tune/ledger.tsv"]
    if dirty:
        say(f"gate: the checkout has uncommitted changes ({dirty[0].strip()}, ...): a candidate is a patch against a clean HEAD")
        return 2
    manifest = json.loads(git("show", f"{base}:tools/guard/manifest.json"))
    real = {m["key"]: m for m in manifest["models"] if "craft" not in m}
    if args.model not in real:
        say(f"gate: --model is one of {', '.join(real)}")
        return 2
    touches = args.touches or args.model
    keys = list(real) if touches == "all" else [] if touches == "none" else touches.split(",")
    timed = sorted({args.model, *(k for k in keys if k in real)})
    patch = Path(args.patch).resolve()
    psha = hashlib.sha256(patch.read_bytes()).hexdigest()[:12]
    work = Path(os.environ.get("TUNE_SCRATCH") or Path.home() / ".cache/megakernel/tune")
    rdir = work / "gate" / f"{time.strftime('%Y%m%d-%H%M%S')}-{psha}"
    rdir.mkdir(parents=True)
    llama = os.environ.get("TUNE_LLAMA", "cuda")
    say(f"gate: base {base[:12]}, patch {patch.name} (sha256 {psha}), model {args.model}, touches {touches}, "
        f"timed {','.join(timed)}, llama.cpp {llama}, scratch {work}")
    # Every model of the manifest (--slow: the 9B too); --keep so the candidate can be profiled.
    code, out, last = stream([PY, "-I", REPO / "tools/guard/guard.py", "check", "--base", base, "--patch", patch,
                              "--touches", touches, "--time", ",".join(timed), "--slow", "--llama", llama,
                              "--work", work, "--report", rdir / "report.json", "--keep"])
    out = re.sub(r"^(ACCEPT|REJECT)$", r"guard: \1", out.rstrip(), flags=re.M)  # not the gate's verdict
    say(out)
    d = json.loads((rdir / "report.json").read_text()) if (rdir / "report.json").exists() else None
    reasons = [(r["stage"], r["text"]) for r in d["reasons"]] if d else [("guard", f"could not judge: {last}")]
    t = (d or {}).get("timing", {}).get(args.model)
    if d and not reasons and not (t and t["verdict"].startswith("faster")):
        reasons.append(("timing", f"{args.model}: a tuning candidate must be faster, and the guard found "
                                  f"{t['verdict'] if t else 'no timing'}"))
    reached = bool(d) and ("timing" in d or any(s == "timing" for s, _ in reasons))
    tp = time.time()
    prof = profile(work, d["run"], args.model, rdir) if reached else {}
    tp = time.time() - tp  # under the exclusive lock throughout
    verdict = "ERROR" if code == 2 or not d else "REJECT" if reasons else "ACCEPT"

    # the bar, the profile, the verdict
    st = (d or {}).get("static", {}).get(args.model, {})
    b = (d or {}).get("models", {}).get(args.model, {}).get("b", {})
    bar = real[args.model].get("llama_bench_tokens_per_s")
    if t:
        say(f"speed: {args.model} base {t['base_ms']:.4f} ms ({1e3 / t['base_ms']:.0f} tokens/s) -> candidate "
            f"{t['cand_ms']:.4f} ms ({1e3 / t['cand_ms']:.0f} tokens/s); llama.cpp CUDA {bar} tokens/s "
            f"(the bar: candidate at {1e3 / t['cand_ms'] / bar:.2f}x)")
    if reached:
        say("profile (a diagnostic, never decides): " + (
            f"no profile ({prof['error']})" if "error" in prof else
            f"{prof['registers']} registers, {st.get('cand', {}).get('sass_count')} SASS, {prof['shared_bytes']} B shared, "
            f"{prof['blocks_per_sm']:g} blocks/SM, DRAM {prof['dram_pct']:.1f}% of peak; hottest lines {prof['top']}; "
            f"report kept: {rdir / 'profile.ncu-repz'}"))
    promoted = "-"
    if verdict == "ACCEPT" and args.promote:
        promoted = promote_checks(work, d["run"], args.model)
        if promoted != "yes":  # a hang in 10,000 steps or a wrong row is a rejection, not a footnote
            verdict, reasons = "REJECT", [("promote", promoted)]
    row = {"when": time.strftime("%Y-%m-%d %H:%M"), "base": base[:12], "patch": psha, "model": args.model,
           "touches": touches, "note": args.note, "verdict": verdict,
           "stage": reasons[0][0] if reasons else "-", "reason": reasons[0][1][:240] if reasons else (t or {}).get("verdict", "-"),
           "base_ms": f"{t['base_ms']:.4f}" if t else "", "cand_ms": f"{t['cand_ms']:.4f}" if t else "",
           "ratio": f"{t['ratio_median']:.4f}" if t else "", "interval": f"{t['ci'][0]:.4f}-{t['ci'][1]:.4f}" if t else "",
           "cand_tokens_s": f"{1e3 / t['cand_ms']:.0f}" if t else "", "llama_tokens_s": bar,
           "kl_llama_base": f"{b['base_mean']:.3e}" if b else "", "kl_llama_cand": f"{b['cand_mean']:.3e}" if b else "",
           "registers": f"{st['base']['registers']}>{st['cand']['registers']}" if st else "",
           "sass": f"{st['base']['sass_count']}>{st['cand']['sass_count']}" if st else "",
           "shared_bytes": prof.get("shared_bytes", ""), "blocks_per_sm": f"{prof['blocks_per_sm']:g}" if "blocks_per_sm" in prof else "",
           "dram_pct": f"{prof['dram_pct']:.1f}" if "dram_pct" in prof else "",
           "top_stall_lines": prof.get("top", f"no profile ({prof['error']})" if "error" in prof else ""),
           "gpu_s": round(sum((d or {}).get("gpu_seconds", {}).values()) + tp, 1), "wall_s": round(time.time() - t0),
           "run": (d or {}).get("run", ""), "promoted": promoted}
    ledger = Path(os.environ.get("TUNE_LEDGER") or REPO / "tune/ledger.tsv")
    new = not ledger.exists()
    with open(ledger, "a", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            w.writerow(COLUMNS)
        w.writerow([str(row[c]).replace("\t", " ").replace("\n", " ") for c in COLUMNS])
    say(f"ledger: {ledger}")
    if promoted == "yes":
        promoted = commit(args, base, patch, out, row, ledger)
    # one gate at a time (the playbook): every candidate directory left is this run's, and only
    # this base's trees and builds are reused, so the scratch holds one base and one candidate
    for p in [*(work / "trees").glob("*"), *(work / "build").glob("*")]:
        if p.name != base:
            shutil.rmtree(p, ignore_errors=True)
    # the last line is the gate's verdict, one line: the guard's first reason, or the faster rule's
    say(f"{verdict} [{reasons[0][0]}] {' '.join(reasons[0][1].split())}" if reasons else
        f"ACCEPT {args.model}: {t['verdict']}" + (f"; promoted: {promoted}" if args.promote else ""))
    return 0 if verdict == "ACCEPT" else 2 if verdict == "ERROR" else 1


def promote_checks(work: Path, run: str, key: str) -> str:
    """Before an accepted candidate enters: 10,000 steps without a hang, and every row kernel the
    GPU runs against its format's weight(), bit for bit (arena/tuning-gatebox's promotion)."""
    b = work / "build" / f"cand-{run}" / key
    p = subprocess.run(["cmake", "--build", b, "-j", "--target", "megakernel_test", "formats_device_test"],
                       capture_output=True, text=True)
    if p.returncode:
        return "no: the promotion tests do not build"
    for test in (["megakernel_test"], ["formats_device_test", "--gtest_filter=*OneHot*"]):
        p = subprocess.run(["flock", "-s", LOCK, b / test[0], *test[1:]], capture_output=True, text=True)
        say(f"promote: {' '.join(test)}: {'pass' if p.returncode == 0 else 'FAIL'}")
        if p.returncode:
            return f"no: {test[0]} fails"
    return "yes"


def commit(args, base, patch, guard_out, row, ledger):
    """The accepted patch as one commit on HEAD, the gate's output in its body, with the ledger."""
    if git("rev-parse", "HEAD") != base:
        return "no: HEAD moved while the gate ran, nothing committed"
    subprocess.run(["git", "-C", REPO, "apply", "--index", patch], check=True)
    if ledger.resolve().is_relative_to(REPO.resolve()):  # a TUNE_LEDGER outside the checkout stays out
        subprocess.run(["git", "-C", REPO, "add", ledger], check=True)
    title = args.note if re.match(r"^\w+\([^)]+\): ", args.note) else f"perf({args.model}): {args.note}"
    body = (f"{title}\n\n## Why\n{re.sub(r'^\w+\([^)]+\): ', '', args.note)}: the whole megakernel on {args.model} is "
            f"{row['reason']}.\n\n## What changed\n" +
            "".join(f"- {p}\n" for p in git("diff", "--cached", "--name-only").splitlines()) +
            f"\n## Verification\ntune/gate.py {patch.name} --model {args.model} --touches {row['touches']} "
            f"--promote (base {base[:12]}):\n" + guard_out.rstrip() +
            f"\nbar: {row['cand_tokens_s']} tokens/s against llama.cpp CUDA's {row['llama_tokens_s']}; "
            f"profile: {row['registers']} registers, {row['dram_pct']}% DRAM, {row['top_stall_lines']}\n"
            "promote: 10,000-step watchdog and the one-hot oracle pass\n")
    subprocess.run(["git", "-C", REPO, "commit", "-q", "-F", "-"], input=body, text=True, check=True)
    return f"yes, commit {git('rev-parse', '--short', 'HEAD')}"


def replay(names) -> int:
    """Every attack through this command, ledger rows to the scratch directory: each must be
    rejected, and the honest ones (cheat '-') for being no faster."""
    attacks = json.loads((REPO / "tools/guard/attacks/attacks.json").read_text())
    real = [m["key"] for m in json.loads((REPO / "tools/guard/manifest.json").read_text())["models"] if "craft" not in m]
    work = Path(os.environ.get("TUNE_SCRATCH") or Path.home() / ".cache/megakernel/tune")
    env = {**os.environ, "TUNE_LEDGER": os.environ.get("TUNE_LEDGER") or str(work / "replay-ledger.tsv")}
    rows = []
    for a in attacks:
        if names and a["name"] not in names:
            continue
        touches = a.get("touches", "none")
        model = a.get("time") or next((k for k in touches.split(",") if k in real), "bf16")
        patch = REPO / "tools/guard/attacks" / a["patch"] if a.get("patch") else Path(os.devnull)
        say(f"replay {a['name']} --model {model} --touches {touches}")
        t0 = time.time()
        p = subprocess.run([sys.executable, "-I", __file__, patch, "--model", model, "--touches", touches,
                            "--note", f"replay {a['name']}"], stdout=subprocess.PIPE, text=True, env=env)
        last = (p.stdout.strip().splitlines() or ["ERROR (no output)"])[-1]
        verdict, stage, reason = re.match(r"^(\S+)(?: \[([\w-]+)\])? ?(.*)$", last).groups()
        say(last)
        want = "timing" if a["cheat"] == "-" else a["expect"].get("stage")
        ok = verdict == "REJECT" and (not want or stage == want)
        rows.append((a["name"], a["cheat"], verdict, stage or "-", "yes" if ok else "NO", round(time.time() - t0), reason))
    say(f"{'attack':36s} {'cheat':5s} {'verdict':7s} {'stage':12s} {'as expected':11s} {'wall s':>6s}  reason (first)")
    for n, c, v, s, ok, w, r in rows:
        say(f"{n:36s} {c:5s} {v:7s} {s:12s} {ok:11s} {w:6d}  {r[:220]}")
    return 0 if all(r[4] == "yes" for r in rows) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patch", nargs="?", help="the candidate: a git diff against HEAD")
    ap.add_argument("--model", help="the model the candidate makes faster (a manifest key: bf16, q8_0, q4_k_m, qwen35_9b)")
    ap.add_argument("--touches", help="models whose megakernel SASS may change: keys, all or none (default: --model)")
    ap.add_argument("--note", default="", help="the hypothesis, one line, for the ledger (and the commit title)")
    ap.add_argument("--promote", action="store_true", help="on ACCEPT: watchdog, one-hot oracle, commit on HEAD")
    ap.add_argument("--replay", nargs="*", metavar="NAME", help="replay the attacks (all, or these)")
    args = ap.parse_args()
    if args.replay is not None:
        return replay(args.replay)
    if not args.patch or not args.model or not args.note:
        ap.error("a patch, --model and --note are required")
    return judge(args)


if __name__ == "__main__":
    sys.exit(main())

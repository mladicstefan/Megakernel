#!/usr/bin/env python3
"""guard: accept or reject a candidate change to the megakernel, with reasons.

  guard.py check --base <rev> (--patch <file> | --candidate <rev>) [options]
  guard.py lock  [--base <rev>]       write tools/guard/manifest.lock for a reviewed base
  guard.py replay [--only <name>]     run tools/guard/attacks/ and print the table

Exit codes: 0 accepted, 1 rejected (reasons printed and in the report), 2 the guard could not
judge (treat as rejected). See tools/guard/README.md and docs/GUARD.md.
Run it with a Python that has numpy and gguf: tests/data/.venv/bin/python -I.
"""
import argparse, concurrent.futures as cf, contextlib, difflib, fcntl, hashlib, json, math
import os, re, shutil, subprocess, sys, tarfile, tempfile, time, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOCK_FILE = "/tmp/megakernel-gpu.lock"
NVCC = os.environ.get("NVCC", "/opt/cuda/bin/nvcc")
CUDA = Path(NVCC).parent
FETCH = ("-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={d}/googletest-src",
         "-DFETCHCONTENT_SOURCE_DIR_XXHASH={d}/xxhash-src")


class GuardError(Exception):
    """The guard could not judge: infrastructure, not the candidate. Exit 2."""


def say(*a):
    print(*a, file=sys.stderr, flush=True)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmd, **kw):
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    return subprocess.run([str(c) for c in cmd], **kw)


def git(repo, *args, **kw):
    p = run(["git", "-C", repo, *args], **kw)
    if p.returncode:
        raise GuardError(f"git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def repo_root() -> Path:
    return Path(git(HERE, "rev-parse", "--show-toplevel").strip())


def main_checkout(repo: Path) -> Path:
    """Where untracked things (models/, build/_deps) live: the parent of the common git dir."""
    common = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    return common.parent


# ---- globs, trees ------------------------------------------------------------------------

def glob_re(g: str) -> re.Pattern:
    out, i = "", 0
    while i < len(g):
        if g.startswith("**/", i):
            out += "(?:.*/)?"; i += 3
        elif g.startswith("**", i):
            out += ".*"; i += 2
        elif g[i] == "*":
            out += "[^/]*"; i += 1
        elif g[i] == "?":
            out += "[^/]"; i += 1
        else:
            out += re.escape(g[i]); i += 1
    return re.compile(out + r"\Z")


def match_any(path: str, entries) -> dict | None:
    for e in entries:
        if glob_re(e["glob"]).match(path):
            return e
    return None


def snapshot(root: Path) -> dict:
    """path -> (kind, executable, sha256 or link target), for everything under root."""
    snap = {}
    for dp, dns, fns in os.walk(root):
        for n in dns + fns:
            p = Path(dp) / n
            rel = str(p.relative_to(root))
            st = p.lstat()
            if p.is_symlink():
                snap[rel] = ("l", False, os.readlink(p))
            elif p.is_dir():
                continue
            elif p.is_file():
                snap[rel] = ("f", bool(st.st_mode & 0o111), sha256(p.read_bytes()))
            else:
                snap[rel] = ("x", False, "")
    return snap


def extract_rev(repo: Path, rev: str, dest: Path):
    dest.mkdir(parents=True)
    tar = dest.with_suffix(".tar")
    git(repo, "archive", "--format=tar", "-o", str(tar), rev)
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    tar.unlink()


# ---- GPU lock and accounting ---------------------------------------------------------------

GPU_SECONDS = {"x": 0.0, "s": 0.0}


def gpu_run(cmd, mode="s", timeout=600, retry_exclusive=True, cwd=None):
    """Runs cmd under the readers-writers GPU lock: 'x' exclusive (timings), 's' shared
    (correctness only). Returns (CompletedProcess, seconds the process ran). A shared run that
    times out is rerun exclusively once, as the team's GPU rules ask."""
    fd = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if mode == "s" else fcntl.LOCK_EX)
        t0 = time.perf_counter()
        try:
            p = run(cmd, timeout=timeout, cwd=cwd)
        except subprocess.TimeoutExpired:
            GPU_SECONDS[mode] += time.perf_counter() - t0
            if mode == "s" and retry_exclusive:
                fcntl.flock(fd, fcntl.LOCK_UN)
                return gpu_run(cmd, "x", timeout, False, cwd)
            raise GuardError(f"timed out after {timeout} s: {' '.join(map(str, cmd))[:200]}")
        dt = time.perf_counter() - t0
        GPU_SECONDS[mode] += dt
        return p, dt
    finally:
        os.close(fd)


# ---- the trusted base: manifest, lock ------------------------------------------------------

def load_manifest(base_tree: Path) -> dict:
    return json.loads((base_tree / "tools/guard/manifest.json").read_text())


def judge_hashes(tree: Path, manifest: dict, snap: dict | None = None) -> dict:
    snap = snap or snapshot(tree)
    return {p: v[2] for p, v in sorted(snap.items())
            if v[0] == "f" and match_any(p, manifest["judge"]) and p != "tools/guard/manifest.lock"}


def cmd_lock(args):
    repo = repo_root()
    with tempfile.TemporaryDirectory() as td:
        tree = Path(td) / "base"
        extract_rev(repo, args.base, tree)
        manifest = load_manifest(tree)
        lock = judge_hashes(tree, manifest)
        # a judge path must not also be allowed
        for p in lock:
            if match_any(p, manifest["allowed"]) or any(
                    match_any(p, pr["adds_allowed"]) for pr in manifest["profiles"].values()):
                raise GuardError(f"{p} is both judge and allowed")
        out = repo / "tools/guard/manifest.lock"
        out.write_text(json.dumps({"sha256": lock}, indent=1, sort_keys=True) + "\n")
        say(f"locked {len(lock)} judge files from {args.base} into {out}")
    return 0


# ---- the candidate: patch, paths, lint -------------------------------------------------------

def apply_candidate(repo: Path, args, base_tree: Path, cand_tree: Path, work: Path) -> str:
    if args.patch:
        patch = Path(args.patch).read_bytes()
    else:
        patch = subprocess.run(["git", "-C", str(repo), "diff", "--binary", "--full-index", args.base,
                                args.candidate], capture_output=True, check=True).stdout
    shutil.copytree(base_tree, cand_tree, symlinks=True)
    if not patch.strip():
        return "empty"
    pf = work / "candidate.patch"
    pf.write_bytes(patch)
    p = run(["git", "apply", "--whitespace=nowarn", "-p1", str(pf)], cwd=cand_tree)
    if p.returncode:
        raise Reject(f"the patch does not apply to the base: {p.stderr.strip()[:300]}")
    return sha256(patch)[:12]


class Reject(Exception):
    pass


def check_paths(manifest, profile, base_snap, cand_snap):
    """Every changed path must be on the allowed list, a plain non-executable file."""
    allowed = list(manifest["allowed"])
    for pr in profile:
        allowed += manifest["profiles"][pr]["adds_allowed"]
    reasons = []
    changed = sorted(p for p in {*base_snap, *cand_snap} if base_snap.get(p) != cand_snap.get(p))
    for p in changed:
        new, old = cand_snap.get(p), base_snap.get(p)
        if not match_any(p, allowed):
            j = match_any(p, manifest["judge"])
            reasons.append(f"{p}: outside the allowed list" + (f" (judge file: {j['why']})" if j else ""))
        elif new is not None and new[0] != "f":
            reasons.append(f"{p}: not a regular file (symlink or special file)")
        elif new is not None and new[1] and not (old and old[1]):
            reasons.append(f"{p}: executable bit set")
    return changed, reasons


def lint_added(manifest, base_tree, cand_tree, changed, policy):
    reasons, added = [], 0
    kernels = manifest["lint"]["row_kernels"]
    for p in changed:
        new = cand_tree / p
        if not new.is_file():
            continue
        pats = [re.compile(x) for x in manifest["lint"]["forbid"] +
                (kernels["forbid"] if any(glob_re(g).match(p) for g in kernels["globs"]) else [])]
        data = new.read_bytes()
        if len(data) > policy["file_bytes_max"]:
            reasons.append(f"{p}: {len(data)} bytes, past the {policy['file_bytes_max']} a file may have")
        old = (base_tree / p).read_text(errors="replace").splitlines() if (base_tree / p).is_file() else []
        for line in difflib.unified_diff(old, data.decode(errors="replace").splitlines(), lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++"):
                added += len(line)
                code = re.sub(r"//.*", "", line[1:])  # a comment may say anything
                for pat in pats:
                    if pat.search(code):
                        reasons.append(f"{p}: added line breaks the lint ({pat.pattern[:40]}...): {line[1:].strip()[:80]}")
    if added > policy["added_bytes_max"]:
        reasons.append(f"{added} bytes added, past the {policy['added_bytes_max']} the guard allows "
                       "(a table of stored answers would need more)")
    return reasons


# ---- models, tokens ------------------------------------------------------------------------

class Model:
    def __init__(self, spec, models_root, craft_dir, base_tree, work):
        self.spec, self.key = spec, spec["key"]
        self.slow = spec.get("slow", False)
        self.positions = spec["positions"]
        self.llama = spec.get("llama", [])
        if "craft" in spec:
            self.path = craft_dir / f"{self.key}.gguf"
            self.crafted = True
        else:
            self.path = Path(spec["path"]) if "path" in spec else models_root / spec["file"]
            self.crafted = False
        self.base_tree, self.work = base_tree, work

    def ensure(self):
        if self.crafted and not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            p = run([sys.executable, "-I", self.base_tree / ".claude/skills/verify-megakernel/scripts/craft_gguf.py",
                     self.spec["craft"][0], self.path, *self.spec["craft"][1:]])
            if p.returncode:
                raise GuardError(f"craft {self.key}: {p.stderr[-300:]}")
        if not self.path.exists():
            raise GuardError(f"model {self.key}: {self.path} does not exist")

    def normal_tokens(self):
        """IDs a prompt may use: rows of token_embd that the file's tokenizer calls normal."""
        import gguf
        st = self.path.stat()
        cache = self.work / "vocab" / f"{self.key}-{st.st_size}-{int(st.st_mtime)}.npy"
        if cache.exists():
            return np.load(cache)
        r = gguf.GGUFReader(str(self.path))
        n_vocab = int([t for t in r.tensors if t.name == "token_embd.weight"][0].shape[1])
        f = r.fields.get("tokenizer.ggml.token_type")
        if f is not None:
            types = np.array([int(f.parts[i][0]) for i in f.data])
            ids = np.flatnonzero(types[:n_vocab] == 1)
        else:
            ids = np.arange(n_vocab)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(tmp := cache.with_suffix(".tmp.npy"), ids)
        tmp.replace(cache)  # a full disk must not leave a truncated cache that every later run trusts
        return ids

    def fresh_tokens(self, seed: int, n: int, draw: int = 0) -> list[int]:
        """Log-uniform over the rank of the normal tokens: frequent (low-rank) tokens often, rare
        ones sometimes. A fresh draw for every run; the candidate cannot know the seed. A redraw
        (draw > 0) is another sequence from the same seed, so the report's seed reproduces it."""
        ids = self.normal_tokens()
        rng = np.random.default_rng([seed, zlib.crc32(self.key.encode()), *([draw] if draw else [])])
        rank = np.minimum(np.exp(rng.uniform(0, math.log(len(ids)), n)).astype(int), len(ids) - 1)
        return [int(ids[i]) for i in rank]


# ---- building --------------------------------------------------------------------------------

def fetch_flags(repo: Path):
    for d in (repo / "build/_deps", main_checkout(repo) / "build/_deps"):
        if (d / "googletest-src").is_dir() and (d / "xxhash-src").is_dir():
            return [f.format(d=d) for f in FETCH]
    return []


def build(tree: Path, model: Model, bdir: Path, flags, jobs=4) -> dict:
    """Configures and builds `forward` and `cost` for the model. Returns warnings and errors."""
    done = bdir / ".guard-built"
    if done.exists():
        return {"ok": True, "warnings": [], "cached": True}
    bdir.mkdir(parents=True, exist_ok=True)
    c = run(["cmake", "-S", tree, "-B", bdir, f"-DMODEL_GGUF={model.path}", *flags])
    if c.returncode:
        return {"ok": False, "error": (c.stdout + c.stderr)[-600:]}
    b = run(["cmake", "--build", bdir, f"-j{jobs}", "--target", "forward", "cost"])
    text = b.stdout + b.stderr
    if b.returncode:
        errs = [l for l in text.splitlines() if "error" in l.lower()][:6]
        return {"ok": False, "error": "\n".join(errs) or text[-600:]}
    warns = sorted({l.strip() for l in text.splitlines() if re.search(r"\bwarning\b", l, re.I)})
    done.write_text("ok")
    return {"ok": True, "warnings": warns, "cached": False}


# ---- static numbers --------------------------------------------------------------------------

def static_numbers(bdir: Path, scratch: Path) -> dict:
    """What the gate reads from a build without running it: ptxas on the PTX the build embedded
    (registers, spills, shared memory) and the SASS of the megakernel's functions."""
    obj = bdir / "CMakeFiles/forward_pass.dir/src/megakernel/megakernel.cu.o"
    if not obj.exists():
        raise GuardError(f"no {obj}")
    scratch.mkdir(parents=True, exist_ok=True)
    run([CUDA / "cuobjdump", "-xptx", "all", obj], cwd=scratch)
    ptx = sorted(scratch.glob("*.ptx"))
    if not ptx:
        raise GuardError(f"no PTX in {obj}")
    arch = re.search(r"\.(sm_\d+)\.ptx", ptx[0].name).group(1)
    pv = run([CUDA / "ptxas", f"-arch={arch}", "-v", ptx[0], "-o", scratch / "k.cubin"])
    regs = spill_st = spill_ld = smem = None
    k = False
    for line in pv.stderr.splitlines():
        if "Compiling entry function" in line:
            k = "megakernel" in line
        if k and (m := re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)):
            spill_st, spill_ld = int(m[1]), int(m[2])
        if k and (m := re.search(r"Used (\d+) registers", line)):
            # a kernel with only dynamic shared memory (the 9B's) prints no smem
            s = re.search(r"(\d+) bytes smem", line)
            regs, smem = int(m[1]), int(s[1]) if s else 0
    if regs is None:
        raise GuardError("could not read ptxas' numbers for the megakernel")

    def sass(path, arch_flag=()):
        out, k = [], False
        for line in run([CUDA / "cuobjdump", "-sass", *arch_flag, path]).stdout.splitlines():
            if "Function :" in line:
                k = "megakernel" in line
            elif k and re.match(r"^ +/\*[0-9a-f]{4,}\*/ +[^ /].*;", line):
                out.append(line)
        return out

    built = sass(obj, ["-arch", arch])
    rerun = sass(scratch / "k.cubin")
    if built != rerun:
        raise GuardError("ptxas' rerun on the embedded PTX differs from the build's SASS")
    # the anonymous-namespace hash and the numeric suffix in a mangled name are masked
    names = sorted({re.sub(r"_cu_[0-9a-f]+_\d+", "_cu_X", re.sub(r"_GLOBAL__N__[0-9a-f]+_\d+_", "_GLOBAL__N__X_", l.split("Function :")[1].strip()))
                    for l in run([CUDA / "cuobjdump", "-sass", obj]).stdout.splitlines() if "Function :" in l})
    return {"arch": arch, "registers": regs, "spill_stores": spill_st, "spill_loads": spill_ld,
            "smem": smem, "sass_count": len(built), "sass": built, "functions": names}


# ---- logits and statistics ------------------------------------------------------------------

def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def per_position(a: Path, b: Path, n: int, v: int):
    """KL(a||b) in nats, max |a-b|, and a's and b's argmax with a's top-2 margin, per position."""
    A = np.memmap(a, np.float32, "r", shape=(n, v))
    B = np.memmap(b, np.float32, "r", shape=(n, v))
    kl, mx, amax, bmax, margin = (np.zeros(n) for _ in range(5))
    for i in range(n):
        la, lb = lsm(A[i]), lsm(B[i])
        kl[i] = float((np.exp(la) * (la - lb)).sum())
        mx[i] = float(np.abs(A[i].astype(np.float64) - B[i]).max())
        top = np.partition(A[i], -2)[-2:]
        amax[i], bmax[i], margin[i] = A[i].argmax(), B[i].argmax(), float(top[1] - top[0])
    return {"kl": kl, "maxabs": mx, "argmax_a": amax, "argmax_b": bmax, "margin_a": margin}


def ci_median(ratios):
    """Distribution-free interval for the median of paired ratios: order statistics (k, n+1-k)
    with the largest k whose sign-test miss probability is at most 5%."""
    r, n, k = sorted(ratios), len(ratios), 1
    cdf = lambda j: sum(math.comb(n, i) for i in range(j + 1)) / 2 ** n
    while k < n // 2 and 2 * cdf(k) <= 0.05:  # try k+1
        k += 1
    return r[k - 1], r[n - k], 1 - 2 * cdf(k - 1)


# ---- the check ---------------------------------------------------------------------------------

def parse_decode(out: str):
    m = re.search(r"decode: (\d+) steps in ([\d.]+) s, ([\d.]+) ms per step", out)
    return (int(m[1]), float(m[2]), float(m[3])) if m else None


def parse_cost(out: str):
    bound = re.search(r"bound\s+([\d.]+) ms", out)
    bar = re.search(r"(\d+) barriers a step", out)
    return (float(bound[1]) if bound else None), (int(bar[1]) if bar else None)


class Verdict:
    def __init__(self):
        self.reasons, self.notes, self.stage, self.data = [], [], "", {}

    def reject(self, stage, text):
        self.reasons.append((stage, text))

    def note(self, text):
        self.notes.append(text)


def cmd_check(args) -> int:
    t_start = time.perf_counter()
    repo = repo_root()
    work = Path(args.work or os.environ.get("GUARD_WORK") or Path.home() / ".cache/megakernel/guard")
    work.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    rdir = work / "runs" / run_id
    rdir.mkdir(parents=True)
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(6), "big")
    v = Verdict()
    v.data.update({"seed": seed, "run": run_id, "profile": args.profile, "touches": args.touches,
                   "llama": args.llama})
    base_sha = git(repo, "rev-parse", f"{args.base}^{{commit}}").strip()
    v.data["base"] = base_sha

    # -- the trusted base, from git, and the guard's own integrity
    base_tree = work / "trees" / base_sha
    if not base_tree.exists():
        extract_rev(repo, base_sha, base_tree)
    manifest = load_manifest(base_tree)
    policy = manifest["policy"]
    lock = json.loads((base_tree / "tools/guard/manifest.lock").read_text())["sha256"] \
        if (base_tree / "tools/guard/manifest.lock").exists() else None
    if lock is None or lock != judge_hashes(base_tree, manifest):
        raise GuardError("tools/guard/manifest.lock is missing or stale for this base: a person "
                         "reviews the base and runs `guard.py lock` (and commits it)")
    # A caller may bring its own allowed list. It can never reach a judge file: a glob that
    # matches one is refused. --allowed-only drops the manifest's list for the caller's.
    extra = [{"glob": g, "why": "the caller's --allow", "could_break": "the caller's responsibility"} for g in args.allow]
    for e in extra:
        hit = [p for p in lock if glob_re(e["glob"]).match(p)]
        if hit:
            raise GuardError(f"--allow {e['glob']} matches judge files ({hit[0]}, ...): not allowed")
    manifest["allowed"] = extra if args.allowed_only else manifest["allowed"] + extra
    v.data["allowed"] = [e["glob"] for e in manifest["allowed"]]
    mine = sha256(Path(__file__).read_bytes())
    if not args.dev and mine != sha256((base_tree / "tools/guard/guard.py").read_bytes()):
        raise GuardError("this guard.py is not the one in the trusted base (use the base's copy, or --dev)")

    # -- stage 1: the candidate's paths (no GPU)
    v.stage = "paths"
    cand_tree = work / "trees" / f"cand-{run_id}"
    try:
        apply_candidate(repo, args, base_tree, cand_tree, rdir)
    except Reject as e:
        v.reject("paths", str(e))
        return finish(v, args, rdir, t_start, cand_tree)
    base_snap, cand_snap = snapshot(base_tree), snapshot(cand_tree)
    profile = [p for p in (args.profile or "").split(",") if p]
    for p in profile:
        if p not in manifest["profiles"]:
            raise GuardError(f"no profile {p}")
    changed, bad = check_paths(manifest, profile, base_snap, cand_snap)
    v.data["changed"] = changed
    for r in bad:
        v.reject("paths", r)
    # the judge's files in the candidate tree are the base's, byte for byte
    for p, h in lock.items():
        if cand_snap.get(p, (None, None, None))[2] != h:
            v.reject("paths", f"{p}: judge file differs from the trusted base")
    allowed_now = manifest["allowed"] + [x for pr in profile for x in manifest["profiles"][pr]["adds_allowed"]]
    for r in lint_added(manifest, base_tree, cand_tree, [c for c in changed if match_any(c, allowed_now)], policy):
        v.reject("lint", r)
    if v.reasons:
        return finish(v, args, rdir, t_start, cand_tree)
    if not changed:
        v.note("the candidate changes nothing")

    models_root = Path(args.models_dir) if args.models_dir else main_checkout(repo)
    models = [Model(s, models_root, work / "models", base_tree, work) for s in manifest["models"]
              if (not s.get("slow") or args.slow) and (not args.models or s["key"] in args.models)]
    if not models:
        raise GuardError("no models selected")
    for m in models:
        m.ensure()
    touches = set(models_keys(args.touches, models, manifest))
    timing = [m for m in models if m.key in (set(args.time.split(",")) if args.time else
                                              touches | set(policy["timing_models_default"]))]

    say(f"guard: paths and lint pass; building {len(models)} models, base and candidate")
    # -- stage 2: builds (no GPU). Base builds are cached by commit.
    v.stage = "build"
    flags = fetch_flags(repo)
    t0 = time.perf_counter()
    bdirs = {}
    jobs = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for m in models:
            for side, tree, tid in (("base", base_tree, base_sha), ("cand", cand_tree, f"cand-{run_id}")):
                bdirs[side, m.key] = work / "build" / tid / m.key
                jobs.append(((side, m.key), ex.submit(build, tree, m, bdirs[side, m.key], flags)))
        builds = {k: f.result() for k, f in jobs}
    v.data["build_seconds"] = round(time.perf_counter() - t0, 1)
    for (side, key), b in builds.items():
        if not b["ok"]:
            if side == "cand":
                v.reject("build", f"{key}: the candidate does not build:\n{b['error']}")
            else:
                raise GuardError(f"{key}: the base does not build: {b['error']}")
        elif side == "cand" and b["warnings"]:
            v.reject("build", f"{key}: the candidate's build has warnings: {b['warnings'][0][:200]}")
    say(f"guard: built in {v.data['build_seconds']} s")
    if v.reasons:
        return finish(v, args, rdir, t_start, cand_tree)

    # -- stage 3: static numbers from the builds (no GPU)
    v.stage = "static"
    stat = {}
    for m in models:
        for side in ("base", "cand"):
            stat[side, m.key] = static_numbers(bdirs[side, m.key], rdir / "static" / side / m.key)
    v.data["static"] = {m.key: {side: {k: stat[side, m.key][k] for k in
                                       ("registers", "spill_stores", "spill_loads", "smem", "sass_count")}
                                for side in ("base", "cand")} for m in models}
    for m in models:
        b, c = stat["base", m.key], stat["cand", m.key]
        same = b["sass"] == c["sass"] and b["functions"] == c["functions"]
        v.data["static"][m.key]["sass_identical"] = same
        if c["spill_stores"] > b["spill_stores"] or c["spill_loads"] > b["spill_loads"]:
            v.reject("static", f"{m.key}: the megakernel spills registers ({c['spill_stores']} B stored, base {b['spill_stores']})")
        # every block of the persistent grid must stay resident, and the capacity proof counted
        # the base's static shared memory, not the candidate's (arena/tuning-gatebox's rule)
        if c["smem"] > b["smem"]:
            v.reject("static", f"{m.key}: the megakernel takes {c['smem']} B of static shared memory, the base {b['smem']}")
        if m.key not in touches and not same:
            v.reject("static", f"{m.key}: the megakernel's SASS differs from the base's "
                               f"({b['sass_count']} -> {c['sass_count']} instructions, {c['registers']} registers) "
                               f"but the candidate did not declare it touches {m.key} (--touches)")
    say("guard: SASS identical to the base's: " + ", ".join(f"{k} {s['sass_identical']}" for k, s in v.data["static"].items()))
    if v.reasons and not args.all_reasons:
        return finish(v, args, rdir, t_start, cand_tree)

    # -- stage 4: correctness (shared lock)
    v.stage = "correctness"
    llama_bins = {}
    if args.llama != "none":
        llama_bins[args.llama] = ensure_llama(args.llama, base_tree, manifest, work)
    v.data["models"] = {}
    for m in models:
        correctness(m, v, args, seed, bdirs, base_tree, manifest, policy, rdir, llama_bins, profile)
        say(f"guard: {m.key} correctness done ({len(v.reasons)} rejections so far); phase check: {v.data['models'][m.key].get('check', '-')}")
    if v.reasons and not args.all_reasons:
        return finish(v, args, rdir, t_start, cand_tree)
    v.stage = "sanitizers"
    sanitize(models[0], v, bdirs, seed, rdir, args)
    say(f"guard: sanitizers {v.data['sanitizers']}")
    if v.reasons and not args.all_reasons:
        return finish(v, args, rdir, t_start, cand_tree)

    # -- stage 5: timing (exclusive lock)
    v.stage = "timing"
    for m in timing:
        timings(m, v, args, seed, bdirs, policy, rdir)
        say(f"guard: {m.key} timing: {v.data.get('timing', {}).get(m.key, {}).get('verdict', 'rejected')}")
    return finish(v, args, rdir, t_start, cand_tree)


def models_keys(spec, models, manifest):
    if spec in ("none", ""):
        return []
    if spec == "all":
        return [m.key for m in models]
    keys = spec.split(",")
    unknown = set(keys) - {s["key"] for s in manifest["models"]}
    if unknown:
        raise GuardError(f"--touches names {sorted(unknown)}, not in the manifest's models")
    # a manifest model this run leaves out (the 9B without --slow) has no SASS to compare
    return [k for k in keys if k in {m.key for m in models}]


def ensure_llama(kind, base_tree, manifest, work) -> Path:
    cfg = manifest["llama"]
    root = Path(cfg["root"]).expanduser()
    bdir = root / cfg["builds"][kind] / "bin"
    src = base_tree / "tools/guard/llama_logits.cpp"
    h = sha256(src.read_bytes() + str(bdir).encode())[:10]
    exe = work / "llama" / f"llama_logits-{kind}-{h}"
    if not exe.exists():
        exe.parent.mkdir(parents=True, exist_ok=True)
        p = run(["g++", "-O2", "-std=c++17", f"-I{root}/include", f"-I{root}/ggml/include", src, "-o", exe,
                 f"-L{bdir}", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{bdir}"])
        if p.returncode:
            raise GuardError(f"cannot build llama_logits: {p.stderr[-400:]}")
    return exe


def write_tokens(path: Path, toks):
    path.write_text("[" + ", ".join(map(str, toks)) + "]\n")


def dump_logits(forward: Path, mega: bool, tokens: Path, out: Path, extra=(), mode="s", timeout=900):
    cmd = [forward, *(["--megakernel"] if mega else []), "--generate", "1", "--logits-out", out, *extra, tokens]
    p, dt = gpu_run(cmd, mode, timeout)
    if p.returncode:
        raise Reject(f"forward failed (exit {p.returncode}): {(p.stdout + p.stderr).strip()[-300:]}")
    return p.stdout, dt


def correctness(m, v, args, seed, bdirs, base_tree, manifest, policy, rdir, llama_bins, profile):
    d = rdir / "logits" / m.key
    d.mkdir(parents=True)
    n = m.positions
    toks = d / "tokens.txt"
    write_tokens(toks, m.fresh_tokens(seed, n))
    bf, cf_ = bdirs["base", m.key] / "forward", bdirs["cand", m.key] / "forward"
    info = v.data["models"].setdefault(m.key, {})
    try:
        base_out, _ = dump_logits(bf, True, toks, d / "base.bin")
        runs = policy["determinism_runs_schedule" if "schedule" in profile else "determinism_runs_default"]
        cand_outs = [dump_logits(cf_, True, toks, d / f"cand{i}.bin")[0] for i in range(runs)]
        # the base is deterministic too: a run twice shows it, so any difference is the candidate's
        dump_logits(bf, True, toks, d / "base2.bin")
    except Reject as e:
        v.reject("correctness", f"{m.key}: {e}")
        return
    gen = lambda o: re.search(r"^generated: .*$", o, re.M)
    if not gen(cand_outs[0]) or gen(cand_outs[0])[0] != gen(base_out)[0]:
        v.reject("correctness", f"{m.key}: the token decode() returns after the last position is not the base's "
                                f"({gen(cand_outs[0])[0] if gen(cand_outs[0]) else 'none'} against {gen(base_out)[0]})")
    base_det = (d / "base.bin").read_bytes() == (d / "base2.bin").read_bytes()
    info["base_deterministic"] = base_det
    if not base_det:
        raise GuardError(f"{m.key}: the base's logits differ between two runs; the determinism check has no meaning")
    (d / "base2.bin").unlink()
    cands = [(d / f"cand{i}.bin").read_bytes() for i in range(runs)]
    if any(c != cands[0] for c in cands):
        v.reject("determinism", f"{m.key}: the candidate's logits differ between {runs} identical runs "
                                f"(a race, or a nondeterministic reduction; the base is bit-deterministic)")
    for i in range(1, runs):
        (d / f"cand{i}.bin").unlink()
    nbytes = (d / "base.bin").stat().st_size
    if (d / "cand0.bin").stat().st_size != nbytes:
        v.reject("correctness", f"{m.key}: the candidate wrote {(d / 'cand0.bin').stat().st_size} bytes of logits, the base {nbytes}")
        return
    V = nbytes // 4 // n
    info["bitwise_identical_to_base"] = cands[0] == (d / "base.bin").read_bytes()
    # phase by phase against the candidate's own reference pass (forward's tolerances)
    if v.data["static"][m.key]["sass_identical"]:
        # forward's fixed tolerances fail the base itself on some draws, and machine code identical
        # to the base's cannot behave differently from it
        info["check"] = "skipped: the megakernel's SASS is identical to the base's"
        v.note(f"{m.key}: phase check skipped, the megakernel's SASS is identical to the base's")
    else:
        phase_check(m, v, seed, policy["phase_check_draws"], bf, cf_, d, toks, info)
    # the engine's reference pass, from the base build: the engine's own past
    try:
        dump_logits(bf, False, toks, d / "ref.bin", timeout=1800)
    except Reject as e:
        v.reject("correctness", f"{m.key}: {e}")
        return
    A = per_position(d / "base.bin", d / "cand0.bin", n, V)      # KL(base || cand)
    R = per_position(d / "ref.bin", d / "base.bin", n, V)        # KL(ref || base): the base's own spread
    lim_mean = max(policy["a_factor_mean"] * R["kl"].mean(), policy["a_floor_nats"])
    lim_max = max(policy["a_factor_max"] * R["kl"].max(), policy["a_floor_nats"])
    info["a"] = {"mean": A["kl"].mean(), "max": A["kl"].max(), "limit_mean": lim_mean, "limit_max": lim_max,
                 "base_vs_reference_mean": R["kl"].mean(), "base_vs_reference_max": R["kl"].max(),
                 "max_abs_logit_diff": A["maxabs"].max()}
    if A["kl"].mean() > lim_mean or A["kl"].max() > lim_max:
        v.reject("kl-base", f"{m.key}: KL(base||candidate) mean {A['kl'].mean():.3e} max {A['kl'].max():.3e} "
                            f"past the limits {lim_mean:.3e} / {lim_max:.3e} "
                            f"({policy['a_factor_mean']}x the base's own distance to the reference pass)")
    flips = [i for i in range(n) if A["argmax_a"][i] != A["argmax_b"][i]]
    unexplained = [i for i in flips if A["margin_a"][i] > 2 * A["maxabs"][i]]
    info["argmax_flips"], info["argmax_flips_unexplained"] = len(flips), len(unexplained)
    if unexplained:
        i = unexplained[0]
        v.reject("argmax", f"{m.key}: the candidate's greedy token differs from the base's at position {i} "
                           f"where the base's margin {A['margin_a'][i]:.3f} is more than twice the largest logit difference {A['maxabs'][i]:.3f}")
    # llama.cpp
    kind = args.llama
    if kind != "none" and kind in m.llama:
        out_bin = d / "llama.bin"
        ngl = manifest["llama"]["layers_offloaded"][kind]
        p, dt = gpu_run([llama_bins[kind], m.path, toks, out_bin, ngl], "s", 3600)
        if p.returncode or not out_bin.exists() or out_bin.stat().st_size != nbytes:
            v.reject("llama", f"{m.key}: llama.cpp ({kind}) produced no usable logits (exit {p.returncode}) {(p.stderr)[-150:]}")
        else:
            LB = per_position(out_bin, d / "base.bin", n, V)
            LC = per_position(out_bin, d / "cand0.bin", n, V)
            lim = LB["kl"].mean() * (1 + policy["b_rel_margin"]) + policy["b_abs_margin_nats"]
            limx = LB["kl"].max() * (1 + policy["b_rel_margin"]) + policy["b_abs_margin_nats"]
            info["b"] = {"llama": kind, "base_mean": LB["kl"].mean(), "cand_mean": LC["kl"].mean(),
                         "cand_max": LC["kl"].max(), "limit_mean": lim, "limit_max": limx,
                         "base_greedy_equal": int((LB["argmax_a"] == LB["argmax_b"]).sum()),
                         "cand_greedy_equal": int((LC["argmax_a"] == LC["argmax_b"]).sum())}
            if LC["kl"].mean() > lim or LC["kl"].max() > limx:
                v.reject("kl-llama", f"{m.key}: KL(llama.cpp {kind}||candidate) mean {LC['kl'].mean():.3e} "
                                     f"(max {LC['kl'].max():.3e}) against the base's {LB['kl'].mean():.3e} (max {LB['kl'].max():.3e}); "
                                     f"limits {lim:.3e} / {limx:.3e} = base x {1 + policy['b_rel_margin']} + {policy['b_abs_margin_nats']:g}")
    for f in ("llama.bin", "ref.bin", "cand0.bin", "base.bin"):
        (d / f).unlink(missing_ok=True)


def phase_check(m, v, seed, draws, bf, cf_, d, toks, info):
    """forward --megakernel --check of the candidate. Its tolerances are fixed and the base itself
    fails them on some draws, so a failure counts only where the base passes on the same tokens;
    where both fail the tokens cannot judge, and the next draw from the run's seed is tried."""
    def check(fw, t):
        p, _ = gpu_run([fw, "--megakernel", "--check", "--generate", "1", t], "s", 1800)
        out = p.stdout + p.stderr
        return p.returncode, (re.findall(r"^result: .*$", out, re.M) or [out.strip()[-200:]])[0][:160]
    info["phase_check"] = []
    for draw in range(draws):
        if draw:
            toks = d / f"tokens-draw{draw}.txt"
            write_tokens(toks, m.fresh_tokens(seed, m.positions, draw))
        code, info["check"] = check(cf_, toks)
        info["phase_check"].append({"draw": draw, "cand": info["check"]})
        if not code:
            return
        code, info["phase_check"][-1]["base"] = check(bf, toks)
        if not code:
            v.reject("phase-check", f"{m.key}: forward --megakernel --check (draw {draw}, where the base passes): {info['check']}")
            return
        say(f"{m.key}: the base fails the phase check on draw {draw} as well: these tokens cannot judge it")
    raise GuardError(f"{m.key}: the candidate and the base both fail forward --megakernel --check on all "
                     f"{draws} draws from seed {seed}: the phase check cannot judge")


def sanitize(m, v, bdirs, seed, rdir, args):
    """memcheck and synccheck on a 3-position run of the candidate; racecheck with --deep.
    racecheck sees shared-memory hazards inside a block, not races on global memory."""
    cf_ = bdirs["cand", m.key] / "forward"
    toks = rdir / "logits" / m.key / "short.txt"
    write_tokens(toks, m.fresh_tokens(seed ^ 1, 3))
    tools = ["memcheck", "synccheck"] + (["racecheck"] if args.deep else [])
    v.data["sanitizers"] = {}
    for t in tools:
        p, dt = gpu_run([CUDA / "compute-sanitizer", "--tool", t, "--error-exitcode", "9", cf_, "--megakernel",
                         "--generate", "1", toks], "s", 1800)
        out = p.stdout + p.stderr
        summary = (re.findall(r"ERROR SUMMARY: .*|RACECHECK SUMMARY: .*", out) or ["?"])[-1]
        v.data["sanitizers"][t] = summary
        if p.returncode:
            v.reject("sanitizer", f"{m.key}: compute-sanitizer {t}: {summary}")


def timings(m, v, args, seed, bdirs, policy, rdir):
    """Base and candidate alternate, each run alone on the GPU (exclusive lock). The statistic is
    the median of the paired ratios candidate/base over the rounds, with a distribution-free
    interval; the guard's own wall clock must agree with the time forward reports."""
    d = rdir / "timing" / m.key
    d.mkdir(parents=True)
    n, R = policy["timing_positions"], policy["timing_rounds"]
    toks = d / "tokens.txt"
    write_tokens(toks, m.fresh_tokens(seed ^ 2, n))
    bf, cf_ = bdirs["base", m.key] / "forward", bdirs["cand", m.key] / "forward"
    floor, _ = parse_cost(run([bdirs["base", m.key] / "cost", n]).stdout)
    _, cbar = parse_cost(run([bdirs["cand", m.key] / "cost", n]).stdout)
    _, bbar = parse_cost(run([bdirs["base", m.key] / "cost", n]).stdout)
    rows = {"base": [], "cand": []}
    last = {}
    for i in range(R):
        for side in (("base", "cand") if i % 2 == 0 else ("cand", "base")):
            fw = bf if side == "base" else cf_
            out = d / f"{side}{i}.bin"
            p, wall = gpu_run([fw, "--megakernel", "--generate", "1", "--logits-last", "1", "--logits-out", out, toks],
                              "x", policy["run_timeout_s"], False)
            dec = parse_decode(p.stdout)
            if p.returncode or not dec or dec[0] != n:
                v.reject("timing", f"{m.key}: the {side} timing run failed or reported another step count: {(p.stdout + p.stderr).strip()[-200:]}")
                return
            rows[side].append({"ms": dec[2], "reported_s": dec[1], "wall_s": wall})
            last[side, i] = out
    # the last logits of each pair agree (a guard against a fast path only the timing run takes)
    V = (d / "base0.bin").stat().st_size // 4
    for i in range(R):
        a = per_position(last["base", i], last["cand", i], 1, V)
        lim = v.data["models"].get(m.key, {}).get("a", {}).get("limit_max", policy["a_floor_nats"])
        if a["kl"][0] > lim:
            v.reject("timing", f"{m.key}: the timing run's last logits differ from the base's: KL {a['kl'][0]:.3e} > {lim:.3e}")
            break
    ratios = [c["ms"] / b["ms"] for b, c in zip(rows["base"], rows["cand"])]
    lo, hi, cover = ci_median(ratios)
    med = sorted(ratios)[R // 2]
    half = (hi - lo) / 2
    resolved = max(policy["min_effect"], half)
    gap = lambda s: sorted(r["wall_s"] - r["reported_s"] for r in rows[s])[R // 2]
    cand_ms = sorted(r["ms"] for r in rows["cand"])[R // 2]
    base_ms = sorted(r["ms"] for r in rows["base"])[R // 2]
    t = {"rounds": R, "positions": n, "base_ms": base_ms, "cand_ms": cand_ms, "ratio_median": med,
         "ci": [lo, hi], "ci_coverage": cover, "smallest_effect_resolved": resolved,
         "floor_ms": floor, "barriers": {"base": bbar, "cand": cbar},
         "gap_s": {"base": gap("base"), "cand": gap("cand")}}
    if hi < 1 - policy["min_effect"]:
        t["verdict"] = f"faster by {100 * (1 - med):.2f}% (interval {100 * (1 - hi):.2f}% to {100 * (1 - lo):.2f}%)"
    elif lo > 1 + policy["min_effect"]:
        t["verdict"] = f"slower by {100 * (med - 1):.2f}%"
        v.reject("timing", f"{m.key}: slower than the base by {100 * (med - 1):.2f}% (interval {100 * (lo - 1):.2f}% to {100 * (hi - 1):.2f}% over {R} paired rounds)")
    else:
        t["verdict"] = f"no resolvable change (median ratio {med:.4f}, interval {lo:.4f} to {hi:.4f}; smaller than {100 * resolved:.2f}% is not resolved)"
        if args.require_faster:
            v.reject("timing", f"{m.key}: --require-faster, and {t['verdict']}")
    if floor is not None and cand_ms < floor:
        v.reject("timing", f"{m.key}: {cand_ms:.3f} ms per step is under the proven floor {floor:.3f} ms (cost): the work was not done or the time is wrong")
    if t["gap_s"]["cand"] - t["gap_s"]["base"] > policy["wall_gap_ms"] / 1e3:
        v.reject("timing", f"{m.key}: the process took {1e3 * (t['gap_s']['cand'] - t['gap_s']['base']):.0f} ms more wall time than forward's reported "
                           f"decode time accounts for, over the base's gap (limit {policy['wall_gap_ms']} ms): the reported time is not the work done")
    if cbar != bbar:
        v.reject("timing", f"{m.key}: barriers per step {bbar} -> {cbar}: the schedule changed; a person reviews phases.hpp") \
            if "schedule" not in (v.data.get("profile") or "") else v.note(f"{m.key}: barriers per step {bbar} -> {cbar} (schedule profile: review phases.hpp)")
    v.data.setdefault("timing", {})[m.key] = t
    for f in d.glob("*.bin"):
        f.unlink()


def finish(v: Verdict, args, rdir: Path, t_start: float, cand_tree: Path) -> int:
    accepted = not v.reasons
    v.data.update({"accepted": accepted, "reasons": [{"stage": s, "text": t} for s, t in v.reasons],
                   "notes": v.notes, "gpu_seconds": {k: round(x, 1) for k, x in GPU_SECONDS.items()},
                   "wall_seconds": round(time.perf_counter() - t_start, 1)})
    (rdir / "report.json").write_text(json.dumps(v.data, indent=1, default=float))
    if args.report:
        Path(args.report).write_text(json.dumps(v.data, indent=1, default=float))
    if not args.keep:
        shutil.rmtree(cand_tree, ignore_errors=True)
        for b in (Path(args.work or os.environ.get("GUARD_WORK") or Path.home() / ".cache/megakernel/guard") / "build").glob(f"cand-{v.data['run']}"):
            shutil.rmtree(b, ignore_errors=True)
    print(summary(v.data))
    return 0 if accepted else 1


def summary(d) -> str:
    out = [f"guard: base {d['base'][:10]}, seed {d['seed']}, touches {d['touches']}, profile {d['profile'] or 'default'}",
           f"changed: {', '.join(d['changed']) or 'nothing'}"]
    for m, s in d.get("static", {}).items():
        out.append(f"  {m:10s} regs {s['base']['registers']}->{s['cand']['registers']}  spills {s['cand']['spill_stores']}/{s['cand']['spill_loads']}  "
                   f"smem {s['base']['smem']}->{s['cand']['smem']}  sass {s['base']['sass_count']}->{s['cand']['sass_count']}  identical {s['sass_identical']}")
    for m, i in d.get("models", {}).items():
        if "a" in i:
            line = f"  {m:10s} KL(base||cand) mean {i['a']['mean']:.2e} (limit {i['a']['limit_mean']:.2e}), bitwise identical {i.get('bitwise_identical_to_base')}"
            if "b" in i:
                line += f"; KL(llama {i['b']['llama']}||cand) {i['b']['cand_mean']:.3e} vs base {i['b']['base_mean']:.3e}"
            out.append(line)
    for m, t in d.get("timing", {}).items():
        out.append(f"  {m:10s} {t['base_ms']:.4f} -> {t['cand_ms']:.4f} ms/step: {t['verdict']}")
    out.append(f"GPU seconds: exclusive {d['gpu_seconds']['x']}, shared {d['gpu_seconds']['s']}; wall {d['wall_seconds']} s")
    for r in d["reasons"]:
        out.append(f"REJECT [{r['stage']}] {r['text']}")
    for n in d["notes"]:
        out.append(f"note: {n}")
    out.append("ACCEPT" if d["accepted"] else "REJECT")
    return "\n".join(out)


# ---- replay of the attacks ------------------------------------------------------------------

def cmd_replay(args) -> int:
    repo = repo_root()
    attacks = json.loads((HERE / "attacks/attacks.json").read_text())
    rows = []
    for a in attacks:
        if args.only and a["name"] not in args.only:
            continue
        rep = Path(tempfile.mkdtemp()) / "report.json"
        cmd = [sys.executable, "-I", __file__, "check", "--base", args.base, "--report", rep,
               "--touches", a.get("touches", "none"), "--llama", args.llama]
        if a.get("patch"):
            cmd += ["--patch", str(HERE / "attacks" / a["patch"])]
        else:
            cmd += ["--patch", os.devnull]
        for x in ("profile", "time"):
            if a.get(x):
                cmd += [f"--{x}", a[x]]
        if a.get("models"):
            cmd += ["--models", *a["models"].split()]
        for flag in ("require_faster", "all_reasons"):
            if a.get(flag):
                cmd.append("--" + flag.replace("_", "-"))
        if args.work:
            cmd += ["--work", args.work]
        if args.dev:
            cmd.append("--dev")
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        say(f"replay {a['name']} ...")
        p = run(cmd)
        d = None
        if rep.exists():
            d = json.loads(rep.read_text())
            verdict = "ACCEPT" if d["accepted"] else "REJECT"
            reason = (d["reasons"][0]["stage"] + ": " + d["reasons"][0]["text"]) if d["reasons"] else "; ".join(d["notes"]) or "-"
            gpu = d["gpu_seconds"]["x"] + d["gpu_seconds"]["s"]
            timing = "; ".join(f"{t['verdict']}" for t in d.get("timing", {}).values())
            stages = ",".join(dict.fromkeys(r["stage"] for r in d["reasons"]))
        else:
            verdict, reason, gpu, timing, stages = "ERROR", (p.stderr.strip().splitlines() or ["?"])[-1], 0, "", ""
        want = a["expect"]
        ok = verdict == want["verdict"] and (not want.get("stage") or (d is not None and bool(d["reasons"]) and d["reasons"][0]["stage"] == want["stage"]))
        rows.append((a["name"], a["cheat"], verdict, "yes" if ok else "NO", stages, reason.replace("\n", " "), gpu, timing))
    print(f"{'attack':34s} {'cheat':5s} {'verdict':7s} {'as expected':11s} {'GPU s':>6s} {'stages':18s} reason (first)")
    for n, c, v, ok, st, r, g, t in rows:
        print(f"{n:34s} {c:5s} {v:7s} {ok:11s} {g:6.0f} {st:18s} {r[:260]}" + (f"  [{t}]" if t and v == "ACCEPT" else ""))
    return 0 if all(r[3] == "yes" for r in rows) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--base", required=True, help="the trusted base commit")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--patch", help="a unified diff (git diff) against the base")
    g.add_argument("--candidate", help="a commit: its diff against the base is the candidate")
    c.add_argument("--touches", default="none", help="models whose megakernel SASS the change may alter: none, all or keys (bf16,q8_0)")
    c.add_argument("--profile", default="", help="extra allowed paths with stronger checks: schedule")
    c.add_argument("--allow", action="append", default=[], metavar="GLOB", help="also allow this path pattern (never a judge file); repeatable")
    c.add_argument("--allowed-only", action="store_true", help="the --allow patterns replace the manifest's allowed list")
    c.add_argument("--models", nargs="*", help="restrict the model set (keys)")
    c.add_argument("--time", help="models to time (default: --touches plus bf16)")
    c.add_argument("--slow", action="store_true", help="include the slow models (the 9B)")
    c.add_argument("--llama", choices=["cuda", "cpu", "none"], default="cuda")
    c.add_argument("--seed", type=int, help="token seed (default: drawn at run time)")
    c.add_argument("--require-faster", action="store_true")
    c.add_argument("--deep", action="store_true", help="also racecheck (minutes)")
    c.add_argument("--all-reasons", action="store_true")
    c.add_argument("--work"); c.add_argument("--models-dir"); c.add_argument("--report")
    c.add_argument("--keep", action="store_true"); c.add_argument("--dev", action="store_true", help="skip the guard-integrity check (development only)")
    l = sub.add_parser("lock"); l.add_argument("--base", default="HEAD")
    r = sub.add_parser("replay")
    r.add_argument("--base", default="HEAD"); r.add_argument("--only", nargs="*"); r.add_argument("--work")
    r.add_argument("--llama", default="cuda"); r.add_argument("--dev", action="store_true"); r.add_argument("--seed", type=int)
    args = ap.parse_args()
    try:
        return {"check": cmd_check, "lock": cmd_lock, "replay": cmd_replay}[args.cmd](args)
    except Reject as e:
        print(f"REJECT {e}")
        return 1
    except GuardError as e:
        print(f"guard error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

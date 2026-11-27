"""Drop-in Schrodinger IFD-compatible CLI for CUDA-IFD."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

__version__ = "0.3.0"

USAGE_TEXT = """Usage: cuda-ifd [options] <jobname>.inp [<jobname2>.inp ...]

Drop-in GPU-accelerated replacement for $SCHRODINGER/ifd.

Schrodinger IFD Compatible Options:
  -v, -version            Show version and exit.
  -h, -help               Show this help message and exit.
  -SUBHOST <host>         Accepted for compatibility (runs on local GPU).
  -HOST <hostname>        Accepted for compatibility (runs on local GPU).
  -NGLIDECPU <N>          Parallel CPU workers for exact Glide OPLS4 rescoring.
  -NPRIMECPU <N>          Parallel CPU workers for exact Prime OPLS4 rescoring.
  -JOBNAME <name>         Override output jobname (<jobname>-out.maegz).
  -REMOVE_WORKDIR         Accepted for compatibility.
  -CLEANUP                Accepted for compatibility.
  -OVERWRITE              Overwrite existing outputs (default).
  -NOLOCAL                Accepted for compatibility.
  -WAIT                   Run synchronously until completion (default).
  -SAVE                   Accepted for compatibility.
  -NOJOBID                Run directly without Job Control (default).
  -STRICT                 Stop immediately if any job fails in batch mode.
  -RETRIES <N>            Accepted for compatibility.
  -RESTART                Accepted for compatibility.
  -D, -DEBUG              Print verbose diagnostics and stage timings.

CUDA-IFD Extensions:
  -GPU, --gpu <id>        CUDA device index (default: 0, respects CUDA_VISIBLE_DEVICES).
  -OPLS, --opls <ver>     Force OPLS version (default: from .inp).
  --scoring-mode <mode>   auto | exact | gpu (default: auto).
                          auto  = official Schrodinger OPLS4 scoring when .inp requests OPLS4,
                                  pure GPU for OPLS_2005.
                          exact = always score via official Schrodinger prime ENERGY + glide mininplace.
                          gpu   = 100% GPU OPLS_2005 fastest mode (~14-20 s/ligand).
  --exact-opls4           Alias for --scoring-mode exact.
  --fast                  Alias for --scoring-mode gpu.
  --strict-opls           Fail instead of mapping OPLS4/F16 to OPLS_2005 in gpu mode.
  -OUT_DIR, --out-dir <d> Output directory (default: CWD for single job, .inp dir for batch).
"""


@dataclass
class CLIArgs:
    inp_files: list[str] = field(default_factory=list)
    out_dir: str | None = None
    gpu: int = 0
    opls: str | None = None
    scoring_mode: str = "auto"
    strict_opls: bool = False
    jobname: str | None = None
    n_glide_cpus: int | None = None
    n_prime_cpus: int | None = None
    strict: bool = False
    debug: bool = False
    show_help: bool = False
    show_version: bool = False
    compat_flags: dict[str, str | bool] = field(default_factory=dict)


def parse_schrodinger_args(argv: list[str]) -> CLIArgs:
    res = CLIArgs()
    if os.environ.get("CUDA_IFD_GPU", "").isdigit():
        res.gpu = int(os.environ["CUDA_IFD_GPU"])

    value_flags = {
        "-subhost", "--subhost",
        "-host", "--host",
        "-nglidecpu", "--nglidecpu",
        "-nprimecpu", "--nprimecpu",
        "-retries", "--retries",
        "-jobname", "--jobname",
        "-gpu", "--gpu",
        "-opls", "--opls",
        "-scoring_mode", "--scoring-mode", "--scoring_mode",
        "-out_dir", "--out-dir", "--out_dir",
    }
    bool_flags = {
        "-remove_workdir", "--remove-workdir",
        "-cleanup", "--cleanup",
        "-overwrite", "--overwrite",
        "-nolocal", "--nolocal",
        "-wait", "--wait",
        "-save", "--save",
        "-nojobid", "--nojobid",
        "-strict", "--strict",
        "-restart", "--restart",
        "-d", "-dd", "-debug", "--debug",
        "--strict-opls",
        "-exact_opls4", "--exact-opls4",
        "-fast", "--fast",
    }

    i = 0
    while i < len(argv):
        tok = argv[i]
        eq_val = None
        if "=" in tok and tok.startswith("-"):
            tok, eq_val = tok.split("=", 1)
        low = tok.lower()

        if low in ("-h", "-help", "--help"):
            res.show_help = True
            i += 1
            continue
        if low in ("-v", "-version", "--version"):
            res.show_version = True
            i += 1
            continue

        if low in value_flags:
            if eq_val is not None:
                val = eq_val
                i += 1
            else:
                if i + 1 >= len(argv):
                    raise SystemExit(f"cuda-ifd: option {tok} requires a value")
                val = argv[i + 1]
                i += 2
            if low in ("-gpu", "--gpu"):
                res.gpu = int(val)
            elif low in ("-opls", "--opls"):
                res.opls = val
            elif low in ("-scoring_mode", "--scoring-mode", "--scoring_mode"):
                if val.lower() not in ("auto", "exact", "gpu"):
                    raise SystemExit(f"cuda-ifd: invalid --scoring-mode {val!r} (expected auto|exact|gpu)")
                res.scoring_mode = val.lower()
            elif low in ("-out_dir", "--out-dir", "--out_dir"):
                res.out_dir = val
            elif low in ("-jobname", "--jobname"):
                res.jobname = val
            elif low in ("-nglidecpu", "--nglidecpu"):
                res.n_glide_cpus = int(val)
                res.compat_flags["nglidecpu"] = val
            elif low in ("-nprimecpu", "--nprimecpu"):
                res.n_prime_cpus = int(val)
                res.compat_flags["nprimecpu"] = val
            else:
                res.compat_flags[low.lstrip("-")] = val
            continue

        if low in bool_flags:
            if low in ("-d", "-dd", "-debug", "--debug"):
                res.debug = True
            elif low in ("-strict", "--strict"):
                res.strict = True
            elif low == "--strict-opls":
                res.strict_opls = True
            elif low in ("-exact_opls4", "--exact-opls4"):
                res.scoring_mode = "exact"
            elif low in ("-fast", "--fast"):
                res.scoring_mode = "gpu"
            else:
                res.compat_flags[low.lstrip("-")] = True
            i += 1
            continue

        if tok.startswith("-"):
            raise SystemExit(f"cuda-ifd: unrecognized option: {tok}\nRun cuda-ifd -help for usage.")

        res.inp_files.append(tok)
        i += 1

    return res


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_schrodinger_args(raw_argv)

    if args.show_help:
        print(USAGE_TEXT.strip())
        return 0
    if args.show_version:
        print(f"cuda-ifd {__version__} (Schrodinger IFD-compatible GPU engine)")
        return 0
    if not args.inp_files:
        print(USAGE_TEXT.strip(), file=sys.stderr)
        return 2

    from cuda_ifd.stages.pipeline import run_ifd_pipeline

    failures = 0
    multi = len(args.inp_files) > 1
    for idx, inp in enumerate(args.inp_files, 1):
        inp_p = Path(inp)
        if not inp_p.exists():
            print(f"[cuda-ifd] ERROR: input file not found: {inp}", file=sys.stderr)
            failures += 1
            if args.strict:
                return 1
            continue

        if args.out_dir:
            job_out = args.out_dir
        elif multi:
            job_out = str(inp_p.resolve().parent)
        else:
            job_out = str(Path.cwd())

        jobname = args.jobname if (args.jobname and not multi) else inp_p.stem
        if args.debug or multi:
            print(
                f"[cuda-ifd] ({idx}/{len(args.inp_files)}) Running {inp_p} -> {job_out}/{jobname}-out.maegz "
                f"(gpu={args.gpu}, scoring={args.scoring_mode})"
            )

        try:
            res = run_ifd_pipeline(
                str(inp_p),
                out_dir=job_out,
                device_id=args.gpu,
                opls_override=args.opls,
                jobname_override=jobname,
                strict_opls=args.strict_opls,
                scoring_mode=args.scoring_mode,
                n_prime_cpus=args.n_prime_cpus,
                n_glide_cpus=args.n_glide_cpus,
            )
        except Exception as exc:
            print(f"[cuda-ifd] ERROR on {inp_p}: {exc}", file=sys.stderr)
            failures += 1
            if args.strict or not multi:
                raise
            continue

        print(f"\n=== CUDA-IFD Completed: {res['jobname']} in {res['total_time_s']:.2f} s ===")
        for name, dt, detail in res["stage_timings"]:
            print(f"  {name:24s} {dt:7.3f} s   {detail}")
        print(f"\nTop 5 poses (out_dir={res['out_dir']}):")
        for i, r in enumerate(res["records"][:5], 1):
            print(
                f"  #{i:2d}: IFDScore={r.get('r_psp_IFDScore', 0.0):10.3f}  "
                f"GScore={r['r_i_glide_gscore']:8.3f}  "
                f"PrimeE={r['r_psp_Prime_Energy']:10.2f}  "
                f"Ecoul={r['r_i_glide_ecoul']:8.3f}"
            )

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

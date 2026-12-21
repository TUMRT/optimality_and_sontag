"""Study numerical conditioning in the MagLev Al'brekht recursion."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform

if __name__ == "__main__":
    # Tiny matrix products run much faster without worker startup per product.
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"

import mpmath as mp
import numpy as np
import scipy
import sympy

from .experiment import REFERENCE_BITS, results
from .plotting import plot
from .solvers import DENSE_LIMIT


def summary(rows):
    """Distinguish a conditioning warning, measured error and overflow."""
    for mode in ("physical", "scaled"):
        series = [r for r in rows if r["coordinates"] == mode]
        warning = next((r["degree"] for r in series if r["warning"]), "none")
        error = next((r["degree"] for r in series if (r["relative_error_inf"] or 0) > .01), "none")
        finite = max((r["degree"] for r in series if not r["failure"]), default=2)
        print(f"{mode.capitalize()} coordinates | first warning {warning} | "
              f"first error > 1% {error} | finite through {finite}")


def read_reference():
    """Load the small exported table for immediate plotting."""
    with Path(__file__).with_name("reference.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["degree"] = int(row["degree"])
        row["warning"] = row["warning"] == "True"
        for field in ("condition_1", "coefficient_inf", "relative_error_inf"):
            row[field] = float(row[field]) if row[field] else None
    return rows


def blas_version(module):
    """Report the BLAS provider recorded in NumPy or SciPy build metadata."""
    blas = module.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {key: blas.get(key) for key in ("name", "version")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--plot-only", action="store_true", help="draw the supplied reference.csv")
    choices.add_argument("--full", action="store_true", help="binary64 to degree 200, reference to 52")
    choices.add_argument("--max-degree", type=int, help="binary64 cutoff, default 12")
    parser.add_argument("--reference-degree", type=int, help="160-bit cutoff, default min(52, max-degree)")
    parser.add_argument("--output", type=Path, default=Path("results/conditioning"))
    args = parser.parse_args(argv)
    if args.plot_only:
        if args.reference_degree is not None:
            parser.error("--plot-only uses the archived reference degree")
        args.output.mkdir(parents=True, exist_ok=True)
        rows = read_reference()
        path = args.output / "reference.pdf"
        plot(rows, path)
        summary(rows)
        print(f"Reference figure saved in {path}")
        return

    last = 200 if args.full else (12 if args.max_degree is None else args.max_degree)
    ref = min(52, last) if args.reference_degree is None else args.reference_degree
    if not 3 <= ref <= last:
        parser.error("Require 3 <= reference-degree <= max-degree")

    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(results(last, ref, args.output, progress=lambda s: print(s, flush=True)))
    metadata = dict(max_degree=last, reference_degree=ref, reference_bits=REFERENCE_BITS,
                    comparison_basis="Riccati-scaled monomials at reference precision",
                    dense_lu_through=DENSE_LIMIT, python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, sympy=sympy.__version__,
                    mpmath=mp.__version__, platform=platform.platform(),
                    numpy_blas=blas_version(np), scipy_blas=blas_version(scipy))
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.output / "conditioning.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    plot(rows, args.output / "conditioning.pdf")
    summary(rows)
    print(f"Results saved in {args.output}")


if __name__ == "__main__":
    main()

# When do the Al'brekht coefficients lose accuracy?

At the 12 mm MagLev equilibrium the unscaled degree-six equation already triggers a conditioning warning. Yet its largest coefficient error relative to the reference vector norm is about $10^{-13}$. Why is such a small error possible? A condition estimate concerns possible amplification of perturbations. The particular errors accumulated by this recursion can be much smaller.

This optional experiment follows the individual homogeneous corrections $v_N$ in $V_N=V_2+v_3+\cdots+v_N$. Its three panels show the condition estimate, the measured error and the growth of the coefficients in each coordinate system. It requires the same Python packages as the main study and runs independently of the trajectory simulations.

## Run it

From the [software root](../../readme.md), activate the Python environment and choose a command.

| Command | Result |
|---|---|
| `python -m studies.conditioning.run --plot-only` | Draw the bundled [reference table](reference.csv) immediately |
| `python -m studies.conditioning.run` | Run all three recursions through degree 12 |
| `python -m studies.conditioning.run --full` | Attempt both double-precision runs through 200 and the 160-bit reference through 52 |

Allow about 15 minutes on a laptop for the full calculation. The high-precision reference accounts for most of this time. To explore intermediate degrees, try `python -m studies.conditioning.run --max-degree 40 --reference-degree 24`.

Open `results/conditioning/` for the output. The plot-only command produces `reference.pdf`. A calculation produces `conditioning.pdf`, `conditioning.csv` and `settings.json`. The latter records cutoffs, package versions and BLAS libraries.

After each solve the runner saves the complete coefficient vector in `checkpoints/`. Repeating the same command resumes the calculation. An independent run can use another directory via `--output results/my-study`.

## Read the results

[reference.csv](reference.csv) contains one row per degree and set of coordinates from a full run of this implementation. The table below summarizes that run.

| First or last observed degree | Physical | Riccati-scaled |
|---|---:|---:|
| First conditioning warning | 6 | 38 |
| First measured relative error over 1% | 41 | 52 |
| Last finite coefficient vector | 111 | 200 (cutoff) |

The study was reconstructed from the MagLev model and the degree-wise HJB equation because the original high-degree code was unavailable in the export. Two results differ from the draft. The physical-coordinate calculation in the draft remained finite through degree 113. This implementation encounters nonfinite coefficients at 112. In scaled coordinates the draft reported the first error above 1% at degree 51. Here the error is 0.0463% at degree 51 and 8.13% at degree 52.

When the equations become severely ill-conditioned, rounding, solver and BLAS differences can affect the observed degrees. The comparison basis also matters for relative errors. The last finite vector can already contain very large errors.

**Reference environment.** The calculations used Linux x86-64, CPython 3.10.22, NumPy 1.26.0 (OpenBLAS 0.3.23.dev), SciPy 1.15.3 (OpenBLAS 0.3.28), SymPy 1.12 and mpmath 1.3.0. Matplotlib 3.10.3 renders the panels. The command-line runner sets `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `BLIS_NUM_THREADS` to 1 before loading numerical libraries. Run `python -m studies.conditioning.run --full` to rebuild the table as `results/conditioning/conditioning.csv`.

## How the computation works

Both double-precision runs start from the same model with $Q=I_3$ and $R=1$. In the second run, $x=S\xi$ with $S_{ii}=1/\sqrt{P_{ii}}$, so the diagonal of $S^\top P S$ is one. Each run constructs its own right-hand sides from its earlier solutions. For each degree $N$ it solves

$$
\nabla v_N(x)^\top A_c x = -[\mathcal H(V_{N-1})]_N,
\qquad A_c = A-BR^{-1}B^\top P.
$$

- **[recursion.py](recursion.py)** stores the coefficient of $x_1^i x_2^j x_3^{N-i-j}$ in entry `[i, j]`. Multiplication is a two-dimensional convolution. For a rational factor $p/q$ multiplied by a series $u$, the recurrence matches degrees in $q y = p u$. This avoids expanding the full rational expression for every degree. The low-order coefficients are tested against the paper's [symbolic construction](../../maglev/albrekht.py).
- **[solvers.py](solvers.py)** builds the monomial operator $M_N$ by shifting one exponent at a time. Through degree 56, it uses dense LAPACK LU and the 1-norm condition estimator `DGECON`. Higher degrees use banded LAPACK LU and a 1-norm estimate of the inverse via forward and transpose solves. At degree 200 this avoids a dense $20{,}301\times20{,}301$ matrix.
- **[experiment.py](experiment.py)** compares each result with a separate 160-bit recursion in scaled coordinates. The reference refines the stabilizing Riccati solution by Newton steps, evaluates the rational plant coefficients at high precision, and performs partial-pivoting elimination with `mpmath`. Its own rounding error limits the accuracy of this comparison.

### What the CSV measures

`condition_1` estimates $\|M_N\|_1\|M_N^{-1}\|_1$ in the coordinates used by the solve. The `warning` flag records whether its reciprocal falls below LAPACK's `DLAMCH("E")`, the threshold in SciPy's general linear solver.

`relative_error_inf` compares the **degree-$N$ homogeneous vector** in one common basis. If the run used $x=S z$ and the reference used $x=S_*\xi$, we multiply each coefficient with exponent $\alpha$ by $\prod_i (S_{*,ii}/S_{ii})^{\alpha_i}$. We then report

$$
\frac{\|c_N-c_N^*\|_\infty}{\|c_N^*\|_\infty}.
$$

Blank errors indicate degrees outside the high-precision comparison or a failed solve. The threshold concerns coefficients of a local expansion. It gives no guarantee of closed-loop recovery at any particular initial gap.

`coefficient_inf` records the largest absolute coefficient in each solve's own basis. The last plotted point is the last successful degree. The `failure` column records a breakdown at the following degree, if one occurred.

# Magnetic levitation in velocity coordinates

The model follows L. Zhang, M. Mogler and P. Kotyczka, **Higher-order implicit Newton
observer with application to trajectory tracking**, *at – Automatisierungstechnik*
74(8), 643–658 (2026), [DOI: 10.1515/auto-2026-0038](https://doi.org/10.1515/auto-2026-0038).

The velocity-coordinate equations and fitted coefficients below were checked
against equations (28)–(30) and Tables 1–2 in the accepted manuscript.
The [Python model](../maglev/model.py) uses the same coefficients for
symbolic construction and numerical simulation.

## States, input and inductance

Here $x=(s,v,i)^\mathsf T$ contains the downward air gap $s$ [m], velocity
$v=\dot s=p/m$ [m/s], and coil current $i$ [A]. The paper's $p$ is momentum.
In this note $u$ [V] is the applied voltage and $r$ is the lumped resistance.
The controller code uses deviations of both state and voltage from equilibrium.
The current-dependent inductance and flux linkage are

$$
\begin{aligned}
n(i)&=p_0+p_1i+p_2i^2+p_3i^3+p_4i^4,\\
b(i)&=q_0+q_1i+q_2i^2+q_3i^3+i^4,\\
c(s)&=a_0+a_1s+a_2s^2+a_3s^3,\\
L(i,s)&=L_i(i)+L_s(s)=\frac{n(i)}{b(i)}+\frac1{c(s)},\qquad
\psi(i,s)=iL(i,s).
\end{aligned}
$$

The differential inductance, essential in the electrical ODE, is

$$
D(i,s)=\partial_i\psi
=\frac{n}{b}+\frac1c+i\frac{n'b-nb'}{b^2}.
$$

Primes denote derivatives of the corresponding one-variable function. They are
$n'=p_1+2p_2i+3p_3i^2+4p_4i^3$,
$b'=q_1+2q_2i+3q_3i^2+4i^3$,
$c'=a_1+2a_2s+3a_3s^2$ and $c''=2a_2+6a_3s$.
The $p_k$ are fit coefficients, unrelated to momentum $p$.

## Closed-form ODE

$$
\boxed{
\begin{aligned}
\dot s&=v,\\
\dot v&=g-\frac{c'(s)i^2}{2m\,c(s)^2},\\
\dot i&=\frac{u-ri+\dfrac{c'(s)}{c(s)^2}iv}{D(i,s)}.
\end{aligned}}
$$

Equivalently, $\dot v=g+L_s'i^2/(2m)$ and
$D\dot i=u-ri-iL_s'v$, with

$$
L_s'=-\frac{c'}{c^2},\qquad
L_s''=\frac{2(c')^2-cc''}{c^3}.
$$

These follow from the manuscript's port-Hamiltonian equations by $p=mv$.
As a check, the equations give
$\dot\psi=u-ri$ and $m\dot v=mg+L_s'i^2/2$.

## Parameters

Physical parameters are from Table 1. Only the supplementary experiment applies
the voltage limits from §5.1.2.

| Quantity | Symbol | Value |
|---|---|---:|
| Mass | $m$ | $0.0859\ \mathrm{kg}$ |
| Gravitational acceleration | $g$ | $9.81\ \mathrm{m\,s^{-2}}$ |
| Resistance | $r$ | $2.12\ \Omega$ |
| Applied voltage limits | $u_{\min},u_{\max}$ | $0,\ 10\ \mathrm V$ |

Table 2 coefficients below must be evaluated with $i$ in amperes, $s$ in metres
and $L$ in henries. The source omits their individual units. The coefficients carry units that depend on the exponent. $q_4=1$ is the denominator normalization in Eq. (30a).

| $k$ | $p_k$ | $q_k$ | $a_k$ |
|---:|---:|---:|---:|
| 0 | $-0.0589$ | $-0.751$ | $55.7$ |
| 1 | $3.71$ | $68.0$ | $1.48\times10^4$ |
| 2 | $0.0162$ | $-1.74$ | $4.46\times10^4$ |
| 3 | $-0.432$ | $-6.84$ | $3.92\times10^7$ |
| 4 | $0.0615$ | $1$ (fixed) | — |

The simulated controller updates every $h=1\ \mathrm{ms}$ and holds the physical voltage constant between updates.

## Flat output and reconstruction

For the physical model take $y=s$. In [the controller design](../maglev/feedback_linearization.py)
we subtract the constant reference $s_*$, leaving all derivatives unchanged. States and
voltage are reconstructed from $y,\dot y,\ddot y,y^{(3)}$ as

$$
\begin{aligned}
s&=y,\qquad v=\dot y,\qquad
i=\sqrt{\frac{2m(\ddot y-g)}{L_s'(y)}},\\
u&=ri+iL_s'(y)\dot y+
\frac{D(i,y)}{L_s'(y)i}
\left(m y^{(3)}-\frac12L_s''(y)\dot y\,i^2\right).
\end{aligned}
$$

Indeed, for $h(x)=s$, the coefficient of $u$ in $y^{(3)}$ is
$L_gL_f^2h=L_s'i/(mD)\ne0$, giving relative degree three. The reconstruction
above follows from the model and was checked algebraically by substitution.

Use a noncontact operating domain with $s>0$, $i>0$, finite constitutive
functions, $D>0$ and $L_s'<0$. Reconstruction requires $\ddot y<g$. Verify the
reconstructed voltage against the chosen actuator limits. At $i=0$ this
flatness chart is singular.

**Fit limitation.** The tabulated $b(i)$ has a genuine positive zero at
$i\approx0.01104738\ \mathrm A$ (the numerator does not vanish there).
The fit therefore cannot be used as a globally physical constitutive law on
all $i\ge0$. The simulation stops if the current reaches or falls below this
pole, or if a constitutive condition fails.

For a fixed reference $s_*$, $v_*=0$,
$i_*=\sqrt{-2mg/L_s'(s_*)}$ and $u_*=ri_*$. For example, at $s_*=12\ \mathrm{mm}$
these coefficients give $i_*\approx2.203769\ \mathrm A$ and
$u_*\approx4.671990\ \mathrm V$. LQR/CLF regulation uses errors
$(s-s_*,v,i-i_*)$ and voltage deviation $u-u_*$.

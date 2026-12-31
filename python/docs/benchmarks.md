# Frozen pricing problem and benchmark contracts

The normalized variables are $s_i=S_i/K_0$, $x_i=\log(s_i)$, $\tau=T-t$, $u=V/K_0$, with $K_0=100$ and $T=1$. The normalized equation is $\partial_\tau u+\mathcal L u=0$, $u(0,x)=h(x)$, where $\mathcal L=rI-b^\top\nabla-\frac12 C:\nabla^2$. There is no finite spatial truncation or artificial Dirichlet boundary in the BRACE surface.

The code uses $r=0.03$ (see authoritative `research/legacy/models.py`), $\sigma_i=0.18+0.02((i-1)\bmod 8)$ and $q_i=0.005((i-1)\bmod 5)$, $\rho=0.65I+0.35\mathbf1\mathbf1^\top$, $C_{ij}=\sigma_i\rho_{ij}\sigma_j$, and $b_i=r-q_i-\sigma_i^2/2$. All strikes and weights are frozen:

| Public case | Legacy case | Payoff | K |
|---|---|---|---|
| F1 | F1 | $(s_1-K)_+$ | 1 |
| F2 | F2 | $(\exp(d^{-1}\sum_i x_i)-K)_+$ | 1 |
| F3 | F3 | $(d^{-1}\sum_i s_i-K)_+$ | 1 |
| F4 | F5 | $(\sum_i w_i s_i-K)_+$; $w_i=2/d$ for first half, $-2/d$ for second half; even d | 0.10 |
| F5 | F4 | $(\max_i s_i-K)_+$ | 1.35 |

F1/F2 have exact analytical prices. F3/F4 independent references use conditional scalar integration and randomized quasi-Monte Carlo (RQMC) of the remaining dimensions. F5 uses specialized full-covariance conditional factor/threshold quadrature. Finite quadrature and RQMC uncertainty are not certified exact price errors. F2 has a scalar effective exercise coordinate despite the full-dimensional operator.

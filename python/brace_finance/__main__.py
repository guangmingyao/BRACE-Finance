import argparse, os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from . import CONTRACTS, fit, make_model
import numpy as np

def main():
    p = argparse.ArgumentParser(description="Fit and evaluate BRACE-Finance with the manuscript benchmark identifiers.")
    p.add_argument("case", choices=CONTRACTS)
    p.add_argument("--dimension", type=int)
    p.add_argument("--seed", type=int, default=644)
    p.add_argument("--design", choices=["fixed", "transport"], default="fixed")
    a = p.parse_args()
    d = a.dimension or CONTRACTS[a.case][2][0]
    P = make_model(a.case, d)
    predict, rank = fit(a.case, d, a.seed, a.design)
    x = np.zeros((1,d)); t = np.array([0., .01, .05, .25, .5, 1.])
    y = predict(x, t)[0]
    print(f"{a.case}: {CONTRACTS[a.case][0]} | d={d}, K={P.strike}, rank={rank}, design={a.design}")
    print("tau       normalized price")
    for s,v in zip(t,y): print(f"{s:8.4f}   {v: .10e}")
    np.testing.assert_allclose(y[0], P.payoff(x)[0], atol=1e-12)
if __name__ == "__main__": main()

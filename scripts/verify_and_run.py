"""Offline checks, independent-batch diagnostics and zero-start policy training."""
import hashlib
import json
import math
import os
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(MPLCONFIGDIR=str(ROOT / ".cache/mpl"), OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", SOURCE_DATE_EPOCH="1797768000")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.special import ndtr, ndtri
from scipy.integrate import quad

SIZES = (4, 8, 16, 32, 64)
BATCHES = (4, 16, 32, 64, 256)
RHO, SIG, LAM = .65, .50, .35
EPISODES, REPS, STEPS, BTRAIN, ETA = 2**20, 128, 40, 16, .12
SEED = 836421
MODES = ("global", "self", "local", "fitted", "difference", "oracle")
COLORS = ("#ad4628", "#807873", "#12668b", "#974f8e", "#b47a09", "#007862")
LABELS = ("Global", "Self", "Selected ball", "Fitted Q", "Clamp", "Exact Q")


def rng(n, stream):
    return np.random.default_rng([SEED, n, stream])


def close(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def shell_sizes(n, degree):
    sizes = [1]
    while sum(sizes) < n:
        sizes.append(min(n-sum(sizes), degree*(degree-1)**(len(sizes)-1)))
    return np.array(sizes)


def rule(n, degree, rho, b, sigma=1., amplitude=1.):
    sizes = shell_sizes(n, degree)
    m = sizes.cumsum()
    depth = len(m)-1
    q = rho*rho
    c = b*amplitude**2*(1-q)*q/(degree*sigma**2)
    # Strictly profitable interior shells, with ties resolved toward smaller balls.
    k = min(depth-1, max(0, math.ceil(math.log(c)/math.log((degree-1)/q))))
    def risk(j):
        return sigma**2*m[j]/b + (amplitude**2*q**(j+1) if j < depth else 0.)
    # Compare neighbors too, to handle roundoff at integer log thresholds.
    candidates = sorted({max(0, k-1), k, min(k+1, depth-1), depth})
    return min(candidates, key=risk)


def focal_checks():
    u, s, a, q, m, b, h = sp.symbols("u s a q m b h", positive=True)
    close(float(ndtr(-1)), .15865525393145707)
    require(sp.simplify((a*q**(h+1))**2 - (a*q**h)**2
                        + a**2*q**(2*h)*(1-q**2)) == 0, "increment")
    require(sp.simplify(((u+a)**2-(u-a)**2)/(2*m*s**2)-2*a*u/(m*s**2)) == 0,
            "Gaussian likelihood")
    require(sp.simplify((s*sp.sqrt(m/b))**2 - s**2*m/b) == 0, "sample variance")
    grids = 0
    for n, d, rho in product((4, 5, 8, 17, 32, 64, 97), (2, 3, 4), (.25, .5, .65, .9)):
        if d >= n:
            continue
        sizes = shell_sizes(n, d)
        volumes = sizes.cumsum()
        depth = len(sizes)-1
        weights = rho**np.arange(depth+1)
        weights[:-1] *= 1-rho
        tail = np.r_[rho**np.arange(1, depth+1), 0.]
        close(1-weights.cumsum(), tail)
        for b in (1, 2, 4, 8, 13, 16, 32, 64, 100, 256, 1000, 10000):
            f = tail**2+volumes/b
            k = rule(n, d, rho, b)
            close(f[k], f.min())
            level = np.minimum(volumes/b, rho**(2*np.arange(depth+1))).max()
            require(level <= min(1, f.min())+1e-12 and min(1, f.min()) <= 2*level+1e-12,
                    "minimax sandwich")
            for j, v in enumerate(volumes):
                amp = min(rho**j, math.sqrt(v/b))
                close(amp**2, min(rho**(2*j), v/b))
                require(amp*math.sqrt(b/v) <= 1+1e-12, "testing distance")
                require(np.all(amp*np.maximum(1-volumes/v, 0) <= tail+1e-12), "tail")
            grids += 1
    require(rule(4, 2, .5, 16, .1) == 2 and rule(4, 2, .5, 16, 2) == 0, "noise")
    require(rule(8, 2, .5, 32, 1., 1.) == 1, "interior")
    # Exact ties at interior and endpoint.
    require(rule(16, 3, .5, 16) == 0 and rule(4, 3, .5, 12) == 0, "ties")
    sign = []
    for n in SIZES:
        z = -ndtri(.05)
        limit = math.ceil(n*z*z)
        p = ndtr(-math.sqrt(limit/n))
        require(p <= .05 < ndtr(-math.sqrt((limit-1)/n)), "integer threshold")
        close(quad(lambda x: math.exp(-.5*x*x)/math.sqrt(2*math.pi),
                   -np.inf, -math.sqrt(limit/n))[0], p)
        samples = rng(n, 9).normal(1, math.sqrt(n/limit), 200000)
        observed = float((samples < 0).mean())
        require(abs(observed-p) < .003, "sign error")
        sign.append(dict(n=n, batch=limit, exact=float(p), observed=observed))
    return dict(grid_cells=grids, gaussian_sign=sign)


def ring(n):
    d = np.minimum(np.arange(n), n-np.arange(n))
    w = RHO**d/np.bincount(d)[d]
    w[d < d.max()] *= 1-RHO
    kernel = np.array([np.roll(w, i) for i in range(n)])
    balls = (d <= np.arange(n//2+1)[:, None]).astype(float)
    c = balls @ kernel
    var = (c[:, 1:]**2).sum(1)+(SIG**2+LAM**2)*balls.sum(1)
    bias = np.r_[RHO**np.arange(1, n//2+1), 0.]
    close(c[:, 0], 1-bias)
    close(kernel.sum(0), 1)
    close(var[-1], n*(1+SIG**2+LAM**2)-1)
    require(np.all(np.diff(var) > 0), "ring variance")
    return kernel, balls, var, bias


def rewards(x, k):
    return x @ k.T+LAM*x*np.roll(x, -1, axis=-1)


def enumerate_checks():
    # Check a general return with two time steps and an independent noise bit.
    x = np.array(list(product([-1., 1.], repeat=5)))
    f = 3+x[:, 0]+2*x[:, 1]*x[:, 4]-x[:, 2]+4*x[:, 2]*x[:, 3]
    score = x[:, 0]+x[:, 2]
    coeff = {frozenset(np.where(mask)[0]): (f*x[:, mask].prod(1)).mean()
             for mask in map(np.array, product([True, False], repeat=5))}
    shifted = [sum(coeff[t ^ {i}] for i in (0, 2)) for t in coeff if t]
    close((score*f).var(), np.dot(shifted, shifted))
    close((score*f).mean(), coeff[frozenset({0})]+coeff[frozenset({2})])
    # Symbolic conditional variance for the three baseline choices.
    d, c, e = sp.symbols("d c e")
    for base, residual in ((0, c), (c, 0), (c-d, d), (c+e, -e)):
        y = [u*(c+u*d-base) for u in (-1, 1)]
        require(sp.expand(sum(y)/2-d) == 0 and
                sp.expand(sum((z-d)**2 for z in y)/2-residual**2) == 0, "baseline")
    for n in (4, 6, 8, 10):
        k, balls, var, bias = ring(n)
        x = np.array(list(product([-1., 1.], repeat=n)))
        y = rewards(x, k)
        samples = x[:, :1]*(y @ balls.T)
        close(samples.mean(0), 1-bias)
        close(samples.var(0)+SIG**2*balls.sum(1), var)
        minus, plus = x.copy(), x.copy()
        minus[:, 0], plus[:, 0] = -1, 1
        lo, hi = [rewards(t, k).sum(1) for t in (minus, plus)]
        for base, target in ((lo, 1+4*LAM**2), ((lo+hi)/2, 2*LAM**2)):
            g = x[:, 0]*(y.sum(1)-base)
            close([g.mean(), g.var()], [1, target])
        # Exact enumeration away from uniform for the training implementation.
        mu = np.linspace(-.4, .5, n)
        prob = ((1+x*mu)/2).prod(1)
        adv = (x-mu)*(1+LAM*(np.roll(x, 1, 1)+np.roll(x, -1, 1)))
        target = (1-mu**2)*(1+LAM*(np.roll(mu, 1)+np.roll(mu, -1)))
        close(prob @ ((x-mu)*adv), target)
        close(prob @ ((x-mu)*y.sum(1)[:, None]), target)
        close(prob @ y.sum(1), (mu+LAM*mu*np.roll(mu, 1)).sum())
    # Independent repeated trials with and without cross-time products.
    for h in (1, 2, 3):
        x = np.array(list(product([-1., 1.], repeat=3*h))).reshape(-1, h, 3)
        z = x[:, :, 0]
        total = x.sum(2)
        close((z*total).mean(1).var(), 2/h)
        close((z.sum(1)*total.mean(1)).var(), 3+(h-2)/h)


def extra_checks():
    """Check examples, the pilot estimator, sign reversal and budget inversions."""
    # Exact Gaussian first two moments via a symmetric quadrature for quadratic losses.
    h = np.array([1-RHO, RHO*(1-RHO)/2, RHO**2, RHO*(1-RHO)/2])
    grid = np.array(list(product((-1., 1.), repeat=5)))
    x, z = grid[:, :1], grid[:, 1:]
    y = x*h+z
    balls = ring(4)[1]
    credit = x*(y @ balls.T)
    close(((credit-1)**2).mean(0), np.array([RHO**2, RHO**4, 0])+balls.sum(1))
    close(((credit-credit.mean(0))**2).mean(0), balls.sum(1))
    close((x*(y.sum(1, keepdims=True)-z.sum(1, keepdims=True))).var(), 0)
    close((x*(x+4*z[:, :1])).var(), 16)
    close((x*(x+z.sum(1, keepdims=True))).var(), 4)
    close((x*(x+1)).var(), 1)
    close((x*(x*z[:, :1])).mean(), 0)
    require(1-RHO > 0 > 1-2*RHO, "tail sign reversal")
    # Independent pilot rollouts, with paired cross-products excluding the diagonal.
    pairs = np.array(list(product(range(len(x)), repeat=2)))
    dropped = (credit[:, -1]-credit[:, 0])[pairs]
    close(dropped.prod(1).mean(), RHO**2)
    close(credit[:, 0][pairs].var(axis=1, ddof=1).mean(), 1)
    # Match the Gaussian testing lower bound on an actual vector of ball observations.
    random = rng(16, 10)
    volume, batch = 5, 64
    a = min(RHO**2, math.sqrt(volume/batch))
    observed = random.normal(a/volume, 1/math.sqrt(batch), (100000, volume))
    err = (observed.sum(1) < 0).mean()
    close(err, ndtr(-a*math.sqrt(batch/volume)), .004)
    close(2/ndtr(-1), 12.61, .001)
    # A non-unit signal and arbitrary edge signs in the global score formula.
    x = grid[:, :4]
    coeff = np.array([.8, -1.3, 2., .7])
    f = x @ coeff + .4*x[:, 0]*x[:, 1] - .1*x[:, 1]*x[:, 2] + .3*grid[:, 4]
    v = coeff[1:] @ coeff[1:]+.4**2+.1**2+.3**2
    close([(f*x[:, 0]).mean(), (f*x[:, 0]).var()], [coeff[0], v])
    b = math.ceil(v/(.2*coeff[0])**2)
    require(v/b <= (.2*coeff[0])**2 < v/(b-1), "relative risk threshold")
    _, _, var, bias = ring(64)
    budget = [max(1, math.ceil(v/(.1-t*t))) if t*t < .1 else None
              for v, t in zip(var, bias)]
    best = min((v, i) for i, v in enumerate(budget) if v is not None)
    require(best == (92, 3) and budget[-1] == 869 and math.ceil(2*LAM**2/.1) == 3,
            "budget examples")
    require(np.min(var/91+bias**2) > .1 >= np.min(var/92+bias**2), "inverse frontier")
    return dict(spatial_test_error=float(err), ring_mse_target=.1, ring_budgets=budget)


def diagnostics(n):
    random = rng(n, 1)
    k, balls, var, bias = ring(n)
    m = len(var)
    acc = np.zeros((len(BATCHES), 2, m))
    moments = np.zeros((2, 3))
    chunk = 8192
    for _ in range(EPISODES//chunk):
        x = 2.*random.integers(2, size=(chunk, n))-1
        y = rewards(x, k)+SIG*random.normal(size=x.shape)
        local = x[:, :1]*(y @ balls.T)
        slope = 1+LAM*(x[:, 1]+x[:, -1])
        g = np.column_stack([local[:, -1], (1+x[:, 0])*slope, slope])
        moments += np.stack([g.sum(0), (g*g).sum(0)])
        for j, b in enumerate(BATCHES):
            loss = (local.reshape(-1, b, m).mean(1)-1)**2
            acc[j] += np.stack([loss.sum(0), (loss*loss).sum(0)])
    means, seconds = moments/EPISODES
    snr = means**2/(seconds-means**2)
    exact = 1/np.array([var[-1], 1+4*LAM**2, 2*LAM**2])
    require(np.max(abs(snr/exact-1)) < .06, "SNR calibration")
    cells = []
    for j, b in enumerate(BATCHES):
        count = EPISODES//b
        mse, fourth = acc[j]/count
        se = np.sqrt((fourth-mse*mse)/(count-1))
        risk = bias**2+var/b
        r = int(risk.argmin())
        for t in range(m):
            if t != r:
                require(b*(bias[r]**2-bias[t]**2) <= var[t]-var[r]+1e-10, "pairwise radius")
        require(np.all(abs(risk-mse) < 6*se), "frontier calibration")
        cells.append(dict(batch=b, selected=r, empirical=int(mse.argmin()), risk=risk.tolist(),
                          observed=mse.tolist(), se=se.tolist()))
    return dict(n=n, snr=snr.tolist(), prediction=exact.tolist(), frontier=cells,
                variance=var.tolist(), omitted=bias.tolist())


def train(n):
    k, balls, var, bias = ring(n)
    r = int((bias*bias+var/BTRAIN).argmin())
    neighborhood = np.array([np.roll(balls[r], i) for i in range(n)])
    signs = 2*rng(n, 2).integers(2, size=n)-1
    runs = {}
    for mode in MODES:
        random = rng(n, 3)
        theta = np.zeros((REPS, 1, n))
        linear = np.zeros_like(theta)
        edge = np.zeros_like(theta)
        curve = []
        for t in range(STEPS+1):
            mu = np.tanh(theta)
            aligned = mu[:, 0]*signs
            curve.append((aligned+LAM*aligned*np.roll(aligned, 1, 1)).mean(1)/(1+LAM))
            if t == STEPS:
                break
            a = 2.*(random.random((REPS, BTRAIN, n)) < (1+mu)/2)-1
            x = a*signs
            y = rewards(x, k)+SIG*random.normal(size=x.shape)
            score = a-mu
            if mode in ("global", "self", "local"):
                reward = {"self": lambda: y, "global": lambda: y.sum(2, keepdims=True),
                          "local": lambda: y @ neighborhood.T}[mode]()
                adv = reward if t == 0 else (reward-reward.mean(1, keepdims=True))*BTRAIN/(BTRAIN-1)
            elif mode == "fitted":
                # Only past fitted parameters enter this update. No access to task signs.
                pair = a*np.roll(a, -1, 2)
                pred = (linear*a+edge*pair).sum(2, keepdims=True)
                slope = linear+edge*np.roll(a, -1, 2)+np.roll(edge*a, 1, 2)
                adv = slope*score
                error = y.sum(2, keepdims=True)-pred
                error -= error.mean(1, keepdims=True)
                rate = .6/(1+2*n/BTRAIN)
                linear += rate*(error*a).mean(1, keepdims=True)
                edge += rate*(error*pair).mean(1, keepdims=True)
            else:
                slope = signs*(1+LAM*(np.roll(x, 1, 2)+np.roll(x, -1, 2)))
                adv = slope*(a+1 if mode == "difference" else score)
            theta = np.clip(theta+ETA*(score*adv).mean(1, keepdims=True), -3., 3.)
        runs[mode] = np.array(curve)
    stats = {}
    for mode, y in runs.items():
        require(np.isfinite(y).all() and np.max(abs(y)) <= 1 and np.all(y[0] == 0), "training")
        stats[mode] = dict(mean=y.mean(1).tolist(), se=(y.std(1, ddof=1)/np.sqrt(REPS)).tolist(),
                           final=y[-1].tolist(), paired_gain_over_global=(y[-1]-runs["global"][-1]).mean().item())
    return dict(n=n, selected=r, signs=signs.tolist(), curves=stats)


def figures(report):
    mpl.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                         "pdf.fonttype": 42, "axes.titlelocation": "left",
                         "axes.titleweight": "bold", "axes.labelcolor": "#253849",
                         "axes.edgecolor": "#8093a0", "lines.linewidth": 1.7})
    def save(fig, name):
        fig.savefig("figures/"+name+".pdf", metadata={"Creator": "Matplotlib", "Author": "Ronak Patel (Avon Labs)"})
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.86), layout="constrained")
    ax, bx = axes
    rows = report["diagnostics"]
    for j, idx in enumerate((0, 4, 5)):
        ax.loglog(SIZES, [d["prediction"][j] for d in rows], color=COLORS[idx], label=LABELS[idx])
        ax.scatter(SIZES, [d["snr"][j] for d in rows], marker="os^"[j], s=21,
                   edgecolor=COLORS[idx], facecolor="white", zorder=3)
    ax.set(title="A   Signal at initialization", xlabel="Agents", ylabel="Squared SNR")
    ax.set_xticks(SIZES, list(map(str, SIZES)))
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(.98, .43))
    for j, idx in enumerate((0, 2, 4)):
        d = rows[-1]["frontier"][idx]
        c = COLORS[[0, 2, 5][j]]
        bx.semilogy(range(10), d["risk"][:10], color=c, label="B = "+str(d["batch"]))
        bx.scatter(range(10), d["observed"][:10], edgecolor=c, facecolor="white", s=16, zorder=3)
        r = d["selected"]
        bx.scatter(r, d["risk"][r], color=c, marker="D", s=32, zorder=4)
    bx.set(title="B   Radius choice at 64 agents", xlabel="Radius (hops)", ylabel="Gradient MSE")
    bx.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(.01, .86))
    for a in axes:
        a.grid(axis="y", alpha=.2)
    save(fig, "frontier")
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 3.02))
    fig.subplots_adjust(left=.105, right=.975, top=.9, bottom=.33, wspace=.29)
    for ax, row in zip(axes, [report["training"][1], report["training"][-1]]):
        for mode, color, label, ls in zip(MODES, COLORS, LABELS, ["-", ":", "-", "--", "-.", "--"]):
            curve = row["curves"][mode]
            t = np.arange(STEPS+1)
            y, spread = np.array(curve["mean"]), 2*np.array(curve["se"])
            ax.fill_between(t, y-spread, y+spread, alpha=.15, color=color)
            ax.plot(t, y, ls, color=color, label=label)
        ax.set(xlabel="Policy updates", title=str(row["n"])+" agents", ylim=(0, 1), xlim=(0, STEPS))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Fraction of optimum")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(.5, -.005))
    save(fig, "training")


def manifest():
    files = [Path(".gitignore"), Path("README.md"), Path(__file__)]
    for folder in ("data", "figures", "paper"):
        files.extend(p for p in Path(folder).iterdir() if p.suffix in (".tex", ".json", ".pdf"))
    names = sorted(p.resolve().relative_to(ROOT) for p in files if p.is_file())
    Path("SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}\n" for p in names))


def main():
    for path in ("data", "figures"):
        Path(path).mkdir(exist_ok=True)
    checks = focal_checks()
    enumerate_checks()
    checks.update(extra_checks())
    report = dict(seed=SEED, rho=RHO, sigma=SIG, coupling=LAM, episodes_per_size=EPISODES,
                  training_batch=BTRAIN, steps=STEPS, replicates=REPS, learning_rate=ETA,
                  snr_order=["global", "difference", "oracle"], checks=checks,
                  diagnostics=[diagnostics(n) for n in SIZES], training=[train(n) for n in SIZES])
    cells = [c for row in report["diagnostics"] for c in row["frontier"]]
    wins = sum(c["selected"] == c["empirical"] for c in cells)
    report["radius_matches"] = wins
    report["max_standardized_mse_discrepancy"] = max(
        abs(x-y)/s for c in cells for x, y, s in zip(c["observed"], c["risk"], c["se"]))
    paper = Path("paper/main.tex")
    if paper.exists():
        source = paper.read_text()
        for d, t in zip(report["diagnostics"], report["training"]):
            row = [str(d["n"]), format(d["prediction"][0], ".5f")[1:], format(d["snr"][0], ".5f")[1:]]
            row.extend(str(c["selected"]) for c in d["frontier"])
            train_row = [str(d["n"])] + [format(t["curves"][m]["mean"][-1], ".4f")[1:] for m in MODES]
            for values in (row, train_row):
                require(" & ".join(values) in " ".join(source.split()), "table mismatch "+str(values))
        require(wins == 25 and report["max_standardized_mse_discrepancy"] < 2.48,
                "reported calibration")
    print(f"Passed checks. Empirical radius matches: {wins} / {len(cells)}")
    Path("data/results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    figures(report)
    manifest()


if __name__ == "__main__":
    main()

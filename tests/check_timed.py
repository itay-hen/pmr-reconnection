"""Compare the timed block heat bath of direct/words/timed.hpp with exact traces.

    python3 tests/check_timed.py [seeds]

Small sign-free models are sampled with the ordinary steps, with --timed and, where the heat bath alone is
irreducible, with --timed-only. Models with complex amplitudes from examples.py are checked through their
phase-weighted ratios. The mean conditional probability of every connection must equal
eta_k Z_k / sum_j eta_j Z_j, and the mean word length must equal d ln(sum_k eta_k Z_k) / d ln(gamma) for
K = K_0 + gamma * (hops). Z_k is obtained by summing products of matrix elements of exp(beta K) over all
roots with the legs glued as the connection prescribes. A case passes within 4.5 standard errors (seed scatter).
"""
import io, itertools, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def parse(text):
    t = text.split(); p = 0
    def take(n=1):
        nonlocal p; out = t[p:p + n]; p += n; return out
    n, alpha = map(int, take(2)); beta = float(take()[0]); nt, ns = map(int, take(2)); dim = list(map(int, take(n)))
    terms = []
    for _ in range(nt):
        l, g = map(int, take(2)); sites = list(map(int, take(l))); shift = list(map(int, take(l)))
        size = int(np.prod([dim[i] for i in sites])); raw = list(map(float, take(2 * size)))
        terms.append((g, sites, shift, np.array(raw[0::2]) + 1j * np.array(raw[1::2])))
    cons = []
    for _ in range(ns):
        b = float(take()[0]); count = int(take()[0])
        if count == -1: pi = [list(map(int, take(alpha))) for _ in range(n)]
        else:
            inside = set(map(int, take(count)))
            pi = [[(r + 1) % alpha for r in range(alpha)] if i in inside else list(range(alpha)) for i in range(n)]
        cons.append((b, pi))
    assert p == len(t)
    return n, alpha, beta, dim, terms, cons

def matrices(n, dim, terms):
    states = list(itertools.product(*[range(d) for d in dim])); index = {s: k for k, s in enumerate(states)}
    K0 = np.zeros((len(states),) * 2, complex); V = np.zeros_like(K0)
    for g, sites, shift, amp in terms:
        for s in states:
            idx = 0
            for i in sites: idx = idx * dim[i] + s[i]
            y = list(s)
            for i, h in zip(sites, shift): y[i] = (y[i] + h) % dim[i]
            (K0 if g == -1 else V)[index[tuple(y)], index[s]] += amp[idx]       # amplitude at the departure state
    return states, index, K0, V

def traces(model, gamma=1.0):
    n, alpha, beta, dim, terms, cons = model; states, index, K0, V = matrices(n, dim, terms)
    K = K0 + gamma * V; assert np.allclose(K, K.conj().T) and np.all(V.real >= 0) and np.allclose(V.imag, 0)
    e, v = np.linalg.eigh(K); G = ((v * np.exp(beta * e)) @ v.conj().T).real
    out = []
    for b, pi in cons:
        z = 0.0
        for ins in itertools.product(range(len(states)), repeat=alpha):
            w = 1.0
            for r in range(alpha):
                leg = tuple(states[ins[pi[i][r]]][i] for i in range(n))     # the outgoing leg of copy r enters copy pi_i(r)
                w *= G[index[leg], ins[r]]
            z += w
        out.append(np.exp(b) * z)
    return np.array(out)

def run(exe, name, text, flags, seeds, steps=(4000, 200, 2000)):
    model = parse(text); z = traces(model); ref = list(z / z.sum())
    h = 1e-4; ref.append((np.log(traces(model, 1 + h).sum()) - np.log(traces(model, 1 - h).sum())) / (2 * h))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'model.txt'; f.write_text(text)
        def one(s):
            r = subprocess.run([exe, str(f), *map(str, steps), str(1000 + s), *flags], capture_output=True, text=True, check=True)
            rows = np.loadtxt(io.StringIO(r.stdout), delimiter=',', skiprows=1); m = rows.mean(0)
            return list(m[3::3]) + [m[2]], r.stderr.strip()
        with ThreadPoolExecutor(min(seeds, os.cpu_count() or 1)) as ex: res = list(ex.map(one, range(seeds)))
    a = np.array([r[0] for r in res]); mean = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a)); zs = (mean - ref) / np.where(se > 0, se, 1)
    ok = bool(np.all(abs(zs) < 4.5))
    print('%s  %-34s %-13s max|z| %.2f over %d values   %s' % ('PASS' if ok else 'FAIL', name, ' '.join(flags) or 'ordinary', abs(zs).max(), len(zs), res[0][1]))
    if not ok or os.environ.get('VERBOSE'):
        for k in range(len(ref)): print('    %-4s %.6f +- %.6f   exact %.6f   z %+.2f' % ('q' if k == len(ref) - 1 else 'p%d' % k, mean[k], se[k], ref[k], zs[k]))
    sys.stdout.flush(); return ok

# Three qubits, single-site flips, two copies; cuts {}, {0}, {0,1}, {1,2}.
FLIPS = """3 2 0.9 5 4
2 2 2
2 -1 0 1 0 0  0.7 0 -0.7 0 -0.7 0 0.7 0
2 -1 1 2 0 0  -0.4 0 0.4 0 0.4 0 -0.4 0
1 0 0 1  0.8 0 0.8 0
1 1 1 1  0.5 0 0.5 0
1 2 2 1  0.9 0 0.9 0
0 0
0.4 1 0
0.9 2 0 1
0.7 2 1 2
"""
# Pair hops with a field and one controlled single-site flip; three copies, one custom connection.
PAIRS = """3 3 0.6 6 4
2 2 2
2 -1 0 1 0 0  0.5 0 -0.5 0 -0.5 0 0.5 0
1 -1 2 0  0.3 0 -0.3 0
2 0 0 1 1 1  0.6 0 0.6 0 0.6 0 0.6 0
2 1 1 2 1 1  0.4 0 0.4 0 0.4 0 0.4 0
2 2 0 2 1 1  0.3 0 0.3 0 0.3 0 0.3 0
2 3 1 2 0 1  0.5 0 0.5 0 0.2 0 0.2 0
0 0
0.8 1 1
1.2 2 0 1
1.0 -1 1 2 0  0 1 2  1 0 2
"""
# A qubit and a qutrit: the qutrit hops both ways, controlled by the qubit; the qubit flips, also controlled.
QUTRIT = """2 2 0.8 5 4
2 3
2 -1 0 1 0 0  0.6 0 -0.2 0 -0.4 0 -0.3 0 0.5 0 0.1 0
2 0 0 1 0 1  0.5 0 0.3 0 0.4 0 0.2 0 0.6 0 0.35 0
2 0 0 1 0 2  0.4 0 0.5 0 0.3 0 0.35 0 0.2 0 0.6 0
1 1 0 1  0.45 0 0.45 0
2 2 0 1 1 0  0.25 0 0.15 0 0.2 0 0.25 0 0.15 0 0.2 0
0 0
0.5 1 0
0.2 1 1
1.1 2 0 1
"""

def signed(exe, tag, flags, seeds, steps=(4000, 200, 2000)):
    """Complex amplitudes: the phase-weighted ratios re_k / re_0 must equal eta_k Z_k / (eta_0 Z_0)."""
    path = ROOT / 'build' / 'models' / (tag + '.txt'); model = parse(path.read_text())
    n, alpha, beta, dim, terms, cons = model; states, index, K0, V = matrices(n, dim, terms)
    K = K0 + V; assert np.allclose(K, K.conj().T)
    e, v = np.linalg.eigh(K); G = (v * np.exp(beta * e)) @ v.conj().T; z = []
    for b, pi in cons:
        t = 0j
        for ins in itertools.product(range(len(states)), repeat=alpha):
            w = 1 + 0j
            for r in range(alpha): w *= G[index[tuple(states[ins[pi[i][r]]][i] for i in range(n))], ins[r]]
            t += w
        z.append(np.exp(b) * t)
    ref = (np.array(z[1:]) / z[0]).real
    def one(s):
        r = subprocess.run([exe, str(path), *map(str, steps), str(500 + s), *flags], capture_output=True, text=True, check=True)
        re = np.loadtxt(io.StringIO(r.stdout), delimiter=',', skiprows=1).mean(0)[4::3]
        return re[1:] / re[0]
    with ThreadPoolExecutor(min(seeds, os.cpu_count() or 1)) as ex: a = np.array(list(ex.map(one, range(seeds))))
    zs = (a.mean(0) - ref) / (a.std(0, ddof=1) / np.sqrt(seeds)); ok = bool(np.all(abs(zs) < 4.5))
    print('%s  %-34s %-13s max|z| %.2f over %d signed ratios' % ('PASS' if ok else 'FAIL', tag + ' (complex)', ' '.join(flags) or 'ordinary', abs(zs).max(), len(zs)))
    sys.stdout.flush(); return ok

if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    build = ROOT / 'build'; build.mkdir(exist_ok=True); exe = str(build / 'direct')
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', '-w', str(ROOT / 'direct/words/direct.cpp'), '-o', exe], check=True)
    bad = 0
    for name, text, modes in (('three qubits, single flips', FLIPS, ([], ['--timed'], ['--timed-only'])),
                              ('pair hops, three copies, custom', PAIRS, ([], ['--timed'], ['--timed-only'])),
                              ('qubit and qutrit', QUTRIT, ([], ['--timed'], ['--timed-only']))):
        for flags in modes: bad += not run(exe, name, text, flags, seeds)
    # The stand-alone mode is omitted here: these models have three-site hops, which no block creates.
    subprocess.run([sys.executable, str(ROOT / 'direct/words/examples.py'), str(build / 'models')], check=True, stdout=subprocess.DEVNULL)
    for tag in ('mixed2', 'flux'):
        if tag == 'flux' and seeds < 12: continue                     # 46,656 root tuples per connection
        for flags in ([], ['--timed']): bad += not signed(exe, tag, flags, max(seeds, 8))
    print('all cases passed' if not bad else '%d case(s) FAILED' % bad); sys.exit(1 if bad else 0)

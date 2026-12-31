"""Compare the spin-flip cluster heat bath of direct/words/flip.hpp with exact traces.

    python3 tests/check_flip.py [seeds]

Models, exact values and the pass criterion (4.5 standard errors, seed scatter) are those of check_timed.py.
--flip adds the update to the ordinary steps; --flip-only uses it alone where every hop is a single-site flip.
"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_timed import ROOT, run, signed, FLIPS, PAIRS, QUTRIT

# Three qubits, three copies: a field, bonds of both signs, a general three-site diagonal table, single-site flips;
# cuts {}, {0}, {0,1} and one custom connection.
THREE = """3 3 0.7 7 4
2 2 2
1 -1 0 0  0.3 0 -0.3 0
2 -1 0 1 0 0  0.6 0 -0.6 0 -0.6 0 0.6 0
2 -1 1 2 0 0  -0.5 0 0.5 0 0.5 0 -0.5 0
3 -1 0 1 2 0 0 0  0.4 0 -0.1 0 0.2 0 -0.35 0 -0.25 0 0.3 0 0.05 0 -0.45 0
1 0 0 1  0.7 0 0.7 0
1 1 1 1  0.5 0 0.5 0
1 2 2 1  0.8 0 0.8 0
0 0
0.4 1 0
0.9 2 0 1
1.0 -1 1 2 0  0 1 2  1 0 2
"""
# The same with a pair hop whose amplitude depends on the third site and a single-site flip of varying modulus.
PINNED = THREE.replace("3 3 0.7 7 4", "3 3 0.7 9 4").replace("0 0\n0.4 1 0",
    "3 3 0 1 2 1 1 0  0.3 0 0.15 0 0.3 0 0.15 0 0.3 0 0.15 0 0.3 0 0.15 0\n2 4 2 0 1 0  0.2 0 0.35 0 0.2 0 0.35 0\n0 0\n0.4 1 0")

if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    build = ROOT / 'build'; build.mkdir(exist_ok=True); exe = str(build / 'direct')
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', '-w', str(ROOT / 'direct/words/direct.cpp'), '-o', exe], check=True)
    bad = 0
    for name, text, modes in (('three qubits, single flips', FLIPS, (['--flip'], ['--flip-only'])),
                              ('three qubits, three copies, custom', THREE, ([], ['--flip'], ['--flip-only'])),
                              ('the same with pinned hops', PINNED, ([], ['--flip'], ['--flip', '--timed'])),
                              ('qubit and qutrit', QUTRIT, (['--flip'],))):
        for flags in modes: bad += not run(exe, name, text, flags, seeds)
    subprocess.run([sys.executable, str(ROOT / 'direct/words/examples.py'), str(build / 'models')], check=True, stdout=subprocess.DEVNULL)
    for tag in ('mixed2', 'flux'):
        if tag == 'flux' and seeds < 12: continue                     # 46,656 root tuples per connection
        bad += not signed(exe, tag, ['--flip'], max(seeds, 8))
    # refusals: no single-site flip of constant modulus; --flip-only with other hops
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for text, flag, what in ((PAIRS, '--flip', 'model without a cut hop'), (PINNED, '--flip-only', '--flip-only with pinned hops')):
            f = Path(d) / 'm.txt'; f.write_text(text)
            r = subprocess.run([exe, str(f), '1', '1', '1', '1', flag], capture_output=True, text=True)
            ok = r.returncode != 0; bad += not ok; print('%s  %s is refused' % ('PASS' if ok else 'FAIL', what))
    print('all cases passed' if not bad else '%d case(s) FAILED' % bad); sys.exit(1 if bad else 0)

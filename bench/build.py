"""Build a temporary, instrumented copy of the pinned upstream MPI driver."""
from pathlib import Path
import os, subprocess as sp, re, argparse
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
SIZES={4:(2,[0,1]),6:(3,[0,1,3]),9:(3,[0,1,3,4])}
GRID=[(n,b) for n in SIZES for b in (.3,.5,1.)]
BASE='73f924bd8168cad082e899b975bef3a932e1a931'

def bonds(n):
    w=SIZES[n][0]
    return [(i,j) for i in range(n) for j in range(i+1,n)
            if (j==i+w or (j==i+1 and j//w==i//w))]

def inputs(n,b):
    # Conjugate by Y on one sublattice. Then K has equal-bit diagonal
    # contributions (+1 on equal, -1 on unequal) and equal-bit pair hops.
    lines=[]
    for k,(i,j) in enumerate(bonds(n)):
        lines.extend([f'2 -1 {i} {j} 0 0 1 0 -1 0 -1 0 1 0',
                      f'2 {k} {i} {j} 1 1 2 0 0 0 0 0 2 0'])
    A=SIZES[n][1]
    header=[f'{n} 2 {b} {len(lines)} {len(A)+1}', ' '.join(['2']*n)]
    for j in range(len(A)+1):lines.append(' '.join(map(str,[.35*j,j,*A[:j]])))
    return '\n'.join(header+lines)+'\n'

def once(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)

def build(base,out,ns,rungs,stride,warm,records):
    out.mkdir(parents=True,exist_ok=True)
    def source(name):
        return sp.check_output(['git','-C',str(base),'show',BASE+':'+name]).decode()
    (out/'prepare.cpp').write_text(source('prepare.cpp'))
    sp.run([os.getenv('CXX','c++'),'-O3','-std=c++17','prepare.cpp','-o','prepare'],cwd=out,check=True)
    def compile_size(n):
        folder=out/str(n)
        folder.mkdir(exist_ok=True)
        for name in ['divdiff.hpp','replica.hpp','mbar_common.hpp']:
            (folder/name).write_text(source(name))
        main=once(source('mainQMC.hpp'),'rng_seed = rd();','rng_seed = std::stoul(std::getenv("PT_SEED"));')
        (folder/'mainQMC.hpp').write_text(main)
        A=sum(1<<i for i in SIZES[n][1])
        params=source('parameters.hpp')
        for key,value in dict(Beta='(std::atof(std::getenv("PT_BETA")))',MBAR_ALPHA=2,
                MBAR_N_BETA=rungs,MBAR_T_EQUIL=warm,MBAR_N_SAMPLES=records,MBAR_N_BOOT=2,
                SUBSYSTEM_A_MASK=f'"{A:0{n}b}"',SUBSYSTEM_B_MASK=f'"{(1<<n)-1-A:0{n}b}"').items():
            params,count=re.subn('^#define\\s+'+key+r'\s+\S+',f'#define {key} {value}',params,flags=re.M)
            assert count==1
        (folder/'parameters.hpp').write_text(params)
        h='\n'.join(f'1.0 {i+1} {ax} {j+1} {ax}' for ax in 'XYZ' for i,j in bonds(n))
        if n==9:
            assert h.strip()==source('H32.txt').strip()
            (folder/'hamiltonian.hpp').write_text(source('hamiltonian.hpp'))
        (folder/'model.txt').write_text(h)
        if n!=9:sp.run([out/'prepare','model.txt'],cwd=folder,check=True)
        for b in (.3,.5,1.):(folder/f'{b}.txt').write_text(inputs(n,b))
        # Time from main after MPI setup, excluding optional prefix diagnostics
        # and bootstrap. No changes in updates, exchanges, weights or MBAR.
        s=source('mbarpt_mpi.cpp')
        s=once(s,'#include "mbar_common.hpp"','#include "mbar_common.hpp"\nstatic double excluded=0;')
        s=once(s,'double wall_start = (double)clock()', 'double bench0=MPI_Wtime(); double wall_start = (double)clock()')
        s=once(s,'long long pt_round_trips = 0,','long long warmtrips=0; long long pt_round_trips = 0,')
        s=once(s,'if (r0->pt_label == 1 && diag_count_pairs)', 'if (r0->pt_label==1 && !diag_count_pairs) ++warmtrips;\n            if (r0->pt_label == 1 && diag_count_pairs)')
        s=once(s,'int S_local = K_local * N_SAMPLES;', 'std::cout << "WARM_TRIPS " << warmtrips << std::endl;\n    int S_local = K_local * N_SAMPLES;')
        p=s.index('// ── DIAGNOSTIC [erratic-deviation')
        s=s[:p]+'double diag0=MPI_Wtime();\n    '+s[p:]
        s=once(s,'int S_eff_local = K_local * Nk_eff;','excluded+=MPI_Wtime()-diag0;\n    int S_eff_local = K_local * Nk_eff;')
        s=once(s,'BlockBootstrapPlan bp = plan_block_bootstrap','double boot0=MPI_Wtime(); BlockBootstrapPlan bp = plan_block_bootstrap')
        s=once(s,'double log_Z_alpha_target = log_Z_anchor + f[0];','excluded+=MPI_Wtime()-boot0;\n    double log_Z_alpha_target = log_Z_anchor + f[0];')
        s=once(s,'double wall_end = (double)clock()', 'std::cout << std::setprecision(17) << "BENCH_RESULT " << S_alpha << " " << MPI_Wtime()-bench0-excluded << " " << excluded << std::endl;\n        double wall_end = (double)clock()')
        (folder/'mbarpt_mpi.cpp').write_text(s)
        with open(folder/'compile.log','w') as f:
            sp.run([os.getenv('MPICXX','mpicxx'),'-std=c++17','-O3','-DSEGMENT_EXCHANGE_MAX_ATTEMPTS=1',
                     f'-DMBAR_FIXED_STRIDE_FACTOR={stride}','mbarpt_mpi.cpp','-o','pt'],cwd=folder,stdout=f,stderr=f,check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(compile_size,ns))
    (out/'settings.txt').write_text(f'{rungs} {stride} {warm} {records}\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--sizes',type=int,nargs='+',default=list(SIZES))
    parser.add_argument('--settings',type=int,nargs=4,default=[8,1,1600,192])
    a=parser.parse_args()
    build(a.base.resolve(),a.out.resolve(),a.sizes,*a.settings)

"""Simulations of the paper: model, alpha, beta, subsystems, runs, sweeps, first seed, options"""
import models as M
pre=lambda ks:[()]+[tuple(range(k)) for k in ks]
five=[(),(1,),(1,3),(0,2),(0,1,3),(0,1,2,3)]
paper={}
for a in(2,3,4):paper[f'ring_a{a}']=(M.mixed(4,.48),a,1.5,five,24,40000,1000000*a,[])
paper['eight']=(M.mixed(8,.48),3,.75,five,24,30000,5000000,[])
paper['eight_noswap']=(M.mixed(8,.48),3,.75,five,24,30000,6000000,['--no-swaps'])
for a in(2,3):
    paper[f'square_a{a}']=(M.heisenberg(4,4),a,1.,[(),(0,1,4,5),tuple(range(4)),tuple(range(8))],16,12000,10000000*a,[])
    paper[f'alt16_a{a}']=(M.alternating(16),a,2.,[(),tuple(range(8)),tuple(range(8,16)),tuple(range(16))],32,25000,10000000*a+1000000,[])
    paper[f'alt32_a{a}']=(M.alternating(32),a,1.,pre([8,16,24,32]),16,10000,10000000*a+2000000,[])
    paper[f'ising64_a{a}']=(M.ising(64,1.),a,1.,pre([8,16,32]),16,4000,10000000*a+3000000,[])
for a in(2,3):paper[f'lattice_a{a}']=(M.heisenberg(4,4),a,.5,[(),(0,1,4,5),tuple(range(4)),tuple(range(8))],32,40000,10000000*a+4000000,[])
paper['alt16_a3_noswap']=(M.alternating(16),3,2.,[(),tuple(range(8)),tuple(range(8,16)),tuple(range(16))],16,25000,35000000,['--no-swaps'])
del paper['square_a3']
# further independent series: subsystem number, first seed, runs
more={'lattice_a2':[(3,77000000,32),(3,79000000,160)]}

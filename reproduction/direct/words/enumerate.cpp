// Deterministic small-model check of PMR weights before any Markov steps.
#include "pmr.hpp"
#include <iostream>
#include <iomanip>
using namespace pmr;
int main(int argc,char** argv) {
    require(argc==3,"Usage: enumerate input max_order");
    std::ifstream in(argv[1]); Model m(in);
    int depth=std::stoi(argv[2]);
    Word w; w.root.resize(m.n*m.alpha);
    std::vector<C> sums(m.subsets.size()),correction(sums.size());
    auto visit=[&](auto&& self,double scale)->void {
        auto s=m.score(w);
        if(s.log_total!=neg_inf) for(size_t k=0;k<sums.size();++k) {
            // Compensate the sum over many roots and high orders.
            C term=scale*std::exp(s.log_total-m.log_bias[k])*s.prob[k]*s.phase[k];
            C diff=term-correction[k], next=sums[k]+diff;
            correction[k]=(next-sums[k])-diff;
            sums[k]=next;
        }
        if(int(w.hops.size())==depth)return;
        for(int r=0;r<m.alpha;++r)for(int t=0;t<int(m.hop.size());++t) {
            w.hops.push_back({r,t});
            self(self,scale*m.beta*m.hop[t].rate/w.hops.size());
            w.hops.pop_back();
        }
    };
    auto roots=[&](auto&& self,int j)->void {
        if(j==int(w.root.size())){visit(visit,1.);return;}
        for(int x=0;x<m.dim[j%m.n];++x) {w.root[j]=x;self(self,j+1);}
    };
    roots(roots,0);
    for(C z:sums) std::cout<<std::setprecision(17)<<z.real()<<" "<<z.imag()<<"\n";
}

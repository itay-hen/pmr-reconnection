#pragma once
#include "sets.hpp"
namespace sets {
// Lift a physical configuration to (u,w) by restoring the redundant roots.
// At the other boundary, forget unused roots after drawing a connection
// from its exact conditional probability. Both conversions preserve the target.
struct Bridge:Update{
    Chain chain;
    int extra,remaining=0;

    Bridge(const Model& m,uint64_t seed,int n):Update(m,seed,2),
        chain(m,seed^0x9e3779b97f4a7c15ULL),extra(n){}
    void lift(){
        chain.w=old.w;
        for(auto& c:cycles[old.seam])
            for(size_t j=1;j<c.size();++j)chain.w.root[c[j]]=chain.integer(m.dim[c[j]%m.n]);
        chain.cur=m.score(chain.w);
        require(std::isfinite(chain.cur.log_total),"lift lost current connection");
    }
    void project(){
        double a=chain.uniform();int k=0;
        for(int j=0;j<int(cycles.size());++j){
            if(chain.cur.prob[j]>0 && a>=0)k=j;
            a-=chain.cur.prob[j];
        }
        old.seam=k;old.w=chain.w;
        V delta(L);for(auto h:old.w.hops)m.hop[h.term].apply(delta,h.copy*m.n,m.dim);
        for(auto& c:cycles[k])for(size_t j=1;j<c.size();++j)
            old.w.root[c[j]]=(old.w.root[c[j-1]]+delta[c[j-1]])%m.dim[c[j]%m.n];
        evaluate(old);
    }
    int update(){
        // One affine step followed by a fixed number of direct word steps.
        if(!remaining){
            if(extra>0)project();
            step_set();lift();remaining=extra;return accepted;
        }
        --remaining;return chain.step();
    }
};
}

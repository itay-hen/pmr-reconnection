#pragma once
#include "pmr.hpp"
#include <iterator>

namespace pmr {
// Each list contains distinct commuting involutions whose product is I.
// Neither the proposal nor the test requires a graph decomposition.
struct Cycles {
    const Model& m;
    std::vector<V> basis;
    explicit Cycles(const Model& model):m(model) {
        // Binary elimination applies to any self-inverse translations.
        std::vector<V> piv(m.n), labels(m.n);
        for(int j=0;j<int(m.hop.size());++j){
            const auto& a=m.hop[j];
            bool ok=true;
            V col(m.n), mark(m.hop.size());
            mark[j]=1;
            for(int p=0;p<int(a.sites.size());++p){
                int i=a.sites[p];
                if((2*a.shift[p])%m.dim[i])ok=false;
                col[i]=a.shift[p]!=0;
            }
            if(!ok)continue;
            bool independent=false;
            for(int i=0;i<m.n;++i)if(col[i]){
                if(piv[i].empty()){
                    piv[i]=col; labels[i]=mark; independent=true;break;
                }
                for(int k=i;k<m.n;++k)col[k]^=piv[i][k];
                for(int k=0;k<=j;++k)mark[k]^=labels[i][k];
            }
            if(!independent){
                V cycle;
                for(int k=0;k<=j;++k)if(mark[k])cycle.push_back(k);
                basis.push_back(cycle);
            }
        }
        // Replace a cycle by its product with another one whenever this is shorter.
        // The set remains complete, and on a lattice the plaquettes are recovered.
        for(bool change=true;change;){
            change=false;
            for(auto& a:basis)for(auto& b:basis)if(&a!=&b){
                V c;std::set_symmetric_difference(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(c));
                if(c.size()<a.size()){a=c;change=true;}
            }
        }
    }
    // Replace an ordered block in the selected copy by a random permutation
    // of the complement. Reinterleave the copy with all other copies.
    bool change(Chain& c) const {
        if(basis.empty())return false;
        V remaining=basis[c.integer(int(basis.size()))];
        int r=c.integer(m.alpha);
        int h=c.integer(int(remaining.size())+1), k=int(remaining.size())-h;
        V local;
        std::vector<Letter> rest;
        for(auto t:c.w.hops){
            if(t.copy==r)local.push_back(t.term);
            else rest.push_back(t);
        }
        int a=int(local.size()),ap=a-h+k;
        if(h>a)return false;
        int pos=c.integer(a-h+1);
        // Proposal factors for position cancel. h! and k! account for
        // the random order, and a!/ap! for the order weight after shuffling.
        double extra=(k-h)*std::log(m.beta)+std::lgamma(a+1.)-std::lgamma(ap+1.)
                    +std::lgamma(k+1.)-std::lgamma(h+1.);
        for(int i=pos;i<pos+h;++i){
            auto at=std::find(remaining.begin(),remaining.end(),local[i]);
            if(at==remaining.end())return false;
            extra-=std::log(m.hop[*at].rate);remaining.erase(at);
        }
        for(int t:remaining)extra+=std::log(m.hop[t].rate);
        std::shuffle(remaining.begin(),remaining.end(),c.gen);
        local.erase(local.begin()+pos,local.begin()+pos+h);
        local.insert(local.begin()+pos,remaining.begin(),remaining.end());
        Word trial;trial.root=c.w.root;
        size_t i=0,j=0;
        while(i<local.size() || j<rest.size()){
            if(c.integer(int(local.size()-i+rest.size()-j))<int(local.size()-i))
                trial.hops.push_back({r,local[i++]});
            else trial.hops.push_back(rest[j++]);
        }
        Score next=m.score(trial);
        if(next.log_total!=neg_inf && std::log(c.uniform())<next.log_total-c.cur.log_total+extra){
            c.cur=std::move(next);c.w=std::move(trial);return true;
        }
        return false;
    }
    bool step(Chain& c) const {
        return !basis.empty() && c.integer(100)<30 ? change(c) : c.step();
    }
};
}

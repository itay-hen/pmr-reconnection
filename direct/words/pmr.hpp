#ifdef PMR_V37
#include "spin_half.hpp"
#include <map>
#endif
// Direct PMR estimator on the product of finite cyclic groups.
// All amplitudes are those of K=-H, evaluated at the departure state.
#pragma once
#include <algorithm>
#include <cfenv>
#include <cstring>
#include <cmath>
#include <complex>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace pmr {
using V = std::vector<int>;
using D = std::vector<double>;
using C = std::complex<double>;
constexpr double neg_inf = -std::numeric_limits<double>::infinity();
inline void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

// Return log(q! * exp[t_0,...,t_q]), where t_i = beta * K0(z_i).
// All terms after a scalar shift are nonnegative. The tail at degree m
// is bounded by the scalar exponential tail for max(t)-min(t).
inline double log_scaled_dd(const D& t) {
    require(!t.empty(), "empty node list");
    auto [lo,hi] = std::minmax_element(t.begin(), t.end());
    double v=*hi-*lo;
    if (v==0.) return *lo;
    require(v>=0. && v<650., "DD range exceeds reference evaluator");
    int q=int(t.size())-1, m=0;
    double bound=1.;
    do {
        ++m;
        bound*=v/m;
    } while (m<=v || bound*v/(m+1-v)>1.e-14);
    thread_local D h;
    h.assign(m+1,0.); h[0]=1.;
    for (double u:t) if (u>*lo) {
        for (int j=1;j<=m;++j) h[j]+=h[j-1]*((u-*lo)/(q+j));
    }
    double value=*lo+std::log(std::accumulate(h.begin(),h.end(),0.));
    require(std::isfinite(value),"DD recurrence failed");
    return value;
}

struct Term {
    V sites, shift;
    std::vector<C> amp;
    double rate=0.;
    int group=-1;
    C at(const V& z, int base, const V& dims) const {
        size_t idx=0;
        for (int i:sites) idx=idx*dims[i]+z[base+i];
        return amp[idx];
    }
    void apply(V& z, int base, const V& dims) const {
        for (size_t l=0;l<sites.size();++l) {
            int i=sites[l];
            z[base+i]=(z[base+i]+shift[l])%dims[i];
        }
    }
};
struct Letter {int copy, term;};
struct Word {V root; std::vector<Letter> hops;};
struct Score {
    double log_total=neg_inf;
    D prob;
    std::vector<C> phase;
};

struct Model {
    int n,alpha;
    double beta;
    V dim;
    std::vector<Term> diag,hop;
    std::vector<V> subsets,groups;
    // Ordinary cuts use the fast full-cycle path. For custom connections
    // store all cycles, including fixed points, at each site.
    struct Cycle { int site; V replicas; };
    std::vector<std::vector<Cycle>> custom;
    D log_bias,log_volume;

    explicit Model(std::istream& in) {
        int nt,ns;
        in>>n>>alpha>>beta>>nt>>ns;
        require(in && n>0 && n<=100000 && alpha>=2 && alpha<=1024 && beta>0 &&
                std::isfinite(beta) && nt>=1 && ns>=1,"invalid header");
        dim.resize(n);
        for (int& d:dim) {in>>d; require(in && d>1 && d<=1000000,"dimension");}
        for(int t=0;t<nt;++t) {
            int l,g;
            in>>l>>g;
            require(in && l>0 && l<=n && g>=-1 && g<nt,"bad term");
            Term a;
            a.sites.resize(l); a.shift.resize(l);
            size_t entries=1;
            for (int& i:a.sites) {
                in>>i;require(in && i>=0 && i<n,"site");
                entries*=dim[i];require(entries<100000000,"table too large");
            }
            V sorted=a.sites; std::sort(sorted.begin(),sorted.end());
            require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),"duplicate site");
            bool diagonal=true;
            for(int j=0;j<l;++j) {
                int& h=a.shift[j]; in>>h;
                require(in && h>=0 && h<dim[a.sites[j]],"bad shift");
                diagonal &= (h==0);
            }
            require(diagonal==(g==-1),"diagonal shift/group mismatch");
            a.amp.resize(entries);
            for (C& z:a.amp) {
                double x,y;in>>x>>y;
                require(in && std::isfinite(x) && std::isfinite(y) && (!diagonal || y==0.),"bad amplitude");
                z=C(x,y); a.rate=std::max(a.rate,std::abs(z));
            }
            if (diagonal) diag.push_back(a);
            else {
                require(a.rate>0.,"omit identically zero term");
                a.group=g;
                if (int(groups.size())<=g) groups.resize(g+1);
                groups[g].push_back(int(hop.size()));
                hop.push_back(a);
            }
        }
        for (const auto& group:groups) require(!group.empty(),"use consecutive groups from zero");
        for(int k=0;k<ns;++k) {
            double b;int count;in>>b>>count;
            require(in && std::isfinite(b) && count>=-1 && count<=n && (k!=0 || count==0),"bad cut");
            V mask(n);double v=0.;
            custom.emplace_back();
            if (count==-1) {
                for (int i=0;i<n;++i) {
                    V pi(alpha),seen(alpha);
                    for (int& r:pi) {
                        in>>r;
                        require(in && r>=0 && r<alpha && !seen[r],"bad replica permutation");
                        seen[r]=1;
                    }
                    for (int r=0;r<alpha;++r) if (seen[r]) {
                        V cycle;
                        for (int j=r;seen[j];j=pi[j]) {
                            seen[j]=0; cycle.push_back(j);
                        }
                        v+=(cycle.size()-1)*std::log(dim[i]);
                        custom.back().push_back({i,std::move(cycle)});
                    }
                }
            }
            for (int l=0;l<count;++l) {
                int i;in>>i;require(in && i>=0 && i<n && !mask[i],"bad subset");
                mask[i]=1;v+=(alpha-1)*std::log(dim[i]);
            }
            subsets.push_back(mask); log_volume.push_back(v); log_bias.push_back(b);
        }
        std::string extra;require(!(in>>extra),"unexpected input");
    }

    double classical(const V& z,int r) const {
        double result=0.;
        for (auto& a:diag) result+=a.at(z,r*n,dim).real();
        return result;
    }
    // Complete the roots on each cycle. Unused labels remain in the state.
    // The factor exp(-log_volume[k]) removes their multiplicity.
    Score score(const Word& w) const {
        size_t count=subsets.size();
        Score out{neg_inf,D(count,neg_inf),std::vector<C>(count,1.)};
        V delta(n*alpha);
        for(auto h:w.hops) hop[h.term].apply(delta,h.copy*n,dim);
        V needs(n);
        for (int i=0;i<n;++i) {
            int total=0;
            for (int r=0;r<alpha;++r) {
                total+=delta[r*n+i];
                needs[i]|=(delta[r*n+i]!=0);
            }
            if (total%dim[i]!=0) return out;
        }
        V z; D nodes(w.hops.size()+1);
        // During this score the word is fixed. Reconnection only changes
        // roots. Copies evolve independently, even for interleaved hops.
        // Cache individual factors, never the sum or product across copies.
#if !defined(PMR_FULL_REPLAY) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
        struct Step { C value; double before, after; };
        const bool reuse = count > 1 && !w.hops.empty() &&
            w.hops.size() <= (64u << 20)/sizeof(Step) &&
            z.max_size() >= w.root.size() && w.root.size() <= (16u << 20)/sizeof(int);
        std::vector<Step> path(reuse ? w.hops.size() : 0);
        V previous, same(reuse ? alpha : 0);
        size_t valid = 0;
#endif
#if !defined(PMR_NO_DIAGONAL) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
        D local(alpha);
#endif
#if !defined(PMR_NO_DD_CACHE) && !defined(PMR_REFERENCE_DD) && !defined(__FAST_MATH__)
        D saved;
        double saved_dd = 0.;
#endif
        for (size_t k=0;k<count;++k) {
            bool allowed=true;
            if (custom[k].empty()) {
                for(int i=0;i<n;++i) if (needs[i] && !subsets[k][i]) {allowed=false;break;}
                if (!allowed) continue;
                z=w.root;
                for (int i=0;i<n;++i) if (subsets[k][i]) {
                    for(int r=1;r<alpha;++r) z[r*n+i]=(z[(r-1)*n+i]+delta[(r-1)*n+i])%dim[i];
                }
            } else {
                z=w.root;
                for (const auto& cycle:custom[k]) {
                    int i=cycle.site;
                    int start=cycle.replicas.front()*n+i, value=z[start];
                    for (int r:cycle.replicas) {
                        int j=r*n+i;
                        z[j]=value;
                        value=(value+delta[j])%dim[i];
                    }
                    if (value!=z[start]) {allowed=false;break;}
                }
                if (!allowed) continue;
            }
            double x=0., ratio=0.;
#if !defined(PMR_FULL_REPLAY) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
            if (reuse) {
                for (int r=0;r<alpha;++r)
                    same[r]=!previous.empty() && std::equal(z.begin()+r*n,z.begin()+(r+1)*n,
                                                            previous.begin()+r*n);
                previous=z;
            }
#endif
            for (int r=0;r<alpha;++r) {
                const double e=classical(z,r);
#if !defined(PMR_NO_DIAGONAL) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
                local[r]=e;
#endif
                x+=e;
            }
            nodes[0]=beta*x;size_t j=0;C phase=1.;
            for (auto h:w.hops) {
                const Term& a=hop[h.term];
                C value;
                double before,after;
#if !defined(PMR_FULL_REPLAY) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
                const bool hit=reuse && j<valid && same[h.copy];
                if (hit) value=path[j].value;
                else
#endif
                value=a.at(z,h.copy*n,dim);
                double magnitude=std::abs(value);
                if (!magnitude) {allowed=false;break;}
                ratio+=std::log(magnitude/a.rate);
                phase*=value/magnitude;
#if !defined(PMR_FULL_REPLAY) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
                if (hit) {
                    before=path[j].before;
                    after=path[j].after;
                    // A previous cut may have stopped early on a zero hop.
                    // Advance even on a hit so the next miss sees the right state.
                    a.apply(z,h.copy*n,dim);
                } else
#endif
                {
#if !defined(PMR_NO_DIAGONAL) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
                    before=local[h.copy];
#else
                    before=classical(z,h.copy);
#endif
                    a.apply(z,h.copy*n,dim);
                    after=classical(z,h.copy);
#if !defined(PMR_FULL_REPLAY) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
                    if (reuse) path[j]={value,before,after};
#endif
                }
#if !defined(PMR_NO_DIAGONAL) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
                local[h.copy]=after;
#endif
                x-=before;
                x+=after;
                nodes[++j]=beta*x;
            }
#if !defined(PMR_FULL_REPLAY) && !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
            valid=j;
#endif
            if (allowed) {
                double dd;
#if !defined(PMR_NO_DD_CACHE) && !defined(PMR_REFERENCE_DD) && !defined(__FAST_MATH__)
                // The series exposes just one scalar. Match all ordered node bits.
                if (count>1 && nodes.size() <= (16u << 20)/sizeof(double) &&
                    std::fegetround()==FE_TONEAREST) {
                    if (saved.size()!=nodes.size() ||
                        std::memcmp(nodes.data(),saved.data(),nodes.size()*sizeof(double))) {
                        saved_dd=log_scaled_dd(nodes);
                        saved=nodes;
                    }
                    dd=saved_dd;
                } else
#endif
                dd=log_scaled_dd(nodes);
                out.prob[k]=log_bias[k]-log_volume[k]+ratio+dd;
                out.phase[k]=phase;
            }
        }
        double peak=*std::max_element(out.prob.begin(),out.prob.end());
        if (peak==neg_inf) return out;
        double sum=0.;
        for(double& x:out.prob) {x=std::exp(x-peak);sum+=x;}
        out.log_total=peak+std::log(sum);
        for(double& x:out.prob) x/=sum;
        require(std::isfinite(out.log_total),"nonfinite score");
        return out;
    }
};
struct Chain {
    const Model& m;
    std::mt19937_64 gen;
    Word w; Score cur;
    int integer(int n) {return std::uniform_int_distribution<int>(0,n-1)(gen);}
    double uniform() {return (gen()>>11)*0x1p-53;}
    Chain(const Model& model,uint64_t seed):m(model),gen(seed) {
        w.root.assign(m.n*m.alpha,0);
        if (seed%3==1) for (int j=0;j<int(w.root.size());++j) w.root[j]=m.dim[j%m.n]-1;
        if (seed%3==2) for (int j=0;j<int(w.root.size());++j) w.root[j]=integer(m.dim[j%m.n]);
        cur=m.score(w);
        require(std::isfinite(cur.log_total),"invalid initial word");
    }
    // Replacement of a whole family is a Gibbs step for the reference law.
    // Its copy-tagged lists have independent Poisson multiplicities.
    // Randomly interleave the new letters with the untouched subsequence.
    void fresh(Word& v,int group) {
        std::vector<Letter> keep,add;
        for (auto h:v.hops) if (group>=0 && m.hop[h.term].group!=group) keep.push_back(h);
        for (int j=0;j<int(m.hop.size());++j) if(group<0 || m.hop[j].group==group) {
            double mu=m.beta*m.alpha*m.hop[j].rate;
            require(mu<1.e6,"Poisson guard");
            int count=std::poisson_distribution<int>(mu)(gen);
            require(count+add.size()<10000000,"word length guard");
            for (int i=0;i<count;++i) add.push_back({integer(m.alpha),j});
        }
        std::shuffle(add.begin(),add.end(),gen);
        v.hops.clear();
        size_t a=0,b=0;
        while(a<keep.size() || b<add.size()) {
            if(integer(int(keep.size()-a+add.size()-b))<int(keep.size()-a)) v.hops.push_back(keep[a++]);
            else v.hops.push_back(add[b++]);
        }
    }
#ifdef PMR_V37
    // Every allowed seam has zero total displacement across all copies.
    // Collapse by global shift, without assuming closure on any one copy.
    V group_of;
    std::vector<V> choices;
    std::shared_ptr<pmr37::Proposal> proposal;
    std::shared_ptr<pmr37::SpinHalf> spin;
    long v37_changes=0;
    void init_v37() {
        std::map<pmr37::Shift,int> table;
        std::vector<pmr37::Shift> shifts;
        for(int t=0;t<int(m.hop.size());t++) {
            auto& a=m.hop[t];
            pmr37::Shift shift;
            for(int i=0;i<int(a.sites.size());i++) if(a.shift[i])
                shift.push_back({a.sites[i],a.shift[i]});
            std::sort(shift.begin(),shift.end());
            auto result=table.emplace(shift,int(shifts.size()));
            if(result.second){shifts.push_back(shift); choices.emplace_back();}
            group_of.push_back(result.first->second);
            choices[group_of.back()].push_back(t);
        }
        // Preserve the physical diagonal and the aggregate Poisson rates
        // for binary replicas. The seam score and tags are evaluated below.
        bool binary=std::all_of(m.dim.begin(),m.dim.end(),[](int d){return d==2;});
        if(binary) {
            pmr37::SpinModel in(m.n);
            for(auto& term:m.diag) {
                if(term.sites.size()>20) continue; // restored by the seam test
                D values;
                for(auto x:term.amp) values.push_back(x.real());
                in.diagonal_table(term.sites,std::move(values));
            }
            for(int j=0;j<int(shifts.size());++j) {
                double rate=0;
                for(int t:choices[j]) rate+=m.hop[t].rate;
                V sites;
                for(auto e:shifts[j]) sites.push_back(e.first);
                in.hop(sites,-m.alpha*rate);
            }
            spin=std::make_shared<pmr37::SpinHalf>(in,m.beta);
        } else proposal=std::make_shared<pmr37::Proposal>(m.dim,shifts);
    }
    bool collective() {
        if(!proposal && !spin) init_v37();
        int offset=integer(m.alpha)*m.n;
        V z(w.root.begin()+offset,w.root.begin()+offset+m.n),labels;
        for(auto h:w.hops) labels.push_back(group_of[h.term]);
        double ratio;
        bool changed=spin ? spin->draw(z,labels,gen(),ratio,pmr37::host_move)
                          : proposal->draw(z,labels,gen(),ratio);
        if(!changed) return false;
        Word v;
        v.root=w.root;
        std::copy(z.begin(),z.end(),v.root.begin()+offset);
        for(int g:labels) {
            auto& terms=choices[g];
            v.hops.push_back({integer(m.alpha),terms[integer(int(terms.size()))]});
        }
        // The native score is relative to the tagged Poisson law.
        // Restore that density and the reverse/forward tag selection law.
        auto log_factor=[&](const Word& x) {
            double a=-std::lgamma(x.hops.size()+1.);
            for(auto h:x.hops) {
                a+=std::log(m.beta*m.hop[h.term].rate);
                a+=std::log(double(m.alpha)*choices[group_of[h.term]].size());
            }
            return a;
        };
        Score next=m.score(v);
        ratio+=log_factor(v)-log_factor(w);
        if(next.log_total==neg_inf || !(std::log(uniform())<next.log_total-cur.log_total+ratio))
            return false;
        ++v37_changes;
        w=std::move(v);cur=std::move(next);
        return true;
    }
#endif
    bool step() {
#ifdef PMR_V37
        if(integer(8)==0) return collective();
#endif
        Word v=w;
        int move=integer(100);
        if (move<5) {
            for (int j=0;j<int(v.root.size());++j) v.root[j]=integer(m.dim[j%m.n]);
            fresh(v,-1);
        } else if (move<40 || m.hop.empty()) {
            int i=integer(m.n);
            for(int r=0;r<m.alpha;++r) v.root[r*m.n+i]=integer(m.dim[i]);
        } else if (move<90) fresh(v,integer(int(m.groups.size())));
        else if (!v.hops.empty()) {
            int i=integer(int(v.hops.size())),j=integer(int(v.hops.size()));
            std::swap(v.hops[i],v.hops[j]);
        }
        Score next=m.score(v);
        if (next.log_total!=neg_inf && std::log(uniform())<next.log_total-cur.log_total) {
            w=std::move(v);cur=std::move(next);return true;
        }
        return false;
    }
};
} // namespace pmr

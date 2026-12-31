// Spin-flip cluster heat bath for the direct replica-reconnection sampler (opt-in, flag --flip).
//
// As in timed.hpp, one connection is drawn with its conditional probability and the word is lifted to event
// times. Under a fixed connection the history of a site is a set of circles: one per replica cycle of the
// site, running through the copies of the cycle in order. A hop that acts on one two-level site alone, shifts
// it, and has the same modulus g at both of its values is a cut. On every copy of such a site virtual events
// are added at rate beta*g. Cuts and virtual events divide the circles into segments, and each of them weighs
// beta*g whether or not the site changes across it. The diagonal terms, which act inside one copy at equal
// times, bond the segments: on each interval where the segments of a factor are constant, one site gives flip
// odds, two sites give odds and a bond of the Swendsen-Wang kind, and three to eight sites are joined with
// the probability of the part of their weight that is not flat. Every other hop stays in place and joins
// the two-level sites it acts on, with the ratio of its moduli as odds. Each cluster is flipped with its
// heat-bath probability. Cuts and virtual events whose two sides then differ are cut hops; the others are
// removed. The connection and the times are discarded afterwards. The connection enters only where the
// segment at the end of a copy continues at the start of the next copy of its cycle. The construction
// follows flip_cluster.hpp of itay-hen/upmr-qmc. Sites with more than two levels never change.
#pragma once
#include "timed.hpp"
#include <iostream>
#include <map>

namespace pmr {
struct Flip {
    struct Factor { V sites,flips,terms; };
    struct Item { double time; int copy,term,site; };  // term<0: virtual event on site
    struct Cut { int item,before,after,ob,oa; };
    struct Bonds {                                     // union-find over segments with accumulated log odds
        V parent,rank; D odds;
        int add() { int i=int(parent.size()); parent.push_back(i); rank.push_back(0); odds.push_back(0.); return i; }
        int find(int i) { while(parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; } return i; }
        void join(int i,int j) {
            i=find(i); j=find(j);
            if(i==j) return;
            if(rank[i]<rank[j]) std::swap(i,j);
            parent[j]=i; odds[i]+=odds[j];
            if(rank[i]==rank[j]) ++rank[i];
        }
        void bias(int i,double x) { odds[find(i)]+=x; }
    };
    const Model& m;
    Timed lifter;
    V flippable,cut,cutof;                             // site -> cut hop, hop -> site
    D g;
    std::vector<V> touch,moved,incident;
    std::vector<Factor> factors;
    bool pinned=false,wide=false;
    long lifts=0,calls=0,clusters=0,virtuals=0,changed=0;
    double largest=0.,flipped=0.;

    explicit Flip(const Model& model):m(model),lifter(model) {
        flippable.assign(m.n,0); cut.assign(m.n,-1); g.assign(m.n,0.); cutof.assign(m.hop.size(),-1);
        touch.resize(m.hop.size()); moved.resize(m.hop.size()); incident.resize(m.n);
        for(int i=0;i<m.n;++i) flippable[i]=(m.dim[i]==2);
        bool any=false;
        for(size_t t=0;t<m.hop.size();++t) {
            const Term& a=m.hop[t];
            if(a.sites.size()==1 && flippable[a.sites[0]] && a.shift[0]==1 && cut[a.sites[0]]<0) {
                double x=std::abs(a.amp[0]),y=std::abs(a.amp[1]);
                if(x>0. && std::abs(x-y)<=1.e-12*x) {
                    int i=a.sites[0];
                    cut[i]=int(t); cutof[t]=i; g[i]=x; any=true;
                    continue;
                }
            }
            pinned=true;
            for(size_t l=0;l<a.sites.size();++l) {
                if(flippable[a.sites[l]]) touch[t].push_back(a.sites[l]);
                if(a.shift[l]) moved[t].push_back(a.sites[l]);
            }
        }
        require(any,"flip cluster needs a two-level site with a single-site hop of constant modulus");
        std::map<V,int> seen;
        for(size_t j=0;j<m.diag.size();++j) {
            V key=m.diag[j].sites; std::sort(key.begin(),key.end());
            auto it=seen.find(key);
            if(it==seen.end()) {
                it=seen.emplace(key,int(factors.size())).first;
                Factor f; f.sites=key;
                for(int i:key) { if(flippable[i]) f.flips.push_back(i); incident[i].push_back(it->second); }
                if(f.flips.size()>8) wide=true;
                factors.push_back(std::move(f));
            }
            factors[it->second].terms.push_back(int(j));
        }
        if(wide) std::cerr<<"# flip: a diagonal factor on more than eight two-level sites is treated as rigid\n";
    }
    double value(const Factor& f,const V& z,int r) const {
        double x=0.;
        for(int j:f.terms) x+=m.diag[j].at(z,r*m.n,m.dim).real();
        return x;
    }
    // One cluster draw at fixed connection k on the lifted word.
    void draw(Chain& c,int k,V& roots,std::vector<Timed::Event>& path) {
        ++calls;
        const int n=m.n, alpha=m.alpha;
        std::exponential_distribution<double> gap(1.);
        std::vector<Item> items,fresh;
        for(;;) {                                      // virtual events; their times must differ from all others
            fresh.clear();
            for(int r=0;r<alpha;++r) for(int i=0;i<n;++i) if(cut[i]>=0) {
                double rate=m.beta*g[i];
                for(double t=gap(c.gen)/rate;t<1.;t+=gap(c.gen)/rate) fresh.push_back({t,r,-1,i});
            }
            std::sort(fresh.begin(),fresh.end(),[](const Item& a,const Item& b){return a.time<b.time;});
            items.clear();
            size_t v=0;
            for(auto& e:path) {
                while(v<fresh.size() && fresh[v].time<e.time) items.push_back(fresh[v++]);
                items.push_back({e.time,e.copy,e.term,cutof[e.term]});
            }
            while(v<fresh.size()) items.push_back(fresh[v++]);
            bool tie=false;
            for(size_t j=1;j<items.size();++j)
                if(!(items[j].time>items[j-1].time) && (items[j].term<0 || items[j-1].term<0)) tie=true;
            if(!tie) break;
        }
        virtuals+=long(fresh.size());
        Bonds b;
        V z=roots,leg(n*alpha,-1);
        D length,start(n*alpha,0.),last(factors.size()*alpha,0.);
        for(int j=0;j<n*alpha;++j) if(flippable[j%n]) { leg[j]=b.add(); length.push_back(0.); }
        V first=leg;
        std::vector<Cut> cuts;
        auto interval=[&](int fi,int r,double time) {
            double dt=time-last[fi*alpha+r];
            if(!(dt>0.)) return;
            last[fi*alpha+r]=time;
            const Factor& f=factors[fi];
            int kf=int(f.flips.size());
            if(!kf) return;
            const int base=r*n;
            const double scale=m.beta*dt, e0=value(f,z,r);
            auto w=[&](unsigned mask) {                 // log weight of flipping the sites in mask
                for(int a=0;a<kf;++a) if(mask>>a&1) z[base+f.flips[a]]^=1;
                double x=scale*(value(f,z,r)-e0);
                for(int a=0;a<kf;++a) if(mask>>a&1) z[base+f.flips[a]]^=1;
                return x;
            };
            if(kf==1) { b.bias(leg[base+f.flips[0]],w(1)); return; }
            if(kf==2) {
                int x=leg[base+f.flips[0]],y=leg[base+f.flips[1]];
                double h=w(1),gg=w(2),rel=.5*(h+gg-w(3));
                b.bias(x,h-rel); b.bias(y,gg-rel);
                if(rel<0. && b.find(x)!=b.find(y) && c.uniform()<-std::expm1(rel)) b.join(x,y);
                return;
            }
            const unsigned full=kf>8?0u:(1u<<kf)-1;
            double all,low=0.;
            if(kf>8) {                                  // too many patterns to scan: keep the sites together
                for(int i:f.flips) z[base+i]^=1;
                all=scale*(value(f,z,r)-e0);
                for(int i:f.flips) z[base+i]^=1;
                for(int i:f.flips) b.join(leg[base+f.flips[0]],leg[base+i]);
                b.bias(leg[base+f.flips[0]],all);
                return;
            }
            for(unsigned mask=1;mask<=full;++mask) low=std::min(low,w(mask));
            all=w(full);
            if(!(low<0.) || !(c.uniform()<-std::expm1(low))) return;   // flat part: nothing is imposed
            for(int i:f.flips) b.join(leg[base+f.flips[0]],leg[base+i]);
            b.bias(leg[base+f.flips[0]],all>low?std::log(std::expm1(all-low))+low-std::log(-std::expm1(low)):neg_inf);
        };
        for(int j=0;j<int(items.size());++j) {
            const Item& it=items[j];
            const int r=it.copy, base=r*n;
            if(it.site>=0) {                            // cut hop or virtual event: a new segment starts
                int i=it.site, old=leg[base+i];
                for(int fi:incident[i]) interval(fi,r,it.time);
                length[old]+=it.time-start[base+i]; start[base+i]=it.time;
                int v=b.add(); length.push_back(0.);
                bool hop=it.term>=0;
                cuts.push_back({j,old,v,z[base+i],z[base+i]^int(hop)});
                if(hop) z[base+i]^=1;
                leg[base+i]=v;
                continue;
            }
            const Term& a=m.hop[it.term];
            for(int i:moved[it.term]) for(int fi:incident[i]) interval(fi,r,it.time);
            const V& v=touch[it.term];
            double cur=std::abs(a.at(z,base,m.dim));
            require(cur>0.,"flip: invalid lifted word");
            if(!v.empty()) {
                for(int i:v) { z[base+i]^=1; b.join(leg[base+v[0]],leg[base+i]); }
                double alt=std::abs(a.at(z,base,m.dim));
                for(int i:v) z[base+i]^=1;
                b.bias(leg[base+v[0]],alt==0.?neg_inf:std::log(alt)-std::log(cur));
            }
            a.apply(z,base,m.dim);
        }
        for(int fi=0;fi<int(factors.size());++fi) for(int r=0;r<alpha;++r) interval(fi,r,1.);
        for(int j=0;j<n*alpha;++j) if(leg[j]>=0) length[leg[j]]+=1.-start[j];
        double total=0.;
        for(int i=0;i<n;++i) if(flippable[i]) {         // glue the end of each copy to the next copy of its cycle
            total+=alpha;
            for(const V& cyc:lifter.cycles(k,i)) for(size_t l=0;l<cyc.size();++l) {
                int r=cyc[l], next=cyc[(l+1)%cyc.size()];
                require(z[r*n+i]==roots[next*n+i],"flip: history does not close");
                b.join(leg[r*n+i],first[next*n+i]);
            }
        }
        int size=int(b.parent.size());
        V flip(size);
        D mass(size);
        for(int s=0;s<size;++s) mass[b.find(s)]+=length[s];
        double big=0.,gone=0.;
        for(int s=0;s<size;++s) if(b.find(s)==s) {
            ++clusters;
            double x=b.odds[s];
            require(!std::isnan(x),"flip: odds out of range");
            flip[s]=c.uniform()<(x>=0.?1./(1.+std::exp(-x)):std::exp(x)/(1.+std::exp(x)));
            big=std::max(big,mass[s]);
            if(flip[s]) gone+=mass[s];
        }
        largest+=big/total; flipped+=gone/total; changed+=gone>0.;
        for(int j=0;j<n*alpha;++j) if(first[j]>=0 && flip[b.find(first[j])]) roots[j]^=1;
        std::vector<Timed::Event> next;
        size_t q=0;
        for(int j=0;j<int(items.size());++j) {
            const Item& it=items[j];
            if(q<cuts.size() && cuts[q].item==j) {
                const Cut& x=cuts[q++];
                if((x.ob^flip[b.find(x.before)])!=(x.oa^flip[b.find(x.after)])) next.push_back({it.time,it.copy,cut[it.site]});
            } else next.push_back({it.time,it.copy,it.term});
        }
        path.swap(next);
    }
    // One connection, one lift, `draws` cluster draws, then back to the word.
    void update(Chain& c,int draws) {
        if(draws<=0) return;
        int k=Timed::draw(c,c.cur.prob);
        V roots;
        lifter.complete(k,c.w,roots);
        auto path=lifter.lift(c,roots); ++lifts;
        for(int d=0;d<draws;++d) draw(c,k,roots,path);
        require(path.size()<10000000,"word length guard");
        c.w.hops.clear();
        for(auto& e:path) c.w.hops.push_back({e.copy,e.term});
        // Write back the root labels this connection uses. The others stay as they are.
        if(m.custom[k].empty()) {
            for(int i=0;i<m.n;++i) for(int r=0;r<m.alpha;++r)
                if(!m.subsets[k][i] || r==0) c.w.root[r*m.n+i]=roots[r*m.n+i];
        } else for(const auto& cycle:m.custom[k]) {
            int j=cycle.replicas.front()*m.n+cycle.site;
            c.w.root[j]=roots[j];
        }
        c.cur=m.score(c.w);
        require(std::isfinite(c.cur.log_total) && c.cur.prob[k]>0.,"flip update produced an invalid word");
    }
    void report(std::ostream& out) const {
        double d=calls?double(calls):1.;
        out<<"# flip lifts "<<lifts<<" draws "<<calls<<" clusters per draw "<<clusters/d<<" largest "<<largest/d
           <<" virtual per draw "<<virtuals/d<<" flipped "<<flipped/d<<" changed "<<changed
           <<(pinned?" (pinned hops present)":"")<<"\n";
    }
};
} // namespace pmr

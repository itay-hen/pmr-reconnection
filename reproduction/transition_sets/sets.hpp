#pragma once
// Exact PMR proposals built from finite transition tables. No model names.
#include "direct/words/paired.hpp"
#include <bit>
#include <cstdint>
#include <deque>
namespace sets {
using namespace pmr;
using namespace pmr::paired;
using Bits=std::uint64_t;
constexpr Bits one=1;
inline int parity(Bits a){return std::popcount(a)&1;}
struct System {
    // Pivot = highest nonzero bit. Only occupied rows need initialization.
    Bits pivots=0, rhs=0, rows[64]{};
    bool ok=true;
    void add(Bits a,int b) {
        while(a){
            int i=63-std::countl_zero(a); Bits k=one<<i;
            if(!(pivots&k)){
                rows[i]=a;pivots|=k;
                if(b)rhs|=k;
                return;
            }
            a^=rows[i]; b^=bool(rhs&k);
        }
        if(b)ok=false;
    }
    Bits solve(Bits random)const{
        Bits x=random&~pivots;
        for(Bits m=pivots;m;m&=m-1){
            int i=std::countr_zero(m);
            if(parity(rows[i]&x)^int((rhs>>i)&1))x|=one<<i;
        }
        return x;
    }
};
struct Form {
    Bits mask=0;
    int lo=0,hi=0,bit=0;
    int read(Bits x)const{return (bit^parity(mask&x))?hi:lo;}
};
inline void wire(System& sys,Form a,Form b){
    // Same alphabet partition at both ends. An orbit mismatch is impossible.
    if(a.lo!=b.lo||a.hi!=b.hi){sys.ok=false;return;}
    sys.add(a.mask^b.mask,a.bit^b.bit);
}
struct Block{
    V ids; // ordered as affine coordinates, with the all-zero choice first
    std::vector<Form> legs;
    int rank=0;
    bool phases=false;
};
struct Option{double top;int block;};
struct Partition{
    std::vector<Block> blocks;
    std::vector<std::vector<Option>> index;
    void append(const Table& t,V ids,double top){
        Block a; a.rank=std::countr_zero(ids.size());
        require(ids.size()==(size_t(1)<<a.rank),"bad affine dimension");
        for(int j:ids){
            a.phases|=t.rows[j].phase!=C(1.);
            index[j].push_back({top,int(blocks.size())});
        }
        a.ids=std::move(ids);blocks.push_back(std::move(a));
    }
    const Block& select(int j,double height)const{
        for(auto x:index[j])if(height<x.top)return blocks[x.block];
        return blocks[index[j].back().block]; // last-bit rounding
    }
};
// Partition a slice into affine sets by deterministic, disjoint extension.
// A translation is appended only if the entire translated set is available.
inline std::vector<V> spaces(std::map<Bits,int> pool){
    std::vector<V> sets;
    while(!pool.empty()){
        Bits origin=pool.begin()->first;
        std::vector<Bits> points{origin};
        for(auto [u,id]:pool){
            Bits step=u^origin;
            if(!step || std::find(points.begin(),points.end(),u)!=points.end())continue;
            bool ok=true;
            for(Bits a:points)if(!pool.count(a^step)){ok=false;break;}
            if(!ok)continue;
            size_t len=points.size();
            for(size_t j=0;j<len;++j)points.push_back(points[j]^step);
        }
        V ids;
        for(auto x:points){ids.push_back(pool.at(x));pool.erase(x);}
        sets.push_back(std::move(ids));
    }
    return sets;
}
inline Partition partition(const Table& t,const std::vector<V>& mate){
    Partition out;out.index.resize(t.rows.size());
    const int d=int(t.sites.size());
    require(d<=32,"large support must use endpoint mode");
    std::map<V,std::vector<std::pair<Bits,int>>> buckets;
    std::map<V,int> copies;
    for(int j=0;j<int(t.rows.size());++j){
        auto& r=t.rows[j];V key;Bits code=0;
        for(int p=0;p<2*d;++p){
            int x=r.legs[p],y=mate[t.sites[p%d]][x];
            key.push_back(std::min(x,y));if(x>y)code|=one<<p;
        }
        // Repeated matrix entries remain distinct PMR letters.
        key.push_back(copies[r.legs]++);
        buckets[key].push_back({code,j});
    }
    for(auto& [key,group]:buckets){
        std::set<double> levels;
        for(auto [b,j]:group)levels.insert(t.rows[j].mass);
        for(double top:levels){
            std::map<Bits,int> pool;
            for(auto [b,j]:group)if(t.rows[j].mass>=top)pool.emplace(b,j);
            for(auto ids:spaces(std::move(pool))){
                out.append(t,std::move(ids),top);
                Block& a=out.blocks.back();
                for(int p=0;p<2*d;++p){
                    int x=t.rows[a.ids[0]].legs[p],u=key[p],v=mate[t.sites[p%d]][u];
                    Bits mask=0;
                    for(int k=0;k<a.rank;++k)
                        if(x!=t.rows[a.ids[one<<k]].legs[p])mask|=one<<k;
                    a.legs.push_back({mask,u,v,int(x!=u)});
                }
            }
        }
    }
    return out;
}
struct Mark{int copy,table,offset;const Block* a;int fixed;};
struct Count{System sys;double logn=0.;};
struct Index{
    std::map<std::pair<int,size_t>,int> lookup;
    std::map<V,Partition> cache;
    const Partition* active=nullptr;
    std::vector<V> bySide[2];
    explicit Index(const Table& t){
        int d=int(t.sites.size());
        for(int side=0;side<2;++side){
            auto& groups=bySide[side];groups.resize(t.diagonal.size());
            for(int j=0;j<int(t.rows.size());++j){
                const auto& r=t.rows[j];size_t pos=0;
                for(int i=0;i<d;++i)pos=pos*t.dims[i]+r.legs[i+side*d];
                groups[pos].push_back(j);
                if(!side)lookup.emplace(std::make_pair(r.term,pos),j);
            }
        }
    }
};
struct Update: public Sampler {
    // mode 1 fixes either input or output at each position. Mode 2 uses affine sets.
    int mode;
    std::vector<Index> index;
    std::vector<V> mate;
    std::vector<Form> in,out;
    V seen;
    std::vector<Mark> marks;
    std::vector<Count> counts;
    System common;
    int bits=0;
    std::deque<Block> pairs;
    bool hasPhase=false;
    explicit Update(const Model& model,uint64_t seed,int method):Sampler(model,seed,false),mode(method){
        for(auto& t:tables)index.emplace_back(t);
        for(int d:m.dim)mate.emplace_back(d);
        in.resize(L);out.resize(L);seen.resize(L);counts.resize(cycles.size());
        prob.resize(cycles.size());phase.resize(cycles.size());
    }
    void choose(){
        for(auto& a:mate){
            int d=int(a.size());
            if(d==2){a[0]=1;a[1]=0;continue;}
            V perm(d);std::iota(perm.begin(),perm.end(),0);
            std::shuffle(perm.begin(),perm.end(),gen);
            for(int j=0;j<d;++j)a[perm[j]]=perm[(j^1)<d?(j^1):j];
        }
        for(auto& ix:index)ix.active=nullptr;
    }
    const Partition& current(int k){
        auto& ix=index[k];const auto& t=tables[k];
        if(ix.active)return *ix.active;
        V key;
        for(int i:t.sites)key.insert(key.end(),mate[i].begin(),mate[i].end());
        auto it=ix.cache.find(key);
        if(it==ix.cache.end()){
            if(ix.cache.size()>=32)ix.cache.clear();
            it=ix.cache.emplace(std::move(key),partition(t,mate)).first;
        }
        ix.active=&it->second;return *ix.active;
    }
    void insert(int r,int k,int j,const V& z){
        auto& t=tables[k];int d=int(t.sites.size());auto& ix=index[k];
        int orig=ix.lookup.at({j,t.index(z,r*m.n)});
        const Block* a=nullptr;
        // Large local alphabets fall back to a matched-endpoint pair.
        if(mode==2 && d<=32 && t.rows.size()<=512){
            a=&current(k).select(orig,u()*t.rows[orig].mass);
        }else{
            int side=integer(2);
            size_t pos=0;const auto& row=t.rows[orig];
            for(int i=0;i<d;++i)pos=pos*t.dims[i]+row.legs[i+side*d];
            auto& candidates=ix.bySide[side][pos];
            double total=0.;for(int x:candidates)total+=t.rows[x].mass;
            double pick=u()*total;int alt=candidates.back();
            for(int x:candidates)if((pick-=t.rows[x].mass)<0){alt=x;break;}
            pairs.emplace_back();auto& b=pairs.back();
            b.ids={orig};b.rank=alt!=orig;
            if(b.rank)b.ids.push_back(alt);
            b.phases=row.phase!=C(1.)||t.rows[alt].phase!=C(1.);
            for(int i=0;i<2*d;++i){
                int u=row.legs[i],v=t.rows[alt].legs[i];
                b.legs.push_back({Bits(u!=v),std::min(u,v),std::max(u,v),int(u>v)});
            }
            a=&b;
        }
        bool freeze=bits+a->rank>64;
        marks.push_back({r,k,bits,freeze?nullptr:a,orig});
        hasPhase|=a->phases;
        for(int p=0;p<2*d;++p){
            int idx=r*m.n+t.sites[p%d];Form f=a->legs[p];
            if(freeze){f.bit=t.rows[orig].legs[p]!=f.lo;f.mask=0;}
            else if(f.mask)f.mask<<=bits;
            if(p<d){
                if(seen[idx])link(common,out[idx],f);
                else in[idx]=f;
            }else{out[idx]=f;seen[idx]=1;}
        }
        if(!freeze)bits+=a->rank;
    }
    static void link(System& sys,Form a,Form b){
        // Also handles endpoint pairs whose two labels differ between events.
        if(a.lo==b.lo&&a.hi==b.hi){wire(sys,a,b);return;}
        int x=-1;
        for(int i:{a.lo,a.hi})if(i==b.lo||i==b.hi)x=i;
        if(x<0){sys.ok=false;return;}
        sys.add(a.mask,(x!=a.lo)^a.bit);sys.add(b.mask,(x!=b.lo)^b.bit);
    }
    void decorate_set(){
        choose();common=System{};bits=0;hasPhase=false;
        std::fill(seen.begin(),seen.end(),0);marks.clear();pairs.clear();
        V z=old.w.root;
        for(size_t i=0;i<old.nodes.size();++i){
            while(u()*old.lam<old.nodes[i]){
                require(marks.size()<1000000,"length guard");
                double v=u()*old.nodes[i];int table=-1,copy=-1;
                for(int r=0;r<m.alpha&&table<0;++r)for(int k=0;k<int(tables.size());++k){
                    auto& t=tables[k];v-=t.diagonal[t.index(z,r*m.n)];
                    if(v<0){table=k;copy=r;break;}
                }
                require(table>=0,"diagonal draw lost precision");insert(copy,table,-1,z);
            }
            if(i==old.w.hops.size())break;
            auto h=old.w.hops[i];insert(h.copy,bucket[h.term],h.term,z);
            m.hop[h.term].apply(z,h.copy*m.n,m.dim);
        }
        require(common.ok,"interior disagreement");
    }
    void close_set(int k){
        auto& c=counts[k];c.sys=common;c.logn=0.;
        for(auto& v:cycles[k]){
            int prev=-1;for(int j:v)if(seen[j])prev=j;
            if(prev<0){c.logn+=std::log(m.dim[v.front()%m.n]);continue;}
            for(int j:v)if(seen[j]){link(c.sys,out[prev],in[j]);prev=j;}
        }
        if(!c.sys.ok){c.logn=neg_inf;return;}
        c.logn+=(bits-std::popcount(c.sys.pivots))*std::log(2.);
    }
    int row(const Mark& e,Bits x)const{
        if(!e.a)return e.fixed;
        if(!e.a->rank)return e.a->ids[0];
        return e.a->ids[(x>>e.offset)&(e.a->ids.size()-1)];
    }
    C phaseAt(Bits x)const{
        C z=1.;for(auto& e:marks)if(!e.a||e.a->phases)z*=tables[e.table].rows[row(e,x)].phase;
        return z;
    }
    Physical draw_set(int k,Bits x){
        Physical q;q.seam=k;q.w.root.resize(L);
        for(auto& v:cycles[k]){
            int y=-1;for(int j:v)if(seen[j])y=out[j].read(x);
            if(y<0)y=integer(m.dim[v.front()%m.n]);
            for(int j:v){q.w.root[j]=y;if(seen[j])y=out[j].read(x);}
        }
        for(auto& e:marks){
            int t=tables[e.table].rows[row(e,x)].term;
            if(t>=0)q.w.hops.push_back({e.copy,t});
        }
        evaluate(q);return q;
    }
    void step_set(){
        if(u()<0.05){Sampler::step();return;}
        decorate_set();int n=int(marks.size());
        for(int k=0;k<int(cycles.size());++k){
            close_set(k);prob[k]=m.log_bias[k]+counts[k].logn;
        }
        require(std::isfinite(prob[old.seam]),"lost origin");
        double z=*std::max_element(prob.begin(),prob.end()),sum=0.;
        for(auto& v:prob){v=std::exp(v-z);sum+=v;}
        int k=0;double p=u()*sum;
        for(int i=0;i<int(prob.size());++i){
            if(prob[i]>0 && p>=0)k=i;
            p-=prob[i];prob[i]/=sum;
            phase[i]=hasPhase&&prob[i]>0?phaseAt(counts[i].sys.solve(gen())):C(1.);
        }
        Physical next=draw_set(k,counts[k].sys.solve(gen()));
        double prev=old.logR(n);
        omega=std::exp(n*std::log(m.beta)-std::lgamma(n+1.)-prev);
        require(std::isfinite(omega),"invalid weight");
        accepted=std::log(u())<next.logR(n)-prev;
        changed=accepted&&k!=old.seam;
        if(accepted)old=std::move(next);
    }
};
} // namespace sets

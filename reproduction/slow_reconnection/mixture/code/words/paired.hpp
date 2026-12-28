// PMR reconnection from finite local transition tables.
// The sampler holds physical roots. No unused labels or spin model names.
#pragma once
#include "pmr.hpp"
#include <array>
#include <map>
#include <set>

namespace pmr::paired {
struct Leg {
    int var=0, a=0, b=0;
    int value(int bit) const {return bit?b:a;}
};
// Orientation 0 is fixed at node zero. A union enforces i XOR j = p.
struct Links {
    V parent{-1}, parity{0};
    int free=0;
    bool ok=true;
    int add(){++free;parent.push_back(-1);parity.push_back(0);return int(parent.size())-1;}
    int find(int i){
        if(parent[i]<0)return i;
        int j=parent[i];
        parent[i]=find(j);parity[i]^=parity[j];
        return parent[i];
    }
    void tie(int i,int j,int p){
        int r=find(i),s=find(j);p^=parity[i]^parity[j];
        if(r==s){if(p)ok=false;return;}
        if(parent[r]>parent[s])std::swap(r,s);
        parent[r]+=parent[s];parent[s]=r;parity[s]=p;--free;
    }
    // Equality across a wire has 0, 1 or 2 common values. Constant legs
    // do not constrain their own orientation even if the opposite leg varies.
    void wire(Leg a,Leg b){
        if(a.a==a.b && b.a==b.b){if(a.a!=b.a)ok=false;return;}
        if(a.a==a.b)std::swap(a,b);
        if(b.a==b.b){
            if(a.a==b.a || a.b==b.a)tie(a.var,0,a.b==b.a);
            else ok=false;
            return;
        }
        if(a.a==b.a && a.b==b.b){tie(a.var,b.var,0);return;}
        if(a.a==b.b && a.b==b.a){tie(a.var,b.var,1);return;}
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)if(a.value(i)==b.value(j)){
            tie(a.var,0,i);tie(b.var,0,j);return;
        }
        ok=false;
    }
};
struct Row {
    int term; // -1 for a diagonal insertion
    V legs;   // input then output
    double mass;
    C phase;
};
struct Table {
    V sites,dims;
    D diagonal,cdf;
    V terms,classes;
    std::vector<Row> rows;
    std::map<V,int> lookup;
    bool flat=false;
    size_t index(const V& z,int base)const{
        size_t x=0;
        for(size_t i=0;i<sites.size();++i)x=x*dims[i]+z[base+sites[i]];
        return x;
    }
    V digits(size_t x)const{
        V u(sites.size());
        for(int i=int(u.size())-1;i>=0;--i){u[i]=x%dims[i];x/=dims[i];}
        return u;
    }
    void push(int j,V a,V b,C v){
        double w=std::abs(v);
        if(w==0)return;
        a.insert(a.end(),b.begin(),b.end());
        rows.push_back({j,std::move(a),w,v/w});
        cdf.push_back((cdf.empty()?0.:cdf.back())+w);
        require(std::isfinite(cdf.back()),"invalid table mass");
    }
    // Detect flat binary supports defined entirely by equality of legs.
    // Requiring 2^k distinct rows proves the converse implication.
    bool detect(){
        for(int d:dims)if(d!=2)return false;
        for(auto& r:rows){
            if(r.phase!=C(1.) || r.mass!=rows[0].mass || !lookup.emplace(r.legs,r.term).second)return false;
        }
        int groups=0;
        for(int j=0;j<int(2*sites.size());++j){
            int k=0;
            for(;k<j;++k){
                bool agree=true;
                for(auto& r:rows)if(r.legs[k]!=r.legs[j]){agree=false;break;}
                if(agree)break;
            }
            classes.push_back(k==j?groups++:classes[k]);
        }
        return groups<63 && (1ULL<<groups)==rows.size();
    }
    void prepare(const Model& m,bool compact){
        // A constant shift per support makes the all-zero diagonal possible.
        double floor=*std::min_element(diagonal.begin(),diagonal.end());
        double pad=0.;
        if(diagonal[0]==floor){
            for(int j:terms)pad=std::max(pad,m.hop[j].rate);
            if(pad==0)pad=1.;
        }
        for(size_t a=0;a<diagonal.size();++a){
            double v=diagonal[a]=diagonal[a]-floor+pad;
            V u=digits(a);
            push(-1,u,u,v);
            for(int j:terms){
                V out=u;
                for(size_t i=0;i<u.size();++i)out[i]=(u[i]+m.hop[j].shift[i])%dims[i];
                push(j,u,out,m.hop[j].amp[a]);
            }
        }
        require(!rows.empty() && diagonal[0]>0.,"missing common diagonal");
        flat=compact && detect();
    }
};
struct Event {
    int copy,table,var;
    int current,partner;
    std::vector<Leg> legs;
};
struct Physical {
    Word w;
    int seam=0;
    D nodes;
    double lam=0.,base=0.;
    double logR(int length)const{return base+(double(w.hops.size())-length)*std::log(lam);}
};
struct Closure {
    Links links;
    std::vector<Leg> roots;
    V untouched;
    double log_count=0.;
    C phase=1.;
};
struct Sampler{
    const Model& m;
    int L;
    std::mt19937_64 gen;
    std::vector<Table> tables;
    V bucket;
    std::vector<std::vector<V>> cycles;
    Physical old;
    std::vector<Event> events;
    Links interior;
    std::vector<Leg> first,last;
    V touched;
    D prob;
    std::vector<C> phase;
    double omega=0.;
    int accepted=0,changed=0,altered=0,joined=0;
    int integer(int d){return std::uniform_int_distribution<int>(0,d-1)(gen);}
    double u(){return (gen()>>11)*0x1p-53;}
    Sampler(const Model& model,uint64_t seed,bool compact=true):m(model),L(m.n*m.alpha),gen(seed){
        auto table=[&](const Term& t){
            for(int i=0;i<int(tables.size());++i)if(tables[i].sites==t.sites)return i;
            Table b;b.sites=t.sites;
            for(int k:b.sites)b.dims.push_back(m.dim[k]);
            b.diagonal.assign(t.amp.size(),0.);
            tables.push_back(std::move(b));return int(tables.size())-1;
        };
        for(auto& t:m.diag){
            Table& b=tables[table(t)];
            for(size_t a=0;a<b.diagonal.size();++a)b.diagonal[a]+=t.amp[a].real();
        }
        for(int j=0;j<int(m.hop.size());++j){
            int k=table(m.hop[j]);tables[k].terms.push_back(j);bucket.push_back(k);
        }
        for(auto& t:tables)t.prepare(m,compact);
        cycles.resize(m.subsets.size());
        for(size_t k=0;k<cycles.size();++k){
            auto& out=cycles[k];
            if(!m.custom[k].empty()){
                for(auto& c:m.custom[k]){
                    V v;for(int r:c.replicas)v.push_back(r*m.n+c.site);
                    out.push_back(std::move(v));
                }
            }else for(int i=0;i<m.n;++i){
                V v;
                for(int r=0;r<m.alpha;++r){
                    int j=r*m.n+i;
                    if(m.subsets[k][i])v.push_back(j);else out.push_back({j});
                }
                if(!v.empty())out.push_back(std::move(v));
            }
        }
        old.w.root.resize(L);
        old.seam=(seed%2)?int(cycles.size())-1:0;
        for(auto& c:cycles[old.seam]){
            int d=m.dim[c.front()%m.n],v=(seed/2)%3==0?0:(seed/2)%3==1?d-1:integer(d);
            for(int j:c)old.w.root[j]=v;
        }
        evaluate(old);
    }
    double diagonal(const V& z)const{
        double x=0.;for(int r=0;r<L;r+=m.n)for(auto& b:tables)x+=b.diagonal[b.index(z,r)];
        return x;
    }
    void evaluate(Physical& s)const{
        V z=s.w.root;
        s.nodes={diagonal(z)};
        for(auto h:s.w.hops){
            auto& t=m.hop[h.term];
            require(t.at(z,h.copy*m.n,m.dim)!=C(0.),"zero path");
            t.apply(z,h.copy*m.n,m.dim);s.nodes.push_back(diagonal(z));
        }
        for(auto& v:cycles[s.seam])for(size_t j=0;j<v.size();++j)
            require(z[v[j]]==s.w.root[v[(j+1)%v.size()]],"broken closure");
        double lo=*std::max_element(s.nodes.begin(),s.nodes.end());
        double hi=lo+double(s.nodes.size())/m.beta;
        for(int it=0;it<60;++it){
            double x=(lo+hi)*.5;if(x==lo || x==hi)break;
            double sum=0.;for(double v:s.nodes)sum+=1./(x-v);
            if(sum>m.beta)lo=x;else hi=x;
        }
        s.lam=hi;
        D scaled=s.nodes;double corr=0.;
        for(double& x:scaled){
            require(x>=0 && x<hi && std::isfinite(hi),"bad diagonal scale");
            corr+=std::log((hi-x)/hi);x*=m.beta;
        }
        int q=int(s.w.hops.size());
        s.base=log_scaled_dd(scaled)+q*std::log(m.beta)-std::lgamma(q+1.)+corr;
        require(std::isfinite(s.base),"invalid PMR correction");
    }
    void insert(int r,int k,int j,const V& z){
        auto& t=tables[k];int d=int(t.sites.size());
        Event e{r,k,0,-1,-1,{}};
        if(t.flat){
            V ids;
            for(int c:t.classes){
                if(c==int(ids.size()))ids.push_back(interior.add());
                e.legs.push_back({ids[c],0,1});
            }
        }else{
            // The mate is independent of the current transition on this support.
            size_t code=t.index(z,r*m.n);
            V a=t.digits(code);
            for(int p=0;p<int(t.rows.size());++p){
                const Row& row=t.rows[p];
                if(row.term==j && std::equal(a.begin(),a.end(),row.legs.begin())){e.current=p;break;}
            }
            require(e.current>=0,"missing transition");
            auto it=std::upper_bound(t.cdf.begin(),t.cdf.end(),u()*t.cdf.back());
            e.partner=std::min(int(it-t.cdf.begin()),int(t.rows.size())-1);
            if(e.current!=e.partner)e.var=interior.add();
            for(int p=0;p<2*d;++p)e.legs.push_back({e.var,t.rows[e.current].legs[p],t.rows[e.partner].legs[p]});
        }
        for(int i=0;i<d;++i){
            int pos=r*m.n+t.sites[i];
            if(touched[pos])interior.wire(last[pos],e.legs[i]);
            else first[pos]=e.legs[i];
            last[pos]=e.legs[i+d];touched[pos]=1;
        }
        events.push_back(std::move(e));
    }
    void decorate(){
        events.clear();interior=Links{};first.resize(L);last.resize(L);touched.assign(L,0);
        V z=old.w.root;
        for(size_t i=0;i<old.nodes.size();++i){
            while(u()*old.lam<old.nodes[i]){
                require(events.size()<1000000,"length guard");
                double v=u()*old.nodes[i];int table=-1,copy=-1;
                for(int r=0;r<m.alpha && table<0;++r)for(int k=0;k<int(tables.size());++k){
                    auto& t=tables[k];v-=t.diagonal[t.index(z,r*m.n)];
                    if(v<0){table=k;copy=r;break;}
                }
                require(table>=0,"diagonal draw lost precision");
                insert(copy,table,-1,z);
            }
            if(i==old.w.hops.size())break;
            auto h=old.w.hops[i];insert(h.copy,bucket[h.term],h.term,z);
            m.hop[h.term].apply(z,h.copy*m.n,m.dim);
        }
        require(interior.ok,"original incompatible with own decoration");
    }
    Closure close(int k)const{
        Closure out;out.links=interior;out.roots.resize(L);
        auto& g=out.links;
        for(auto& v:cycles[k]){
            int prev=-1;
            for(int j:v)if(touched[j])prev=j;
            if(prev<0){
                out.log_count+=std::log(m.dim[v.front()%m.n]);
                out.untouched.push_back(v.front());
                for(int j:v)out.roots[j]={-1,v.front(),v.front()};
                continue;
            }
            for(int j:v){
                out.roots[j]=last[prev];
                if(touched[j]){g.wire(last[prev],first[j]);prev=j;}
            }
        }
        if(!g.ok){out.log_count=neg_inf;out.phase=0.;return out;}
        out.log_count+=g.free*std::log(2.);
        int anchor=g.find(0);
        std::vector<std::array<C,2>> products(g.parent.size(),{1.,1.});
        for(auto& e:events)if(!tables[e.table].flat){
            auto& rows=tables[e.table].rows;
            int root=g.find(e.var),p=g.parity[e.var];
            products[root][p]*=rows[e.current].phase;
            products[root][1-p]*=rows[e.partner].phase;
        }
        out.phase=products[anchor][g.parity[0]];
        for(int i=0;i<int(g.parent.size());++i)if(i!=anchor && g.parent[i]<0)
            out.phase*=(products[i][0]+products[i][1])*.5;
        return out;
    }
    Physical draw(int k){
        Closure c=close(k);
        auto& g=c.links;require(g.ok,"selected incompatible seam");
        V bits(g.parent.size()),idle(L);
        int anchor=g.find(0);bits[anchor]=g.parity[0];
        for(int i=0;i<int(bits.size());++i)if(g.parent[i]<0 && i!=anchor)bits[i]=integer(2);
        auto choice=[&](int i){int a=g.find(i);return bits[a]^g.parity[i];};
        auto read=[&](Leg l){return l.var<0?idle[l.a]:l.value(choice(l.var));};
        Physical next;next.seam=k;next.w.root.resize(L);
        for(int i:c.untouched)idle[i]=integer(m.dim[i%m.n]);
        for(int i=0;i<L;++i)next.w.root[i]=read(c.roots[i]);
        for(auto& e:events){
            auto& t=tables[e.table];int j;
            if(t.flat){
                V legs;for(auto l:e.legs)legs.push_back(read(l));
                j=t.lookup.at(legs);
            }else j=t.rows[choice(e.var)?e.partner:e.current].term;
            if(j!=-1)next.w.hops.push_back({e.copy,j});
        }
        evaluate(next);return next;
    }
    void step(){
        decorate();
        int n=int(events.size()),K=int(cycles.size());
        prob.resize(K);phase.resize(K);
        for(int i=0;i<K;++i){
            Closure c=close(i);
            prob[i]=m.log_bias[i]+c.log_count;phase[i]=c.phase;
        }
        require(std::isfinite(prob[old.seam]),"lost previous seam");
        double peak=*std::max_element(prob.begin(),prob.end()),total=0.;
        int lastpositive=-1;
        for(int i=0;i<K;++i){
            total+=(prob[i]=std::exp(prob[i]-peak));
            if(prob[i]>0)lastpositive=i;
        }
        for(auto& x:prob)x/=total;
        int k=0;double a=u();
        while(k<lastpositive && a>=prob[k])a-=prob[k++];
        Physical next=draw(k);
        double prev=old.logR(n);
        omega=std::exp(n*std::log(m.beta)-std::lgamma(n+1.)-prev);
        require(std::isfinite(omega),"weight overflow");
        accepted=std::log(u())<next.logR(n)-prev;
        changed=accepted && old.seam!=k;
        altered=accepted && (old.w.hops.size()!=next.w.hops.size() ||
            !std::equal(old.w.hops.begin(),old.w.hops.end(),next.w.hops.begin(),
                   [](Letter a,Letter b){return a.copy==b.copy && a.term==b.term;}));
        joined=changed && altered;
        if(accepted)old=std::move(next);
    }
};
} // namespace pmr::paired

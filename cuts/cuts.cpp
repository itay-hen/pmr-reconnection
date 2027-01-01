// Reduced partition function of one subsystem from a PMR sequence with cuts, at all
// temperatures of a ladder which ends at the temperature of the input file.
//   cuts INPUT SUBSYSTEM SEED SWEEPS [--no-swaps] [--no-cut-moves]
// SUBSYSTEM is the number of one of the subsystems listed in INPUT (0: the empty one).
// Model input, divided differences and fundamental cycles are those of the repository.
#include "pmr.hpp"
#include "cycles.hpp"
#include <cstdio>
#include <iostream>
#include <cstring>
#include <ctime>
using namespace pmr;

struct Config { V root; std::vector<V> seg; };          // alpha initial states, alpha segments
struct Weight {                                         // relative to the reference law
    double log=neg_inf; C phase=1.; std::vector<D> e;
    std::vector<V> from; D part; std::vector<C> turn;    // initial state, weight and phase of each segment
};

struct Cuts {
    const Model& m; const V& in; const std::vector<V>& cyc; double beta;
    std::mt19937_64 gen; Config c; Weight w;
    std::vector<std::vector<char>> near;                  // near[g][h]: families g and h have a site in common
    Cuts(const Model& m,const V& in,const std::vector<V>& cyc,double b,uint64_t s):m(m),in(in),cyc(cyc),beta(b),gen(s) {
        c.root.resize(m.n*m.alpha);c.seg.resize(m.alpha);
        int F=m.groups.size();std::vector<std::vector<char>> on(F,std::vector<char>(m.n));
        for(auto& h:m.hop)for(int i:h.sites)on[h.group][i]=1;
        near.assign(F,std::vector<char>(F));
        for(int g=0;g<F;++g)for(int h=0;h<F;++h)for(int i=0;i<m.n;++i)if(on[g][i]&&on[h][i])near[g][h]=1;
        for(int j=0;j<int(c.root.size());++j)c.root[j]=integer(m.dim[j%m.n]);
        w=weight(c,false);
    }
    int integer(int n){return std::uniform_int_distribution<int>(0,n-1)(gen);}
    double uniform(){return (gen()>>11)*0x1p-53;}
    static double dds(const std::vector<D>& e,double b) {
        double v=0.;thread_local D t;
        for(auto& s:e){t=s;for(double& u:t)u*=b;v+=log_scaled_dd(t);}
        return v;
    }
    Weight weight(const Config& x,bool reuse=true) const {
        Weight out;int n=m.n;
        V a(x.root.begin(),x.root.begin()+n),start=a;
        out.e.resize(m.alpha);out.from.resize(m.alpha);out.part.resize(m.alpha);out.turn.resize(m.alpha,1.);
        for(int r=0;r<m.alpha;++r){                       // closure and the initial state of every segment
            // A is inherited from the preceding segment, B starts anew
            if(r)for(int i=0;i<n;++i)if(!in[i])a[i]=x.root[r*n+i];
            out.from[r]=a;
            for(int t:x.seg[r])m.hop[t].apply(a,0,m.dim);
            for(int i=0;i<n;++i)if(!in[i]&&a[i]!=out.from[r][i])return out;
        }
        for(int i=0;i<n;++i)if(in[i]&&a[i]!=start[i])return out;
        double total=0.;
        for(int r=0;r<m.alpha;++r){
            if(reuse&&w.log!=neg_inf&&out.from[r]==w.from[r]&&x.seg[r]==c.seg[r]){
                out.e[r]=w.e[r];out.part[r]=w.part[r];out.turn[r]=w.turn[r];
            } else {
                V z=out.from[r];double e=m.classical(z,0),ratio=0.;out.e[r].push_back(e);
                for(int t:x.seg[r]){
                    const Term& h=m.hop[t];C v=h.at(z,0,m.dim);double a=std::abs(v);
                    if(!a)return out;
                    ratio+=std::log(a/h.rate);out.turn[r]*=v/a;
                    for(int d:m.touch[t])e-=m.diag[d].at(z,0,m.dim).real();
                    h.apply(z,0,m.dim);
                    for(int d:m.touch[t])e+=m.diag[d].at(z,0,m.dim).real();
                    out.e[r].push_back(e);
                }
                thread_local D t;t=out.e[r];for(double& u:t)u*=beta;
                out.part[r]=ratio+log_scaled_dd(t);
            }
            total+=out.part[r];out.phase*=out.turn[r];
        }
        out.log=total;return out;
    }
    void fresh(V& s,int group,const std::vector<char>* set=0) {  // one segment: a family, a set of families or all
        auto in=[&](int j){return set?bool((*set)[m.hop[j].group]):group<0||m.hop[j].group==group;};
        V keep,add,r;
        for(int t:s)if(!in(t))keep.push_back(t);
        for(int j=0;j<int(m.hop.size());++j)if(in(j))
            for(int k=std::poisson_distribution<int>(beta*m.hop[j].rate)(gen);k>0;--k)add.push_back(j);
        std::shuffle(add.begin(),add.end(),gen);
        size_t a=0,b=0;
        while(a<keep.size()||b<add.size())
            r.push_back(integer(int(keep.size()-a+add.size()-b))<int(keep.size()-a)?keep[a++]:add[b++]);
        s.swap(r);
    }
    bool step(bool cutmoves) {
        Config x=c;double extra=0.;int k=integer(100),al=m.alpha;
        if(k<5){for(int j=0;j<int(x.root.size());++j)x.root[j]=integer(m.dim[j%m.n]);for(auto& s:x.seg)fresh(s,-1);}
        else if(k<30||m.hop.empty()){int i=integer(m.n);for(int r=0;r<al;++r)x.root[r*m.n+i]=integer(m.dim[i]);}
        else if(k<45){int g=integer(int(m.groups.size()));for(auto& s:x.seg)fresh(s,g);}
        else if(k<55){                                    // all families acting on the sites of one family
            auto& g=near[integer(int(near.size()))];
            if(integer(2))for(auto& s:x.seg)fresh(s,0,&g);else fresh(x.seg[integer(al)],0,&g);
        }
        else if(k<70)fresh(x.seg[integer(al)],integer(int(m.groups.size())));
        else if(k<80){                                    // exchange two operators of the whole sequence
            int q=0;for(auto& s:x.seg)q+=s.size();if(!q)return false;
            int a=integer(q),b=integer(q);int *p=0,*o=0;
            for(auto& s:x.seg){int l=s.size();if(a>=0&&a<l)p=&s[a];if(b>=0&&b<l)o=&s[b];a-=l;b-=l;}
            std::swap(*p,*o);
        } else if(k<90||cyc.empty()){                     // move one cut
            if(!cutmoves)return false;
            int r=integer(al-1);V& s=x.seg[r];V& t=x.seg[r+1];V u=s;u.insert(u.end(),t.begin(),t.end());
            int p=integer(int(u.size())+1);if(p==int(s.size()))return false;
            extra=std::lgamma(s.size()+1.)+std::lgamma(t.size()+1.)-std::lgamma(p+1.)-std::lgamma(u.size()-p+1.);
            s.assign(u.begin(),u.begin()+p);t.assign(u.begin()+p,u.end());
        } else {                                          // cycle completion within one segment
            V rest=cyc[integer(int(cyc.size()))],&s=x.seg[integer(al)];
            int l=rest.size(),h=integer(l+1),a=s.size();if(h>a)return false;
            int p=integer(a-h+1);
            for(int i=p;i<p+h;++i){auto f=std::find(rest.begin(),rest.end(),s[i]);if(f==rest.end())return false;extra-=std::log(m.hop[*f].rate);rest.erase(f);}
            for(int t:rest)extra+=std::log(m.hop[t].rate);
            std::shuffle(rest.begin(),rest.end(),gen);
            s.erase(s.begin()+p,s.begin()+p+h);s.insert(s.begin()+p,rest.begin(),rest.end());
            int z=l-h;extra+=(z-h)*std::log(beta)+std::lgamma(a+1.)-std::lgamma(a-h+z+1.)+std::lgamma(z+1.)-std::lgamma(h+1.);
        }
        Weight y=weight(x);
        if(y.log==neg_inf||std::log(uniform())>=y.log-w.log+extra)return false;
        c=std::move(x);w=std::move(y);return true;
    }
    int length() const {int q=0;for(auto& s:c.seg)q+=s.size();return q;}
    double logw(double b) const {return length()*std::log(b)+dds(w.e,b);}
};
// Root of Bennett's equation. u=log(w'/w) sampled with w, d=log(w/w') sampled with w'.
double bennett(const std::vector<float>& u,const std::vector<float>& d,size_t a,size_t b) {
    double lo=-1e4,hi=1e4;
    for(int k=0;k<70;++k){
        double x=(lo+hi)/2,f=0.;
        for(size_t i=a;i<b;++i)f+=1/(1+std::exp(std::min(700.,x-u[i])))-1/(1+std::exp(std::min(700.,-x-d[i])));
        (f>0?lo:hi)=x;
    }
    return (lo+hi)/2;
}
int main(int argc,char** argv) try {
    require(argc>=5,"cuts INPUT SUBSYSTEM SEED SWEEPS [--no-swaps] [--no-cut-moves]");
    bool swaps=true,moves=true;for(int i=5;i<argc;++i){if(!strcmp(argv[i],"--no-swaps"))swaps=false;else if(!strcmp(argv[i],"--no-cut-moves"))moves=false;else require(false,"option");}
    std::ifstream f(argv[1]);Model m(f);V in=m.subsets.at(std::stoi(argv[2]));
    uint64_t seed=std::stoull(argv[3]);int S=std::stoi(argv[4]),warm=S/8;
    Cycles cy(m);
    // Mean sequence length of the reference law, with the half-width of every diagonal term added.
    // The ladder spaces its square root evenly so that neighbors differ by one standard deviation.
    double L=0.;for(auto& h:m.hop)L+=h.rate;
    for(auto& a:m.diag){double lo=1e300,hi=-1e300;for(C v:a.amp){lo=std::min(lo,v.real());hi=std::max(hi,v.real());}L+=(hi-lo)/2;}
    L*=m.alpha*m.beta;int K=std::max(1,int(std::ceil(2*std::sqrt(L))));
    std::vector<Cuts> x;x.reserve(K);std::seed_seq q{uint32_t(seed),uint32_t(seed>>32),uint32_t(54)};
    std::vector<uint32_t> sd(2*K+2);q.generate(sd.begin(),sd.end());
    for(int j=0;j<K;++j)x.emplace_back(m,in,cy.basis,m.beta*(j+1.)*(j+1)/K/K,(uint64_t(sd[2*j])<<32)|sd[2*j+1]);
    std::mt19937_64 g((uint64_t(sd[2*K])<<32)|sd[2*K+1]);
    std::vector<std::vector<float>> up(K),dn(K);std::vector<std::vector<std::complex<float>>> ph(K);
    std::vector<float> zero;D len(K),acc(K),ex(K);
    V who(K),dir(K),shift(m.groups.size());for(int j=0;j<K;++j)who[j]=j;dir[0]=1;long trips=0;D occ(shift.size()),chg(shift.size());std::vector<V> old(shift.size());
    int T=m.n+int(m.groups.size());clock_t t0=clock();
    for(int s=-warm;s<S;++s){
        D u(K),d(K);
        for(int j=0;j<K;++j){for(int t=0;t<T;++t)acc[j]+=x[j].step(moves);
            double o=x[j].logw(x[j].beta);if(j+1<K)u[j]=x[j].logw(x[j+1].beta)-o;if(j)d[j]=x[j].logw(x[j-1].beta)-o;}
        if(s>=0){
            zero.push_back(x[0].length()?0.:std::exp(-x[0].logw(x[0].beta)));
            for(int j=0;j<K;++j){up[j].push_back(u[j]);dn[j].push_back(d[j]);ph[j].push_back(std::complex<float>(x[j].w.phase));len[j]+=x[j].length();}
            // displacement of each family at the target temperature
            std::vector<V> now(m.groups.size(),V(m.n));
            for(auto& sg:x[K-1].c.seg)for(int t:sg)m.hop[t].apply(now[m.hop[t].group],0,m.dim);
            for(size_t k=0;k<now.size();++k){for(int v:now[k])if(v){++occ[k];break;}if(s&&now[k]!=old[k])++chg[k];}old=now;
        }
        if(swaps)for(int j=(s&1);j+1<K;j+=2)if(std::log((g()>>11)*0x1p-53)<u[j]+d[j+1]){
            std::swap(x[j].c,x[j+1].c);x[j].w=x[j].weight(x[j].c,false);x[j+1].w=x[j+1].weight(x[j+1].c,false);std::swap(who[j],who[j+1]);if(s>=0)ex[j]+=2;}
        if(K>1){int a=who[0],b=who[K-1];if(dir[a]==2&&s>=0)++trips;dir[a]=1;if(dir[b]==1)dir[b]=2;}
    }
    double l0=0.;for(int i=0;i<m.n;++i)l0+=(in[i]?1:m.alpha)*std::log(m.dim[i]);
    printf("{\"subsystem\":%s,\"seed\":%llu,\"sweeps\":%d,\"steps\":%d,\"K\":%d,\"cycles\":%zu,\"cpu\":%.3f,\"trips\":%ld",argv[2],(unsigned long long)seed,S,T,K,cy.basis.size(),double(clock()-t0)/CLOCKS_PER_SEC,trips);
    auto list=[&](const char* n,auto fn,int c){printf(",\"%s\":[",n);for(int j=0;j<c;++j)printf("%s%.9g",j?",":"",double(fn(j)));printf("]");};
    list("beta",[&](int j){return x[j].beta;},K);
    size_t ends[3][2]={{0,size_t(S)},{0,size_t(S/2)},{size_t(S/2),size_t(S)}};const char* nm[3]={"lnG","lnG_first","lnG_second"};
    for(int k=0;k<3;++k){D v(K);size_t a=ends[k][0],b=ends[k][1];double e=0.;for(size_t i=a;i<b;++i)e+=zero[i];
        v[0]=l0-std::log(e/(b-a));for(int j=1;j<K;++j)v[j]=v[j-1]+bennett(up[j-1],dn[j],a,b);list(nm[k],[&](int j){return v[j];},K);}
    for(int p=0;p<2;++p)list(p?"im":"re",[&](int j){double v=0.;for(auto z:ph[j])v+=p?z.imag():z.real();return v/S;},K);
    list("length",[&](int j){return len[j]/S;},K);list("accept",[&](int j){return acc[j]/T/(S+warm);},K);list("swap",[&](int j){return ex[j]/S;},K-1);
    list("displaced",[&](int k){return occ[k]/S;},int(occ.size()));list("changes",[&](int k){return chg[k];},int(chg.size()));
    printf("}\n");
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

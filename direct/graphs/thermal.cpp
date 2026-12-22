// Thermal replica seams, on one ordered word tagged by replica.
// Divided differences are evaluated by the unmodified overlapPT header.
#include "divided.hpp"
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <iomanip>
#include <utility>
using Vec=std::vector<int>;
using std::vector;
struct Union {
    Vec p;
    int k=0;
    void init(int n){p.assign(n,-1); k=n;}
    int add(){p.push_back(-1); ++k; return int(p.size())-1;}
    int find(int x){
        int y=x;
        while (p[y]>=0) y=p[y];
        while (x!=y){int z=p[x];p[x]=y;x=z;}
        return y;
    }
    void join(int x,int y){
        x=find(x);y=find(y);if(x==y)return;
        if(p[x]>p[y])std::swap(x,y);
        p[x]+=p[y];p[y]=x;--k;
    }
};
struct Model{
    int N,a,L,m; // sites per replica, replicas, total sites, maximum seam
    bool heis;
    double field;
    vector<std::pair<int,int>> bonds;
    vector<Vec> nb;
    Vec rank;
    Model(std::string kind,int n,int aa,int mm,double h):N(n),a(aa),L(n*aa),m(mm),
          heis(kind=="h32" || kind=="square" || kind=="rect6"),field(h),nb(L),rank(n,n){
        auto bond=[&](int i,int j){
            bonds.emplace_back(i,j);nb[i].push_back(j);nb[j].push_back(i);
        };
        int width=int(std::sqrt(n));
        if(kind=="rect6"){
            if(n!=6 || m!=3 || field!=0)throw std::invalid_argument("2 by 3 parameters");
            width=3;
            rank[0]=0;rank[1]=1;rank[3]=2;
        }else if(kind=="square"){
            if(width*width!=n || field!=0)throw std::invalid_argument("square parameters");
            for(int k=0;k<m;++k)rank[(k%width)*width+k/width]=k;
        }else if(heis){
            if(N!=9||m!=4||field!=0)throw std::invalid_argument("H32 parameters");
            rank[0]=0;rank[1]=1;rank[3]=2;rank[4]=3;
        }else{
            if(kind!="open" && kind!="ring")throw std::invalid_argument("model");
            if(kind=="ring" && n<3)throw std::invalid_argument("short ring");
            for(int i=0;i<m;++i)rank[i]=i;
        }
        for(int r=0;r<L;r+=N){
            for(int i=0;i<N-1;++i)if(!heis || (i+1)%width!=0)bond(r+i,r+i+1);
            if(heis)for(int i=0;i<N-width;++i)bond(r+i,r+i+width);
            if(kind=="ring")bond(r,r+N-1);
        }
    }
    int root(int i,int seam)const{return rank[i%N]<seam?(i+N)%L:i;}
};
struct Word{
    Vec z,hops,nodes;
    int seam=0;
    ddwords::DD dd;
};
struct Mark{int id,before,after;};
struct Chain {
    Model g;
    double beta,slope;
    bool exact;
    bool weighted=false;
    double importance=1.;
    std::mt19937_64 rng;
    Word old,trial;
    Vec spin,hist,top,color,ngaps;
    vector<Mark> marks;
    Union graph,tmp;
    vector<double> prob;
    int draws=0, accepted=0, changes=0;
    double u(){return (rng()>>11)*0x1p-53;}
    Chain(Model gg,double b,double s,bool e,uint64_t seed,int start):
        g(gg),beta(b),slope(s),exact(e),rng(seed),hist(2*g.bonds.size()+1),
        top(g.L),prob(g.m+1){
        old.z.resize(g.L);
        old.seam=start%2?g.m:0;
        for(int i=0;i<g.N;++i) old.z[i]=start/2==0?0:start/2==1?i%2:int(u()<.5);
        for(int i=g.N;i<g.L;++i)old.z[i]=old.z[i%g.N];
        evaluate(old);
    }
    void evaluate(Word& w){
        spin=w.z;
        int x=0;
        for(auto [i,j]:g.bonds)x+=2*(spin[i]==spin[j]);
        w.nodes.clear();
        w.nodes.push_back(x);
        auto flip=[&](int i){
            spin[i]^=1;
            for(int j:g.nb[i])x+=spin[i]==spin[j]?2:-2;
        };
        for(int id:w.hops){
            if(g.heis){
                auto [i,j]=g.bonds[id];
                if(spin[i]!=spin[j])throw std::logic_error("zero hopping weight");
                flip(i);flip(j);
            }else flip(id);
            w.nodes.push_back(x);
        }
        for(int i=0;i<g.L;++i)if(spin[i]!=w.z[g.root(i,w.seam)])
            throw std::logic_error("thermal closure");
        std::fill(hist.begin(),hist.end(),0);
        for(int v:w.nodes)++hist.at(v);
        // Subtract the same constant from every node. The scaled DD is invariant.
        w.dd.evaluate(hist,beta);
        w.dd.lambda+=g.field*g.L;
    }
    // Select the length of each gap, then the individual decoration labels.
    int gaps(){
        ngaps.resize(old.nodes.size());
        double lam=old.dd.lambda,mu=beta*lam,mode=std::floor(mu);
        double logmu=std::log(mu), peak=mode*logmu-std::lgamma(mode+1.);
        int count=0;
        for(;;){
            if(++count>1000000)throw std::runtime_error("lift stalled");
            int n=int(old.hops.size());
            for(size_t k=0;k<ngaps.size();++k){
                double x=old.nodes[k]+g.L*g.field;
                if(!(x>=0&&x<lam))throw std::logic_error("proposal rate");
                int d=0;
                while(u()*lam<x){
                    if(++n>5000000)throw std::length_error("word guard");
                    ++d;
                }
                ngaps[k]=d;
            }
            if(!exact || std::log(u())<=n*logmu-std::lgamma(n+1.)-peak)return count;
        }
    }
    // Both models allow equality graphs. A field vertex disconnects its legs.
    // A Heisenberg vertex links the two incoming legs and separately both outgoing legs.
    void field(int i){
        int a=top[i];top[i]=graph.add();marks.push_back({i,a,top[i]});
    }
    void pair(int id){
        auto [i,j]=g.bonds[id];int a=top[i];
        graph.join(a,top[j]);
        if(g.heis){top[i]=top[j]=graph.add();marks.push_back({id,a,top[i]});}
    }
    void build(){
        graph.init(g.L);
        std::iota(top.begin(),top.end(),0);
        spin=old.z;marks.clear();
        for(size_t k=0;k<ngaps.size();++k){
            for(int v=0;v<ngaps[k];++v){
                if(u()*(old.nodes[k]+g.L*g.field)<g.L*g.field)
                    field(int(u()*g.L));
                else{
                    if(old.nodes[k]==0)throw std::logic_error("no available bond");
                    for(;;){
                        int id=int(u()*g.bonds.size());
                        auto [i,j]=g.bonds[id];
                        if(spin[i]==spin[j]){pair(id);break;}
                    }
                }
            }
            if(k==old.hops.size())break;
            int id=old.hops[k];
            if(g.heis){
                pair(id); auto [i,j]=g.bonds[id];spin[i]^=1;spin[j]^=1;
            }else{field(id);spin[id]^=1;}
        }
        for(int i=0;i<g.L;++i)if(g.rank[i%g.N]>=g.m)graph.join(top[i],i);
    }
    void close(int k){
        tmp=graph;
        for(int i=0;i<g.L;++i)if(g.rank[i%g.N]<g.m)tmp.join(top[i],g.root(i,k));
    }
    void recolor(){
        int prev=0,base=0;
        for(int k=0;k<=g.m;++k){
            close(k);
            if(k==0)base=tmp.k;
            if(k && std::abs(tmp.k-prev)>g.a-1)throw std::logic_error("cycle bound");
            prev=tmp.k;
            prob[k]=(tmp.k-base)*std::log(2.)+slope*k;
        }
        double peak=*std::max_element(prob.begin(),prob.end()),total=0.;
        for(double& p:prob)total+=(p=std::exp(p-peak));
        for(double& p:prob)p/=total;
        double coin=u(); int k=0;
        while(k<g.m && coin>=prob[k])coin-=prob[k++];
        trial.seam=k;close(k);
        color.resize(tmp.p.size());
        for(int j=0;j<int(color.size());++j)if(tmp.p[j]<0)color[j]=rng()>>63;
        auto bit=[&](int j){return color[tmp.find(j)];};
        trial.z.resize(g.L);
        for(int i=0;i<g.L;++i)trial.z[i]=bit(i);
        trial.hops.clear();
        for(auto m:marks)if(bit(m.before)!=bit(m.after))trial.hops.push_back(m.id);
        evaluate(trial);
    }
    void sweep(){
        draws=gaps();build();recolor();
        int n=int(old.hops.size())+std::accumulate(ngaps.begin(),ngaps.end(),0);
        // The conditional graph estimator on an MH trajectory must use
        // the density ratio Q_exact/Q evaluated on the PRE-TEST word.
        if(weighted) {
            double lam=old.dd.lambda,mu=lam*beta;
            importance=std::exp(std::log(lam)+n*std::log(mu)-mu-
                                 std::lgamma(n+1.)-old.dd.log_scaled);
            if(!std::isfinite(importance))throw std::runtime_error("bad importance weight");
        }
        double logacc=exact?0.:trial.dd.correction(old.dd,beta,n);
        if(!std::isfinite(logacc))throw std::runtime_error("nonfinite correction");
        accepted=exact || std::log(u())<logacc;
        changes=accepted && old.seam!=trial.seam;
        if(accepted)std::swap(old,trial);
    }
};
#ifndef PMR_GRAPH_LIBRARY
int main(int argc,char** argv){
    if(argc!=13){std::cerr<<"model N replicas max_cut h beta slope exact|mh|weighted warm blocks block_size seed\n";return 2;}
    int n=std::stoi(argv[2]),a=std::stoi(argv[3]),m=std::stoi(argv[4]);
    double h=std::stod(argv[5]),b=std::stod(argv[6]),s=std::stod(argv[7]);
    bool e=std::string(argv[8])=="exact";
    int warm=std::stoi(argv[9]),blocks=std::stoi(argv[10]),bs=std::stoi(argv[11]);
    uint64_t seed=std::stoull(argv[12]);
    bool weighted=std::string(argv[8])=="weighted";
    if(n<1||n>5000||a<2||a>16||m<1||m>n||h<0||!(b>0)||(!e&&!weighted&&std::string(argv[8])!="mh")
       ||warm<0||blocks<1||bs<1)return 2;
    Chain c(Model(argv[1],n,a,m,h),b,s,e,seed,int(seed%6));
    c.weighted=weighted;
    for(int i=0;i<warm;++i)c.sweep();
    std::cout<<std::setprecision(16)<<"block,accept,draws,changes,order";
    for(int k=0;k<=m;++k)std::cout<<",occ"<<k;
    if(e||weighted)for(int k=0;k<=m;++k)std::cout<<",p"<<k;
    std::cout<<"\n";
    for(int j=0;j<blocks;++j){
        vector<double> row(4+(1+(e||weighted))*(m+1));
        for(int i=0;i<bs;++i){
            c.sweep();
            row[0]+=c.accepted;row[1]+=c.draws;row[2]+=c.changes;row[3]+=c.old.hops.size();
            ++row[4+c.old.seam];
            if(e||weighted)for(int k=0;k<=m;++k)row[5+m+k]+=c.importance*c.prob[k];
        }
        std::cout<<j;
        for(double r:row)std::cout<<","<<r/bs;
        std::cout<<"\n";
    }
}

#endif

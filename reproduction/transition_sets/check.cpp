#include "sets.hpp"
#include <iostream>
#include <sstream>
#include <functional>
using namespace sets;
long counts=0,zeros=0,nonreal=0,flows=0,partitions=0,points=0;
void tables_test(Update& s){
    s.choose();
    for(int k=0;k<int(s.tables.size());++k){
        auto& t=s.tables[k];auto& a=s.current(k);
        std::vector<double> sum(t.rows.size());
        for(int i=0;i<int(t.rows.size());++i){
            double base=0.;
            for(auto q:a.index[i]){
                auto& b=a.blocks[q.block];double w=q.top-base;
                require(w>0,"empty slice");sum[i]+=w;
                for(int id:b.ids){
                    double below=0.;bool found=false;
                    for(auto z:a.index[id]){
                        if(z.block==q.block){require(z.top==q.top&&below==base,"different level");found=true;}
                        below=z.top;
                    }
                    require(found,"asymmetric set");
                }
                base=q.top;
            }
            require(std::abs(sum[i]-t.rows[i].mass)<1e-12,"slice identity");++partitions;
        }
        for(auto& b:a.blocks)for(size_t x=0;x<b.ids.size();++x){
            auto& r=t.rows[b.ids[x]];
            for(size_t p=0;p<r.legs.size();++p)
                require(b.legs[p].read(x)==r.legs[p],"bad coordinate");
            ++points;
        }
        for(int h=0;h<2;++h)for(auto& cand:s.index[k].bySide[h]){
            double m=0;for(int j:cand)m+=t.rows[j].mass;
            for(int i:cand){
                double sum=0;
                for(int j:cand){
                    double w=t.rows[i].mass*t.rows[j].mass/m;
                    require(std::abs(w-t.rows[j].mass*t.rows[i].mass/m)<1e-12,"asymmetric pair");
                    sum+=w;
                }
                require(std::abs(sum-t.rows[i].mass)<1e-12,"endpoint mass");
            }
        }
    }
}
double extra(const Model& m,const Physical& s,int n){
    D nodes=s.nodes;double corr=0;
    for(double& a:nodes){corr+=std::log(s.lam-a);a*=m.beta;}
    int q=int(nodes.size())-1;
    return log_scaled_dd(nodes)+q*std::log(m.beta)-std::lgamma(q+1.)+corr-(n+1.)*std::log(s.lam);
}
void trial(Update& s,bool manual=false){
    if(!manual)s.decorate_set();
    int n=int(s.marks.size());const Model& m=s.m;
    if(n>7||s.bits>13)return;
    double init=extra(m,s.old,n);
    require(std::abs(init-s.old.logR(n))<1.e-10,"weight");
    for(int k=0;k<int(s.cycles.size());++k){
        s.close_set(k);auto& c=s.counts[k];
        long ways=0;C ph=0.;V root(s.L);
        std::function<void(int,V,C)> enumerate=[&](int i,V z,C v){
            if(i==n){
                for(auto& cycle:s.cycles[k])for(size_t j=0;j<cycle.size();++j)
                    if(z[cycle[j]]!=root[cycle[(j+1)%cycle.size()]])return;
                ++ways;ph+=v;return;
            }
            auto& e=s.marks[i];auto& t=s.tables[e.table];int d=int(t.sites.size());
            for(int id:e.a->ids){
                auto& r=t.rows[id];auto next=z;bool ok=true;
                for(int j=0;j<d;++j){
                    int l=e.copy*m.n+t.sites[j];
                    if(z[l]!=r.legs[j])ok=false;
                    next[l]=r.legs[j+d];
                }
                if(ok)enumerate(i+1,next,v*r.phase);
            }
        };
        while(true){
            enumerate(0,root,1.);int i=0;
            while(i<s.L&&++root[i]==m.dim[i%m.n]){root[i]=0;++i;}
            if(i==s.L)break;
        }
        ++counts;zeros+=!ways;
        require(std::abs(std::exp(c.logn)-ways)<1e-7,"enumeration");
        if(!ways)continue;
        Bits free=((one<<s.bits)-1)&~c.sys.pivots;
        C total=0.;long choices=0;
        for(Bits y=free;;y=(y-1)&free){
            Bits x=c.sys.solve(y);total+=s.phaseAt(x);++choices;
            auto next=s.draw_set(k,x);double back=extra(m,next,n);
            double d=next.logR(n)-s.old.logR(n);
            require(std::abs(init+std::min(d,0.)-back-std::min(-d,0.))<1e-9,"flux");++flows;
            if(y==0)break;
        }
        require(std::abs(total/double(choices)-ph/double(ways))<1e-9,"phase average");
        nonreal+=std::abs(ph.imag())>1.e-7;
    }
}
void check(std::string str){
    std::istringstream in(str);Model m(in);
    for(int a:{1,2}){
        Update s(m,53791,a);
        for(int i=0;i<360;++i){if(i%30==0)tables_test(s);s.step_set();trial(s);}
    }
}
int main(){
    std::string ternary=R"(1 3 0.87 3 4
3
1 -1 0 0 0.4 0 -0.3 0 0.1 0
1 0 0 1 0.1 0.8 0.7 0.3 0.9 0
1 0 0 2 0.9 0 0.1 -0.8 0.7 -0.3
0 0
0.5 1 0
0.35 -1 1 0 2
0.15 -1 2 0 1
)";
    std::string bond=R"(2 2 0.37 2 3
2 2
2 -1 0 1 0 0 1 0 -1 0 -1 0 1 0
2 0 0 1 1 1 2 0 0 0 0 0 2 0
0 0
0.5 1 1
0.3 2 0 1
)";
    std::string hybrid=R"(2 2 0.84 4 3
2 3
1 0 0 1 0.6 0 0.6 0
1 1 1 1 0.2 0.5 0.8 0.2 0.7 0
1 1 1 2 0.7 0 0.2 -0.5 0.8 -0.2
2 -1 0 1 0 0 1 0 -1 0 -0.1 0 0.1 0 -0.5 0 0.4 0
0 0
0.7 1 1
1.3 2 0 1
)";
    check(ternary);check(bond);check(hybrid);
    std::ifstream file("inputs/flux.txt");Model model(file);Update s(model,2937,2);
    for(int j=0;j<64;++j)tables_test(s);
    // Force two controlled supports, one in each copy of the actual mixed model.
    // Enumerate all 36^2 root assignments, including connections of nonnested cuts.
    std::ifstream in2("inputs/mixed2.txt");Model mixed(in2);
    int controlled=-1;
    for(int i=0;i<int(mixed.hop.size());++i)if(mixed.hop[i].group==4)controlled=i;
    require(controlled>=0,"controlled test needs group 4");
    for(int a:{1,2})for(int j=0;j<24;++j){
        Update u(mixed,6*(j+1),a);
        u.choose();
        for(int r:{0,1})u.insert(r,u.bucket[controlled],-1,u.old.w.root);
        trial(u,true);
    }
    require(zeros>0 && nonreal>0 && flows>100,"coverage");
    std::cout<<partitions<<" row sums, "<<points<<" coordinates, "<<counts<<" connection counts, "<<zeros<<" incompatible, "<<nonreal<<" complex, "<<flows<<" corrected flux comparisons\n";
}

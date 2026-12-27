// Independent counting of all local assignments on small decorated lists.
#include "paired.hpp"
#include <iostream>
#include <sstream>
#include <functional>
using namespace pmr;
using namespace pmr::paired;
int tests=0,empty=0,complex_cases=0,flux_tests=0;
void wires(){
    // Compare all pairs of maps {0,1} -> {0,1,2}, including constant legs.
    for(int a=0;a<3;++a)for(int b=0;b<3;++b)for(int c=0;c<3;++c)for(int d=0;d<3;++d)
    for(int mode=0;mode<4;++mode){
        Links g;int i=g.add(),j=g.add();Leg u{i,a,b},v{j,c,d};
        if(mode==1)g.tie(i,j,0);
        if(mode==2)g.tie(i,j,1);
        if(mode==3)g.tie(i,0,1);
        g.wire(u,v);
        int count=0;
        for(int x=0;x<2;++x)for(int y=0;y<2;++y){
            bool yes=u.value(x)==v.value(y) && (mode==0 || (mode==1 && x==y) ||
                           (mode==2 && x!=y) || (mode==3 && x==1));
            auto trial=g;trial.tie(i,0,x);trial.tie(j,0,y);
            require(trial.ok==yes,"wrong orientations");count+=yes;
        }
        require(count==(g.ok?(1<<g.free):0),"wrong degeneracy");
    }
}
void count(Sampler& s,int k){
    const auto& m=s.m;auto out=s.close(k);
    C total=0.;int ways=0;
    V root(s.L);
    std::function<void(size_t,V,C)> f=[&](size_t i,V z,C phase){
        if(i==s.events.size()){
            for(auto& v:s.cycles[k])for(size_t j=0;j<v.size();++j)
                if(z[v[j]]!=root[v[(j+1)%v.size()]])return;
            ++ways;total+=phase;return;
        }
        auto& e=s.events[i];auto& t=s.tables[e.table];int d=int(t.sites.size());
        for(int j=0;j<int(t.rows.size());++j){
            if(!t.flat && j!=e.current && j!=e.partner)continue;
            auto& r=t.rows[j];V next=z;bool match=true;
            for(int p=0;p<d;++p){
                int l=e.copy*m.n+t.sites[p];
                match&=z[l]==r.legs[p];next[l]=r.legs[p+d];
            }
            if(match)f(i+1,next,phase*r.phase);
        }
    };
    do{
        f(0,root,1.);int l=0;
        while(l<s.L && ++root[l]==m.dim[l%m.n]){root[l]=0;++l;}
        if(l==s.L)break;
    }while(true);
    require(std::abs(std::exp(out.log_count)-ways)<1.e-8,"count disagreement");
    require(std::abs(total-double(ways)*out.phase)<1.e-9,"phase sum disagreement");
    ++tests;empty+=!ways;complex_cases+=std::abs(total.imag())>1.e-5;
}
// Compare the corrected and uncorrected local weights using a separate
// expression for Q_g. Test flux in each direction at equal decoration.
std::pair<double,double> local(const Sampler& s,const Physical& state){
    auto& m=s.m;int q=int(state.w.hops.size()),n=int(s.events.size());
    D nodes=state.nodes;double stop=0.;
    for(double& x:nodes){stop+=std::log(state.lam-x);x*=m.beta;}
    double dd=log_scaled_dd(nodes)+q*std::log(m.beta)-std::lgamma(q+1.);
    double wg=dd+stop-(n+1)*std::log(state.lam);
    require(std::abs(state.logR(n)-wg)<1.e-10,"incorrect diagonal quotient");
    double logmass=m.log_bias[state.seam]+s.close(state.seam).log_count;
    return {wg+logmass,logmass};
}
void random_checks(std::string text,bool compact,int desired){
    std::istringstream input(text);Model m(input);Sampler s(m,71231,compact);
    int flat=0;for(auto& t:s.tables)flat+=t.flat;
    require(flat==desired,"incorrect automatic decomposition");
    for(int step=0;step<260;++step){
        auto before=s.old;s.step();
        if(s.events.size()>8)continue;
        auto [li,pi]=local(s,before);
        int n=int(s.events.size());
        require(std::abs(std::log(s.omega)+li-pi-n*std::log(m.beta)+std::lgamma(n+1.))<1.e-9,"bad weight");
        for(int k=0;k<int(s.cycles.size());++k){
            count(s,k);
            if(s.prob[k]>0.){
                auto after=s.draw(k);
                auto [lj,pj]=local(s,after);
                double delta=after.logR(n)-before.logR(n);
                require(std::abs(li+pj+std::min(0.,delta)-lj-pi-std::min(0.,-delta))<1.e-9,"flux");++flux_tests;
            }
        }
    }
}
int main(){
    wires();
    // Ternary hopping with phases, including a general replica permutation.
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
    random_checks(ternary,true,0);random_checks(bond,true,1);random_checks(bond,false,0);
    random_checks(hybrid,true,1);
    require(empty>0 && complex_cases>0,"missing coverage");
    std::cout<<"324 matching checks, "<<tests<<" enumerated connection counts and phase sums, "
             <<empty<<" incompatible, "<<complex_cases<<" complex, "<<flux_tests<<" accepted-current checks.\n";
}

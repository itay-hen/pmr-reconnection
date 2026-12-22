// Compare automatic table decomposition to the existing spin kernels on
// identical decorated words. The spin implementation uses a different DD.
#define PMR_GRAPH_LIBRARY
#include "../graphs/thermal.cpp"
#include "paired.hpp"
#include <sstream>
void compare(std::istream& input,bool exchange){
    pmr::Model m(input);
    pmr::paired::Sampler s(m,79124,true);
    for(auto& t:s.tables)pmr::require(t.flat,"flat support was not recognized");
    Chain g(Model(exchange?"h32":"ring",m.n,m.alpha,int(m.subsets.size())-1,exchange?0.:.6),
            m.beta,.35,false,1342,0);
    auto id=[&](int r,int b){
        auto& v=s.tables[b].sites;
        if(v.size()==1)return r*m.n+v[0];
        auto edge=std::make_pair(r*m.n+v[0],r*m.n+v[1]);
        auto it=std::find(g.g.bonds.begin(),g.g.bonds.end(),edge);
        if(it==g.g.bonds.end()){
            std::swap(edge.first,edge.second);
            it=std::find(g.g.bonds.begin(),g.g.bonds.end(),edge);
        }
        pmr::require(it!=g.g.bonds.end(),"missing edge");
        return int(it-g.g.bonds.begin());
    };
    double error=0.;
    for(int j=0;j<500;++j){
        auto pre=s.old;s.step();
        g.old.z=pre.w.root;g.old.seam=pre.seam;g.old.hops.clear();
        for(auto h:pre.w.hops)g.old.hops.push_back(id(h.copy,s.bucket[h.term]));
        g.evaluate(g.old);
        g.graph.init(g.g.L);std::iota(g.top.begin(),g.top.end(),0);g.marks.clear();
        for(auto& e:s.events){
            int v=id(e.copy,e.table);
            if(s.tables[e.table].sites.size()==1)g.field(v);else g.pair(v);
        }
        for(int i=0;i<g.g.L;++i)if(g.g.rank[i%g.g.N]>=g.g.m)g.graph.join(g.top[i],i);
        for(int k=0;k<=g.g.m;++k){
            g.close(k);
            error=std::max(error,std::abs(s.close(k).log_count-g.tmp.k*std::log(2.)));
        }
        double l=g.old.dd.lambda;int n=int(s.events.size());
        double logw=std::log(l)+n*std::log(m.beta*l)-m.beta*l-
                      std::lgamma(n+1.)-g.old.dd.log_scaled;
        error=std::max(error,std::abs(std::log(s.omega)-logw));
        error=std::max(error,std::abs(pre.lam-l));
    }
    std::cout<<"500 common decorations for "<<m.n<<" sites, max log count, scale or log weight error "<<error<<"\n";
    pmr::require(error<1.e-9,"spin reduction failed");
}
int main(int argc,char** argv){
    if(argc==3 && std::string(argv[1])=="--count"){
        std::ifstream f(argv[2]);pmr::Model m(f);
        pmr::paired::Sampler s(m,100,true);
        int flat=0;
        for(const auto& t:s.tables)flat+=t.flat;
        std::cout<<flat<<" "<<s.tables.size()<<"\n";
        return 0;
    }
    pmr::require(argc==2,"supply the nine-spin table");
    std::ifstream h(argv[1]);compare(h,true);
    std::istringstream spin(R"(3 2 0.4 6 4
2 2 2
2 -1 0 1 0 0 1 0 -1 0 -1 0 1 0
2 -1 1 2 0 0 1 0 -1 0 -1 0 1 0
2 -1 2 0 0 0 1 0 -1 0 -1 0 1 0
1 0 0 1 0.6 0 0.6 0
1 1 1 1 0.6 0 0.6 0
1 2 2 1 0.6 0 0.6 0
0 0
0.35 1 0
0.7 2 0 1
1.05 3 0 1 2
)");
    compare(spin,false);
}

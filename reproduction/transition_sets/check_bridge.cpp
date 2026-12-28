#include "bridge.hpp"
#include <iostream>
using namespace sets;
int main(){
    // Compare the explicit physical sample to its reconstruction for arbitrary
    // choices of the unused labels. This also tests all nonzero phase factors.
    int checked=0,affineSize=0,large=0;
    for(auto file:{"mixed2","mixed3","mixed4","flux","hot","cold","six","eight"}){
        std::ifstream input(std::string("inputs/")+file+".txt");
        Model m(input);Bridge s(m,91384,4);
        for(int i=0;i<500;++i){
            s.update();s.project();
            auto& a=s.old;int k=a.seam;
            require(s.chain.cur.prob[k]>0,"zero connection chosen");
            V z=a.w.root;C ph=1.;double logh=0.;
            for(auto h:a.w.hops){
                const auto& t=m.hop[h.term];C amp=t.at(z,h.copy*m.n,m.dim);
                ph*=amp/std::abs(amp);logh+=std::log(std::abs(amp)/t.rate);
                t.apply(z,h.copy*m.n,m.dim);
            }
            auto diag=a.nodes;
            for(double& q:diag)q*=m.beta;
            V zero(m.n*m.alpha);
            double shift=s.diagonal(zero)-m.alpha*m.classical(zero,0);
            double score=m.log_bias[k]-m.log_volume[k]+logh+log_scaled_dd(diag)-shift*m.beta;
            s.lift();
            require(std::abs(ph-s.chain.cur.phase[k])<1e-9,"phase mismatch");
            require(std::abs(score-s.chain.cur.log_total-std::log(s.chain.cur.prob[k]))<1e-9,"wrong lifted weight");
            ++checked;
        }
        s.choose();
        for(int j=0;j<int(s.tables.size());++j)if(s.tables[j].sites.size()==4)
            for(auto& el:s.current(j).blocks)affineSize=std::max(affineSize,int(el.ids.size()));
    }
    // Deliberately exceed the bit budget. The overflowing local choices must
    // be singleton restrictions for both ends of the transition.
    std::ifstream input("inputs/qubit.txt");Model small(input);
    Update s(small,923,2);s.choose();
    V root(2);
    for(int i=0;i<130;++i)s.insert(i%2,0,-1,root);
    require(s.bits==64,"missing bit cutoff");
    for(auto& e:s.marks)large+=e.a==nullptr;
    for(int k=0;k<2;++k){
        s.close_set(k);auto& c=s.counts[k];
        require(c.sys.ok,"lost long sequence");
        for(int j=0;j<100;++j)s.draw_set(k,c.sys.solve(s.gen()));
    }
    std::cout<<checked<<" reconstructed full scores and phases checked, largest observed four-site set "<<affineSize<<", "<<large<<" singleton restrictions, 200 long-list closures passed.\n";
}

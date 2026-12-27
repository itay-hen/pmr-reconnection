#include "cycles.hpp"
#include <memory>
#include <iostream>
#include <iomanip>
using namespace pmr;
int main(int argc,char** argv) try {
    require(argc==6 || (argc==7 && std::string(argv[6])=="--cycles"),"Usage: direct model.txt warmup blocks steps_per_block seed [--cycles]");
    std::ifstream file(argv[1]); Model m(file);
    int warm=std::stoi(argv[2]), nb=std::stoi(argv[3]), bs=std::stoi(argv[4]);
    require(warm>=0 && nb>0 && bs>0,"bad run length");
    Chain chain(m,std::stoull(argv[5]));
    std::unique_ptr<Cycles> move;
    if(argc==7)move=std::make_unique<Cycles>(m);
    auto step=[&](){return move?move->step(chain):chain.step();};
    for(int i=0;i<warm;++i) step();
    size_t n=m.subsets.size();
    std::cout<<std::setprecision(16)<<"block,accept,q";
    for(size_t k=0;k<n;++k) std::cout<<",p"<<k<<",re"<<k<<",im"<<k;
    std::cout<<"\n";
    for(int b=0;b<nb;++b) {
        D sums(2+3*n);
        for(int i=0;i<bs;++i) {
            sums[0]+=step();sums[1]+=chain.w.hops.size();
            for(size_t k=0;k<n;++k) {
                double p=chain.cur.prob[k]; C z=p*chain.cur.phase[k];
                sums[2+3*k]+=p;sums[3+3*k]+=z.real();sums[4+3*k]+=z.imag();
            }
        }
        std::cout<<b;
        for(double v:sums) std::cout<<","<<v/bs;
        std::cout<<"\n";
    }
#ifdef PMR_V37
    std::cerr<<"v37 changes "<<chain.v37_changes<<"\n";
#endif
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }

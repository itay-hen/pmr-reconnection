#include "paired.hpp"
#include <iostream>
#include <iomanip>
using namespace pmr;
int main(int argc,char** argv) try {
    require(argc==6 || (argc==7 && std::string(argv[6])=="--pairs-only"),
            "Usage: collective model.txt warmup blocks block_size seed [--pairs-only]");
    std::ifstream f(argv[1]); Model m(f);
    int warm=std::stoi(argv[2]),blocks=std::stoi(argv[3]),steps=std::stoi(argv[4]);
    require(warm>=0 && blocks>0 && steps>0,"bad run length");
    paired::Sampler s(m,std::stoull(argv[5]),argc==6);
    for(int i=0;i<warm;++i)s.step();
    int K=int(m.subsets.size());
    std::cout<<std::setprecision(17)<<"block,accept,q,omega,seam,word,both";
    for(int k=0;k<K;++k)std::cout<<",p"<<k<<",re"<<k<<",im"<<k;
    std::cout<<"\n";
    for(int b=0;b<blocks;++b){
        D sums(6+3*K);
        for(int i=0;i<steps;++i){
            s.step();
            sums[0]+=s.accepted;sums[1]+=s.old.w.hops.size();sums[2]+=s.omega;
            sums[3]+=s.changed;sums[4]+=s.altered;sums[5]+=s.joined;
            for(int k=0;k<K;++k){
                double p=s.omega*s.prob[k];auto v=p*s.phase[k];
                sums[6+3*k]+=p;sums[7+3*k]+=v.real();sums[8+3*k]+=v.imag();
            }
        }
        std::cout<<b;for(double x:sums)std::cout<<","<<x/steps;std::cout<<"\n";
    }
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

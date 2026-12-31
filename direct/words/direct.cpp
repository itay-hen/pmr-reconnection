#include "cycles.hpp"
#include "timed.hpp"
#include "flip.hpp"
#ifndef PMR_TIMED_CAP
#define PMR_TIMED_CAP 4   // largest dimension of a two-site block
#endif
#include <memory>
#include <iostream>
#include <iomanip>
using namespace pmr;
int main(int argc,char** argv) try {
    // --timed adds the block heat bath of timed.hpp after every n steps (n sites), with n*alpha loop redraws
    // sharing one lift. --timed-only replaces the steps by it and is meant for tests.
    // --flip adds one draw of the spin-flip cluster heat bath of flip.hpp after every n steps. --flip-only replaces
    // the steps by it and is meant for tests; it is irreducible only if every hop is a cut.
    bool use_cycles=false; int timed=0,flip=0;
    for(int a=6;a<argc;++a) {
        std::string flag=argv[a];
        if(flag=="--cycles") use_cycles=true;
        else if(flag=="--timed") timed=1;
        else if(flag=="--timed-only") timed=2;
        else if(flag=="--flip") flip=1;
        else if(flag=="--flip-only") flip=2;
        else require(false,"unknown flag");
    }
    require(argc>=6,"Usage: direct model.txt warmup blocks steps_per_block seed [--cycles] [--timed|--timed-only] [--flip|--flip-only]");
    require(!(timed==2 && flip==2),"choose one of --timed-only and --flip-only");
    std::ifstream file(argv[1]); Model m(file);
    int warm=std::stoi(argv[2]), nb=std::stoi(argv[3]), bs=std::stoi(argv[4]);
    require(warm>=0 && nb>0 && bs>0,"bad run length");
    Chain chain(m,std::stoull(argv[5]));
    std::unique_ptr<Cycles> move;
    if(use_cycles)move=std::make_unique<Cycles>(m);
    std::unique_ptr<Timed> heat;
    if(timed)heat=std::make_unique<Timed>(m,PMR_TIMED_CAP);
    std::unique_ptr<Flip> cluster;
    if(flip)cluster=std::make_unique<Flip>(m);
    require(flip!=2 || !cluster->pinned,"--flip-only needs every hop to be a single-site flip of constant modulus");
    long count=0,fcount=0;
    auto step=[&]()->bool{
        if(flip==2){cluster->update(chain,1);return true;}
        if(flip && ++fcount%m.n==0)cluster->update(chain,1);
        if(timed==2){heat->update(chain,m.n*m.alpha);return true;}
        if(timed && ++count%m.n==0)heat->update(chain,m.n*m.alpha);
        return move?move->step(chain):chain.step();
    };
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
    if(heat)heat->report(std::cerr);
    if(cluster)cluster->report(std::cerr);
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }

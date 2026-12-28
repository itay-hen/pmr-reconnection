#include "bridge.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <ctime>
using namespace pmr;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv)try{
    require(argc==6,"timed input method seconds seed monitored_group");
    std::string method=argv[2];double budget=std::stod(argv[3]);
    auto seed=std::stoull(argv[4]);int group=std::stoi(argv[5]);
    require(budget>0,"invalid budget");
    auto start=Clock::now();auto cpu=std::clock();
    auto elapsed=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
    std::ifstream file(argv[1]);Model m(file);int K=int(m.subsets.size());
    std::unique_ptr<Chain> word;std::unique_ptr<sets::Bridge> bridge;Chain* w=nullptr;std::unique_ptr<sets::Update> u;
    std::unique_ptr<paired::Sampler> a;
    if(method=="word"){word=std::make_unique<Chain>(m,seed);w=word.get();}
    else if(method=="lift"||method=="mix"){
        bridge=std::make_unique<sets::Bridge>(m,seed,method=="mix"?4:0);w=&bridge->chain;
    }
    else if(method=="pairs")a=std::make_unique<paired::Sampler>(m,seed,false);
    else if(method=="auto")a=std::make_unique<paired::Sampler>(m,seed,true);
    else{
        require(method=="endpoint"||method=="affine","unknown method");
        u=std::make_unique<sets::Update>(m,seed,method=="endpoint"?1:2);
    }
    paired::Sampler* g=u?static_cast<paired::Sampler*>(u.get()):a.get();
    D re(K),im(K),pr(K);
    long warm=0,steps=0,accept=0,changes=0,slow=0,odd=0,longest=0,streak=0,trans=0;
    double accslow=0.;int nb=0,na=0,nc=0,before=-1;
    V parity(m.alpha);
    double setup=elapsed();
    auto step=[&](){
        if(bridge)return bridge->update();
        if(w)return int(w->step());
        if(u)u->step_set();else a->step();
        return g->accepted;
    };
    while(elapsed()<budget*.10){
        for(int j=0;j<16;++j)step();
        warm+=16;
    }
    double split=elapsed();
    while(elapsed()<budget){
        for(int j=0;j<16;++j){
            int ok=step();accept+=ok;na+=ok;++steps;
            if(g){nc+=g->changed;changes+=g->changed;}
            if(++nb==1024){if(g&&nc<0.05*nb){++slow;accslow+=na/1024.;}na=nc=nb=0;}
            auto& prob=w?w->cur.prob:g->prob;auto& phase=w?w->cur.phase:g->phase;
            double weight=w?1.:g->omega;
            for(int k=0;k<K;++k){
                double v=weight*prob[k];pr[k]+=v;re[k]+=v*phase[k].real();im[k]+=v*phase[k].imag();
            }
            if(group>=0){
                auto& path=w?w->w:g->old.w;
                std::fill(parity.begin(),parity.end(),0);
                for(auto h:path.hops)if(m.hop[h.term].group==group)parity[h.copy]^=1;
                int now=std::find(parity.begin(),parity.end(),1)!=parity.end();
                if(before==0&&now)++trans;
                before=now;odd+=now;streak=now?streak+1:0;longest=std::max(streak,longest);
            }
        }
    }
    double end=elapsed(),cput=double(std::clock()-cpu)/CLOCKS_PER_SEC;
    require(steps>0&&warm>0,"budget too short for initialization");
    std::cout<<std::setprecision(17);
    std::cout<<"method,seed,budget,seconds,cpu,setup,warm_seconds,warm,steps,accept,seam,blocks,slow,slow_accept,odd,entries,longest";
    for(int k=0;k<K;++k)std::cout<<",p"<<k<<",re"<<k<<",im"<<k;
    std::cout<<"\n"<<method<<","<<seed<<","<<budget<<","<<end<<","<<cput<<","<<setup<<","<<split<<","<<warm<<","<<steps<<","<<double(accept)/steps<<","<<(w?-1.:double(changes)/steps)<<","<<steps/1024<<","<<(g?slow:-1)<<","<<(slow?accslow/slow:-1.)<<","<<double(odd)/steps<<","<<trans<<","<<longest;
    for(int k=0;k<K;++k)std::cout<<","<<pr[k]/steps<<","<<re[k]/steps<<","<<im[k]/steps;
    std::cout<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

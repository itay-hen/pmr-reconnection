// Reproduce an already timed trajectory at the recorded step count,
// monitoring the global displacement of the controlled family.
#include "bridge.hpp"
#include <iostream>
#include <iomanip>
using namespace pmr;
int main(int argc,char** argv){
    require(argc==5,"replay mode seed warm steps");
    std::string name=argv[1];auto seed=std::stoull(argv[2]);
    int warm=std::stoi(argv[3]),steps=std::stoi(argv[4]);
    std::ifstream file("inputs/eight.txt");Model m(file);
    Chain w(m,seed);sets::Update g(m,seed,2);sets::Bridge l(m,seed,0);
    int visits=0,changes=0,longest=0,length=0,prev=-1,sectorChanges=0,prevSector=-1;
    double x=0.,y=0.;
    for(int i=-warm;i<steps;++i){
        if(name=="word")w.step();
        else if(name=="affine")g.step_set();
        else if(name=="lift")l.update();
        else throw std::runtime_error("unsupported");
        if(i<0)continue;
        auto& a=name=="lift"?l.chain:w;
        bool graph=name=="affine";
        const auto& path=graph?g.old.w:a.w;
        auto& p=graph?g.prob:a.cur.prob;
        auto& phase=graph?g.phase:a.cur.phase;
        double factor=graph?g.omega:1.;
        x+=factor*p[0]*phase[0].real();y+=factor*p[2]*phase[2].real();
        int flipped=0,qutrit=0;
        for(auto h:path.hops){
            auto& t=m.hop[h.term];
            if(t.group==4){flipped^=1;qutrit+=t.shift[1];}
        }
        int sector=flipped*3+qutrit%3;
        int current=sector!=0;
        visits+=current;
        if(prev==0&&current)++changes;
        if(prevSector>=0&&prevSector!=sector)++sectorChanges;
        prev=current;prevSector=sector;
        length=current?length+1:0;longest=std::max(length,longest);
    }
    std::cout<<std::setprecision(17)<<x/steps<<","<<y/steps<<","<<visits/double(steps)<<","<<changes<<","<<sectorChanges<<","<<longest<<"\n";
}

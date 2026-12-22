// Compare one scalar S2 with the measured time for BOTH PT phases.
// The first cut of the 2x2 square is a column, equivalent by reflection
// to a row. Use exactly the same labels as PT by assigning ranks here.
#define PMR_GRAPH_LIBRARY
#include "../direct/graphs/thermal.cpp"
#include "../direct/words/cycles.hpp"
#include <chrono>
#include <memory>
using Clock = std::chrono::steady_clock;
double now() {return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
int main(int argc,char** argv) try {
    if(argc!=8)throw std::invalid_argument("mode n beta model.txt seed seconds replay_steps");
    std::string mode=argv[1]; int n=std::stoi(argv[2]),m=n/2;
    double b=std::stod(argv[3]), budget=std::stod(argv[6]);
    uint64_t seed=std::stoull(argv[5]),limit=std::stoull(argv[7]);
    double t0=now();
    constexpr double slope=.35;
    std::unique_ptr<Chain> g;
    std::unique_ptr<pmr::Model> model;
    std::unique_ptr<pmr::Chain> w;
    std::unique_ptr<pmr::Cycles> cycles;
    if(mode=="graph"){
        Model net(n==9?"h32":n==6?"rect6":"square",n,2,m,0.);
        if(n==4){net.rank.assign(4,4);net.rank[0]=0;net.rank[1]=1;}
        g=std::make_unique<Chain>(net,b,slope,false,seed,int(seed%6));
        g->weighted=true;
    } else if(mode=="word" || mode=="cycle"){
        std::ifstream input(argv[4]);model=std::make_unique<pmr::Model>(input);
        if(model->n!=n || model->beta!=b || int(model->subsets.size())!=m+1)
            throw std::invalid_argument("inconsistent parameters");
        w=std::make_unique<pmr::Chain>(*model,seed);
        if(mode=="cycle")cycles=std::make_unique<pmr::Cycles>(*model);
    } else throw std::invalid_argument("unknown method");
    auto update=[&](){return cycles?cycles->step(*w):w->step();};
    int warm=g?1024:8192;
    for(int j=0;j<warm;++j){if(g)g->sweep();else update();}
    double warmtime=now()-t0;
    double x=0,y=0,q=0,wt=0,accept=0;
    uint64_t count=0; int block=0;
    // Capture the running sums, including zero or unresolved endpoints.
    // Blocks are for diagnostics only. Full runs are the statistical units.
    std::cout<<std::setprecision(17)<<"count,seconds,warm,x,y,weight,order,accept,S\n";
    for(;;){
        for(int j=0;j<64;++j){
            if(g){
                g->sweep(); x+=g->importance*g->prob.front(); y+=g->importance*g->prob.back();
                wt+=g->importance;q+=g->old.hops.size();accept+=g->accepted;
            }else{
                accept+=update(); x+=w->cur.prob.front(); y+=w->cur.prob.back();
                wt+=1.;q+=w->w.hops.size();
            }
        }
        count+=64;
        double estimate=slope*m-std::log(y/x);
        double elapsed=now()-t0;
        bool done=limit?count>=limit:elapsed>=budget;
        if(done || elapsed>=budget*(block+1)/32.){
            std::cout<<count<<","<<elapsed<<","<<warmtime<<","<<x<<","<<y<<","<<wt<<","<<q<<","<<accept<<","<<estimate<<"\n";
            ++block;
        }
        if(done)break;
    }
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

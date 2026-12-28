// Exercise the exact grouping implementation extracted from the timing program.
#include "regroup.hpp"
int main(){
    int checks=0;
    for(auto f:{"flux","six","eight","qubit","ring"}){
        std::ifstream input(std::string("inputs/")+f+".txt");
        Model m(input);Regroup g(m,555);auto groups=m.groups;Chain c(m,2559);
        for(int j=0;j<400;++j){
            c.step();g.select(m,!(j%2));
            auto other=m.score(c.w);
            require(c.cur.prob==other.prob && c.cur.phase==other.phase &&
                c.cur.log_total==other.log_total,"score changed with grouping");
            V seen(m.hop.size());
            for(int i=0;i<int(m.groups.size());++i){
                require(!m.groups[i].empty(),"empty family");
                for(int k:m.groups[i]){
                    require(m.hop[k].group==i && !seen[k]++,"inconsistent group");
                }
            }
            for(int count:seen)require(count==1,"missing term");
            if(!g.merged)require(groups==m.groups,"original grouping");
            else if(m.n>=4){
                require(int(m.groups.size())==m.n-2,"unexpected merged count");
                for(size_t i=0;i<groups.size();++i)for(int k:groups[i])
                    require((m.hop[k].group==m.hop[groups[0][0]].group)==(i<=2||i==4),
                            "wrong merged component");
            }
            ++checks;
        }
    }
    std::cout<<checks<<" grouping switches with invariant PMR scores and consistent families.\n";
}

#define NOMAIN
#include "mixed.cpp"
#include <map>
// counts of (connection, roots, word) for words of length <=2
int main(int,char**v){std::ifstream in(v[1]);Model m(in);Mixed x(m,atoll(v[3]),atof(v[2]));int N=atoi(v[4]);for(int i=0;i<2000;++i)x.step();std::map<std::string,long>h;
 for(int i=0;i<N;++i){x.step();auto&p=x.s.old;if(p.w.hops.size()>2)continue;std::string s=std::to_string(p.seam)+"|";for(int z:p.w.root)s+=char('0'+z);s+="|";for(auto a:p.w.hops){s+=char('0'+a.copy);s+=char('0'+a.term);}h[s]++;}
 for(auto&[k,c]:h)std::cout<<k<<" "<<c<<"\n";}

#include "words/paired.hpp"
#include <iostream>
#include <iomanip>
using namespace pmr;
// per block: seam change, frac at full connection, counts per hop group, n, lambda,
// fraction of sweeps with some replica displaced at site i, fraction with odd # of group-4 letters in some replica,
// number of group-g letters inserted+removed, free components that contain an event, by table
int main(int c,char**v){std::ifstream f(v[1]);Model m(f);int warm=atoi(v[2]),B=atoi(v[3]),S=atoi(v[4]);paired::Sampler s(m,atoll(v[5]),false);
 int K=m.subsets.size(),G=m.groups.size(),T=s.tables.size();
 if(atoll(v[5])%1000==1){for(auto&t:s.tables){std::cerr<<"table sites";for(int x:t.sites)std::cerr<<" "<<x;std::cerr<<" rows "<<t.rows.size()<<" terms";for(int x:t.terms)std::cerr<<" "<<x;std::cerr<<" mass "<<t.cdf.back()<<" diag0 "<<t.diagonal[0]<<"\n";}}
 for(int i=0;i<warm;++i)s.step();
 std::cout<<"block,accept,q,seam,full,n,lam";for(int g=0;g<G;++g)std::cout<<",g"<<g;for(int i=0;i<m.n;++i)std::cout<<",d"<<i;std::cout<<",odd4";for(int g=0;g<G;++g)std::cout<<",chg"<<g;for(int t=0;t<T;++t)std::cout<<",ev"<<t<<",free"<<t;std::cout<<"\n";
 for(int b=0;b<B;++b){D x(6+G+m.n+1+G+2*T);
  for(int i=0;i<S;++i){V a(G),z(G);for(auto h:s.old.w.hops)a[m.hop[h.term].group]++;
   s.step();for(auto h:s.old.w.hops)z[m.hop[h.term].group]++;
   int p=0;x[p++]+=s.accepted;x[p++]+=s.old.w.hops.size();x[p++]+=s.changed;x[p++]+=s.old.seam==K-1;x[p++]+=s.events.size();x[p++]+=s.old.lam;
   for(int g=0;g<G;++g)x[p++]+=z[g];
   V d(m.n*m.alpha),o(m.alpha);for(auto h:s.old.w.hops){m.hop[h.term].apply(d,h.copy*m.n,m.dim);if(m.hop[h.term].group==4)o[h.copy]^=1;}
   for(int j=0;j<m.n;++j){int q=0;for(int r=0;r<m.alpha;++r)q|=d[r*m.n+j]!=0;x[p++]+=q;}
   x[p++]+=std::count(o.begin(),o.end(),1)>0;
   for(int g=0;g<G;++g)x[p++]+=a[g]!=z[g];
   auto cl=s.close(K-1);int an=cl.links.find(0);
   for(auto&e:s.events){x[p+2*e.table]++;x[p+2*e.table+1]+=e.var!=0&&cl.links.find(e.var)!=an;}
  }
  std::cout<<b;for(double y:x)std::cout<<","<<y/S;std::cout<<"\n";}
}

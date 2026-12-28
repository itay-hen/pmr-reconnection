// Mixture of the collective pairs update and one Sec. III word update.
// At each step a Sec. III update is made with FIXED probability f, chosen by a separate generator and
// independent of the state. Both kernels leave eta_A|L_A| invariant, hence so does the mixture.
// usage: mixed model f warm blocks size seed odd_group [prep restart_seed]
#include "words/paired.hpp"
#include <iostream>
#include <iomanip>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
using namespace pmr;
struct Mixed{
    const Model& m;paired::Sampler s;Chain c;std::mt19937_64 pick;double f;
    D est;std::vector<C> ph;bool word=false,acc=false,chg=false;
    Mixed(const Model& mm,uint64_t seed,double ff):m(mm),s(mm,seed,false),c(mm,seed^0x9e3779b97f4a7c15ULL),pick(seed^0xd1b54a32d192ed03ULL),f(ff){}
    void word_step(){
        // Labels not fixed by the connection are uniform given the physical state.
        Word w=s.old.w;
        for(auto& v:s.cycles[s.old.seam])for(size_t j=1;j<v.size();++j)w.root[v[j]]=c.integer(m.dim[v[0]%m.n]);
        c.w=w;c.cur=m.score(w);acc=c.step();
        est=c.cur.prob;ph=c.cur.phase;
        double a=c.uniform();int k=0,last=0;for(int i=0;i<int(est.size());++i)if(est[i]>0)last=i;
        while(k<last&&a>=est[k])a-=est[k++];
        while(est[k]==0)++k;
        paired::Physical p;p.seam=k;p.w=c.w;
        V d(m.n*m.alpha);for(auto h:p.w.hops)m.hop[h.term].apply(d,h.copy*m.n,m.dim);
        for(auto& v:s.cycles[k])for(size_t j=1;j<v.size();++j)p.w.root[v[j]]=(p.w.root[v[j-1]]+d[v[j-1]])%m.dim[v[0]%m.n];
        s.evaluate(p);chg=k!=s.old.seam;s.old=std::move(p);
    }
    void step(){
        word=f>0&&((pick()>>11)*0x1p-53)<f;
        if(word)word_step();
        else{s.step();est=s.prob;ph=s.phase;for(auto&x:est)x*=s.omega;acc=s.accepted;chg=s.changed;}
    }
    bool odd(int g)const{V o(m.alpha);for(auto h:s.old.w.hops)if(m.hop[h.term].group==g)o[h.copy]^=1;for(int x:o)if(x)return true;return false;}
};
#ifndef NOMAIN
int main(int n,char**v)try{
    std::ifstream in(v[1]);Model m(in);double f=atof(v[2]);int warm=atoi(v[3]),B=atoi(v[4]),S=atoi(v[5]),g=atoi(v[7]);
    Mixed x(m,strtoull(v[6],0,10),f);std::cout<<std::setprecision(12);
    if(n>8){ // continue from a stored frozen state; report first passage to no odd replica
        for(int i=0;i<atoi(v[8]);++i)x.s.step();
        uint64_t r=strtoull(v[9],0,10);x.s.gen.seed(r);x.c.gen.seed(r^0x9e3779b97f4a7c15ULL);x.pick.seed(r^0xd1b54a32d192ed03ULL);
        long t=0;bool o0=x.odd(g);while(x.odd(g)&&t<warm){x.step();++t;}
        std::cout<<o0<<","<<t<<","<<x.odd(g)<<"\n";return 0;
    }
    for(int i=0;i<warm;++i)x.step();
    int K=m.subsets.size();
    std::cout<<"block,word,acc_pair,acc_word,q,chg,chg_pair,full,odd";for(int k=0;k<K;++k)std::cout<<",p"<<k<<",re"<<k;std::cout<<"\n";
    for(int b=0;b<B;++b){D a(8+2*K);
        for(int i=0;i<S;++i){x.step();a[0]+=x.word;a[x.word?2:1]+=x.acc;a[3]+=x.s.old.w.hops.size();a[4]+=x.chg;if(!x.word)a[5]+=x.chg;a[6]+=x.s.old.seam==K-1;a[7]+=x.odd(g);
            for(int k=0;k<K;++k){a[8+2*k]+=x.est[k];a[9+2*k]+=x.est[k]*x.ph[k].real();}}
        double w=a[0];a[1]/=std::max(1.,S-w);a[2]/=std::max(1.,w);a[5]/=std::max(1.,S-w);for(int j:{0,3,4,6,7})a[j]/=S;for(int k=0;k<2*K;++k)a[8+k]/=S;
        std::cout<<b;for(double y:a)std::cout<<","<<y;std::cout<<"\n";}
    rusage_info_v4 r;proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t*)&r);rusage u;getrusage(RUSAGE_SELF,&u);
    std::cout<<"#cost,"<<r.ri_instructions<<","<<r.ri_cycles<<","<<u.ru_utime.tv_sec+u.ru_utime.tv_usec*1e-6<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
#endif

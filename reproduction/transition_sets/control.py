"""Generate a timing driver that changes only the grouping of the direct proposals."""
from pathlib import Path
template=Path("timed.cpp").read_text()
def patch(a,b):
    global template
    assert template.count(a)==1
    template=template.replace(a,b)
patch("using Clock=",r"""
// The Hamiltonian, the reference Poisson law and both scores are independent of group IDs.
struct Regroup {
    V tags;
    std::vector<V> families;
    std::mt19937_64 engine;
    bool merged=false;
    Regroup(const Model& m,uint64_t seed):engine(seed^0x6c23a07823f231e9ULL){
        const int G=int(m.groups.size());
        V parent(G),touch(m.n,-1),id(G,-1);
        std::iota(parent.begin(),parent.end(),0);
        auto find=[&](int u){while(parent[u]!=u)u=parent[u];return u;};
        for(const auto& t:m.hop)for(size_t i=0;i<t.sites.size();++i)if(t.shift[i]){
            int& last=touch[t.sites[i]];
            if(last>=0)parent[find(t.group)]=find(last);
            last=t.group;
        }
        int count=0;
        for(int i=0;i<G;++i)if(id[find(i)]<0)id[find(i)]=count++;
        families.resize(count);
        for(size_t i=0;i<m.hop.size();++i){
            int k=id[find(m.hop[i].group)];
            tags.push_back(k);families[k].push_back(int(i));
        }
    }
    void select(Model& m,bool use){
        if(use==merged)return;
        for(size_t i=0;i<tags.size();++i)std::swap(m.hop[i].group,tags[i]);
        m.groups.swap(families);merged=use;
    }
};
using Clock=""")
patch('    if(method=="word"){', '''    std::unique_ptr<Regroup> regroup;
    bool blend=method=="blend";
    if(blend || method=="merged"){
        require(group<0,"parity monitor uses original group IDs");
        regroup=std::make_unique<Regroup>(m,seed);
        if(!blend)regroup->select(m,true);
    }
    if(method=="word"||regroup){''')
patch('        if(w)return int(w->step());','''        if(blend)regroup->select(m,regroup->engine()&1);
        if(w)return int(w->step());''')
Path('control.cpp').write_text(template)
Path('regroup.hpp').write_text(template[:template.index('using Clock=')])

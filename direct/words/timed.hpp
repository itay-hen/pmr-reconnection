// Timed block heat bath for the direct replica-reconnection sampler (opt-in, flag --timed).
//
// The chain samples the sum over connections of the absolute path weights. The update first draws one
// connection with its conditional probability, which fixes how the copies are glued, and then lifts the word
// to event times drawn from their exact conditional law. Under a fixed connection the history of a site is a
// closed loop inside one copy, or one loop that runs through the copies of a replica cycle in order. One such
// loop of a block of sites is redrawn given everything else: virtual events are added at a rate that makes
// the total diagonal rate constant, and the block states on the resulting grid are resampled from the product
// of transfer matrices with periodic closure. The connection and the times are discarded afterwards. Root
// labels that the drawn connection does not use are left as they are. The construction follows
// trajectory.hpp of itay-hen/upmr-qmc. Blocks are single sites, and pairs of sites moved together by a hop
// when the pair fits the cap; a pair is redrawn only under connections that glue its two sites alike.
#pragma once
#include "pmr.hpp"
#include <map>

namespace pmr {
struct Timed {
    struct Edge { int i,j,t; double w; };              // block state i to j by hop t (-1: virtual)
    struct Matrix { std::vector<Edge> edges; D virtual_rate; };
    struct Event { double time; int copy,term; };
    struct Block {
        V site,diag,kind,markov;                       // kind: 0 internal, -1 unaffected, >0 class of alternatives
        std::vector<V> alternatives;
        std::map<V,Matrix> cache;
        int d=1;
    };
    const Model& m;
    double slack;
    std::vector<Block> blocks;
    long lifts=0,lift_draws=0,calls=0,skipped=0,roots=0,grids=0;

    Timed(const Model& model,int cap=4,double extra=1.):m(model),slack(extra) {
        require(cap>=2 && extra>0. && std::isfinite(extra),"invalid timed parameters");
        std::vector<V> supports;
        for(int i=0;i<m.n;++i) supports.push_back({i});
        for(auto& a:m.hop) {
            V moved; long d=1;
            for(size_t l=0;l<a.sites.size();++l) if(a.shift[l]) { moved.push_back(a.sites[l]); d*=m.dim[a.sites[l]]; }
            std::sort(moved.begin(),moved.end());
            if(moved.size()==2 && d<=cap && std::find(supports.begin(),supports.end(),moved)==supports.end())
                supports.push_back(moved);
        }
        for(auto& v:supports) {
            Block b; b.site=v;
            V inside(m.n),env(m.n);
            for(int i:v) { inside[i]=1; b.d*=m.dim[i]; }
            for(size_t j=0;j<m.diag.size();++j) {
                bool touch=false;
                for(int i:m.diag[j].sites) touch|=inside[i];
                if(touch) { b.diag.push_back(int(j)); for(int i:m.diag[j].sites) env[i]=1; }
            }
            std::map<V,V> cls;                         // hops with the same action outside the block
            for(size_t t=0;t<m.hop.size();++t) {
                std::vector<std::pair<int,int>> out;
                for(size_t l=0;l<m.hop[t].sites.size();++l)
                    if(m.hop[t].shift[l] && !inside[m.hop[t].sites[l]]) out.push_back({m.hop[t].sites[l],m.hop[t].shift[l]});
                std::sort(out.begin(),out.end());
                V key; for(auto p:out) { key.push_back(p.first); key.push_back(p.second); }
                cls[key].push_back(int(t));
            }
            b.alternatives.push_back(cls[V{}]);
            b.kind.assign(m.hop.size(),0);
            for(auto& c:cls) {
                bool relevant=c.second.size()>1;
                for(int t:c.second) for(int i:m.hop[t].sites) relevant|=bool(inside[i]);
                int kind=c.first.empty()?0:(relevant?int(b.alternatives.size()):-1);
                if(kind>0) b.alternatives.push_back(c.second);
                for(int t:c.second) {
                    b.kind[t]=kind;
                    if(kind>=0) for(int i:m.hop[t].sites) env[i]=1;
                }
            }
            for(int i=0;i<m.n;++i) if(env[i] && !inside[i]) b.markov.push_back(i);
            blocks.push_back(std::move(b));
        }
    }
    int encode(const Block& b,const int* z) const {
        int h=0;
        for(int i:b.site) h=h*m.dim[i]+z[i];
        return h;
    }
    void decode(const Block& b,int h,int* z) const {
        for(auto i=b.site.rbegin();i!=b.site.rend();++i) { z[*i]=h%m.dim[*i]; h/=m.dim[*i]; }
    }
    // Transfer matrix of one copy with the given state outside the block.
    const Matrix* matrix(Block& b,const V& outside,int kind) {
        V key{kind};
        for(int i:b.markov) key.push_back(outside[i]);
        auto it=b.cache.find(key);
        if(it!=b.cache.end()) return &it->second;
        Matrix M;
        V z=outside,y;
        for(int h=0;h<b.d;++h) {
            decode(b,h,z.data());
            if(!kind) {
                double k0=0.;
                for(int j:b.diag) k0+=m.diag[j].at(z,0,m.dim).real();
                M.virtual_rate.push_back(-m.beta*k0);  // energy on the unit time interval
            }
            for(int t:b.alternatives[kind]) {
                double w=m.beta*std::abs(m.hop[t].at(z,0,m.dim));   // amplitude at the departure state
                if(w==0.) continue;
                y=z; m.hop[t].apply(y,0,m.dim);
                M.edges.push_back({h,encode(b,y.data()),t,w});
            }
        }
        if(!kind) {
            double hi=*std::max_element(M.virtual_rate.begin(),M.virtual_rate.end());
            for(int h=0;h<b.d;++h) {
                double w=M.virtual_rate[h]=(hi-M.virtual_rate[h])+slack;
                M.edges.push_back({h,h,-1,w});
            }
        }
        return &b.cache.emplace(std::move(key),std::move(M)).first->second;
    }
    // Roots of every copy under connection k, as in Model::score.
    bool complete(int k,const Word& w,V& z) const {
        V delta(m.n*m.alpha);
        for(auto h:w.hops) m.hop[h.term].apply(delta,h.copy*m.n,m.dim);
        z=w.root;
        if(m.custom[k].empty()) {
            for(int i=0;i<m.n;++i) if(m.subsets[k][i])
                for(int r=1;r<m.alpha;++r) z[r*m.n+i]=(z[(r-1)*m.n+i]+delta[(r-1)*m.n+i])%m.dim[i];
        } else for(const auto& cycle:m.custom[k]) {
            int i=cycle.site, value=z[cycle.replicas.front()*m.n+i];
            for(int r:cycle.replicas) { z[r*m.n+i]=value; value=(value+delta[r*m.n+i])%m.dim[i]; }
        }
        return true;
    }
    // The replica cycles of one site under connection k.
    std::vector<V> cycles(int k,int site) const {
        std::vector<V> out;
        if(m.custom[k].empty()) {
            if(m.subsets[k][site]) { V c(m.alpha); std::iota(c.begin(),c.end(),0); out.push_back(c); }
            else for(int r=0;r<m.alpha;++r) out.push_back({r});
        } else for(const auto& c:m.custom[k]) if(c.site==site) out.push_back(c.replicas);
        return out;
    }
    static void normalize(double* f,int n) {
        double mx=*std::max_element(f,f+n);
        require(mx>0. && std::isfinite(mx),"timed transfer out of range");
        double inv=1./mx;
        for(int i=0;i<n;++i) f[i]*=inv;
    }
    static int draw(Chain& c,const D& weights) {
        double total=0.;
        for(double v:weights) total+=v;
        require(total>0. && std::isfinite(total),"timed conditional out of range");
        double x=total*c.uniform();
        int last=-1;
        for(int i=0;i<int(weights.size());++i) if(weights[i]>0.) {
            if(x<weights[i]) return i;
            x-=weights[i]; last=i;
        }
        return last;
    }
    // Event times on [0,1]: independent exponentials conditioned on their sum, with one common tilt.
    std::vector<Event> lift(Chain& c,const V& roots) {
        const Word& w=c.w;
        int q=int(w.hops.size());
        if(!q) return {};
        V z=roots; D e(q+1);
        double x=0.;
        for(int r=0;r<m.alpha;++r) x+=m.classical(z,r);
        e[0]=-m.beta*x;
        for(int j=0;j<q;++j) {
            auto h=w.hops[j];
            x-=m.classical(z,h.copy);
            m.hop[h.term].apply(z,h.copy*m.n,m.dim);
            x+=m.classical(z,h.copy);
            e[j+1]=-m.beta*x;
        }
        int p=int(std::min_element(e.begin(),e.end())-e.begin());
        D rate(q+1),dt(q+1);
        double lo=0.,hi=q+1.;
        for(int k=0;k<48;++k) {
            double a=(lo+hi)*.5,mean=0.;
            for(double v:e) mean+=1./((v-e[p])+a);
            if(mean>1.) lo=a; else hi=a;
        }
        for(int i=0;i<=q;++i) rate[i]=(e[i]-e[p])+hi;
        std::exponential_distribution<double> ex(1.);
        for(;;) {
            ++lift_draws;
            double left=1.;
            for(int i=0;i<=q && left>0.;++i) if(i!=p) left-=dt[i]=ex(c.gen)/rate[i];
            if(left>0. && ex(c.gen)>=rate[p]*left) { dt[p]=left; break; }
        }
        std::vector<Event> path;
        double t=0.;
        for(int i=0;i<q;++i) path.push_back({t+=dt[i],w.hops[i].copy,w.hops[i].term});
        return path;
    }
    // Redraw the loop of block b that runs through the copies `loop` in order.
    void redraw(Chain& c,Block& b,const V& loop,V& roots,std::vector<Event>& path) {
        ++calls;
        if(b.cache.size()>256) b.cache.clear();        // pointers live for just this call
        std::vector<Event> keep,newly;
        std::vector<const Matrix*> mat;
        D time; V copy,in_loop(m.alpha,-1);
        for(size_t l=0;l<loop.size();++l) in_loop[loop[l]]=int(l);
        std::vector<char> removed(path.size());
        std::exponential_distribution<double> ex(1.);
        V s(m.n);
        for(int r:loop) {
            std::copy(roots.begin()+r*m.n,roots.begin()+(r+1)*m.n,s.begin());
            double prev=0.;
            const Matrix* A=matrix(b,s,0);
            for(size_t j=0;j<=path.size();++j) {
                if(j<path.size() && path[j].copy!=r) continue;
                double end=j==path.size()?1.:path[j].time;
                double rate=A->virtual_rate[encode(b,s.data())];
                require(rate>0. && std::isfinite(rate),"invalid virtual rate");
                for(double t=prev;;) {
                    double next=t+ex(c.gen)/rate;
                    if(next>=end) break;
                    require(next>t,"virtual event below time resolution");
                    t=next;
                    mat.push_back(A); time.push_back(t); copy.push_back(r);
                }
                if(j==path.size()) break;
                int t=path[j].term, kind=b.kind[t];
                if(kind>=0) {
                    mat.push_back(kind?matrix(b,s,kind):A); time.push_back(end); copy.push_back(r);
                    removed[j]=1;
                }
                m.hop[t].apply(s,0,m.dim);
                if(kind) A=matrix(b,s,0);
                prev=end;
            }
        }
        for(size_t j=0;j<path.size();++j) if(!removed[j]) keep.push_back(path[j]);
        int d=b.d;
        grids+=long(mat.size());
        D f(d*d),g(d*d);
        for(int j=0;j<d;++j) f[j*d+j]=1.;
        for(auto M:mat) {                               // rows are current states, columns are start states
            std::fill(g.begin(),g.end(),0.);
            for(auto& e:M->edges) {
                auto out=g.data()+e.j*d;
                auto in=f.data()+e.i*d;
                for(int j=0;j<d;++j) out[j]+=in[j]*e.w;
            }
            normalize(g.data(),d*d); f.swap(g);
        }
        D w(d);
        for(int j=0;j<d;++j) w[j]=f[j*d+j];
        int h=draw(c,w),x=h;
        D table((mat.size()+1)*d);
        table[h]=1.;
        for(size_t k=0;k<mat.size();++k) {
            auto row=table.data()+k*d;
            for(auto& e:mat[k]->edges) row[d+e.j]+=row[e.i]*e.w;
            normalize(row+d,d);
        }
        std::vector<const Edge*> choices;
        std::vector<int> start(loop.size(),-1);         // block state at the start of each copy of the loop
        for(size_t k=mat.size();k--;) {
            choices.clear(); w.clear();
            for(auto& e:mat[k]->edges) if(e.j==x) { choices.push_back(&e); w.push_back(table[k*d+e.i]*e.w); }
            auto edge=choices[draw(c,w)];
            if(edge->t>=0) newly.push_back({time[k],copy[k],edge->t});
            x=edge->i;
            if(k==0 || copy[k-1]!=copy[k]) start[in_loop[copy[k]]]=x;
        }
        require(x==h,"timed traceback failed");
        // A copy without grid points keeps the state of the next copy that has some.
        int carry=h;
        for(size_t l=loop.size();l--;) { if(start[l]<0) start[l]=carry; else carry=start[l]; }
        for(size_t l=0;l<loop.size();++l) if(mat.empty()) start[l]=h;
        roots_changed(b,loop,start,roots);
        std::sort(newly.begin(),newly.end(),[](const Event& a,const Event& z){return a.time<z.time;});
        path.clear();
        std::merge(keep.begin(),keep.end(),newly.begin(),newly.end(),std::back_inserter(path),
                   [](const Event& a,const Event& z){return a.time<z.time;});
    }
    void roots_changed(const Block& b,const V& loop,const std::vector<int>& start,V& roots) {
        for(size_t l=0;l<loop.size();++l) {
            int* z=roots.data()+loop[l]*m.n;
            if(encode(b,z)!=start[l]) ++this->roots;
            decode(b,start[l],z);
        }
    }
    // One connection, one lift, `draws` loop redraws, then back to the word.
    void update(Chain& c,int draws) {
        if(blocks.empty() || draws<=0) return;
        int k=draw(c,c.cur.prob);
        V roots;
        complete(k,c.w,roots);
        auto path=lift(c,roots); ++lifts;
        for(int n=0;n<draws;++n) {
            Block& b=blocks[c.integer(int(blocks.size()))];
            auto loops=cycles(k,b.site[0]);
            bool alike=true;
            for(size_t l=1;l<b.site.size();++l) alike&=(cycles(k,b.site[l])==loops);
            if(!alike || loops.empty()) { ++skipped; continue; }
            redraw(c,b,loops[c.integer(int(loops.size()))],roots,path);
        }
        require(path.size()<10000000,"word length guard");
        c.w.hops.clear();
        for(auto& e:path) c.w.hops.push_back({e.copy,e.term});
        // Write back the root labels this connection uses. The others stay as they are.
        if(m.custom[k].empty()) {
            for(int i=0;i<m.n;++i) for(int r=0;r<m.alpha;++r)
                if(!m.subsets[k][i] || r==0) c.w.root[r*m.n+i]=roots[r*m.n+i];
        } else for(const auto& cycle:m.custom[k]) {
            int j=cycle.replicas.front()*m.n+cycle.site;
            c.w.root[j]=roots[j];
        }
        c.cur=m.score(c.w);
        require(std::isfinite(c.cur.log_total) && c.cur.prob[k]>0.,"timed update produced an invalid word");
    }
    void report(std::ostream& out) const {
        out<<"# timed blocks "<<blocks.size()<<" lifts "<<lifts<<" lift draws "<<lift_draws<<" redraws "<<calls
           <<" skipped "<<skipped<<" root changes "<<roots<<" grid points "<<grids<<"\n";
    }
};
} // namespace pmr

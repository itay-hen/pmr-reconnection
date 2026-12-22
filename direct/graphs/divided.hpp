#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ddwords {
// For nonnegative nodes x, exp(t .)[x_0,...,x_q] is the positive
// complete-homogeneous series sum_{m>=0} h_m(x) t^(m+q)/(m+q)!.
// Evaluate the scaled sum by discrete coefficient extraction. No path
// times are generated. Equal nodes are counted once with their multiplicity.
struct DD {
    double lambda=0, log_scaled=0; // log_scaled = log D + sum log(lambda-x) - t*lambda
    int order=0;
    struct Node { double gap; int count; };

    static std::complex<double> power(std::complex<double> a,int m) {
        std::complex<double> r=1.;
        while (m) {
            if (std::norm(a)>1.e70) return {1.e36,0.};
            if (m&1) r*=a;
            if (std::norm(r)>1.e70) return {1.e36,0.};
            m>>=1;
            if (m) a*=a;
        }
        return r;
    }

    void evaluate(const std::vector<int>& histogram, double t) {
        std::vector<Node> nodes;
        int m=0;
        for (int i=0;i<int(histogram.size());++i) if (histogram[i]) {
            nodes.push_back({double(i),histogram[i]});
            m+=histogram[i];
        }
        if (!m || !(t>0.)) throw std::invalid_argument("empty DD or invalid length");
        order=m-1;
        const double hi=nodes.back().gap, lo=nodes.front().gap;
        // Work with gaps down from the top node to avoid a loss of precision.
        for (auto& x:nodes) x.gap=hi-x.gap;
        double u=m/t;
        for (int it=0;it<80;++it) {
            double sum=0;
            for (auto x:nodes) sum+=x.count/(u+x.gap);
            if (std::abs(sum/t-1.)<2.e-13) break;
            // Newton on the concave sum u/(u+gap) - t*u from
            // the upper bound m/t keeps the positive root bracketed.
            double slope=t;
            for (auto x:nodes) slope-=x.count*x.gap/((u+x.gap)*(u+x.gap));
            u += u*(sum-t)/slope;
        }
        lambda=hi+u;
        u=lambda-hi;
        if (!(u>0. && std::isfinite(lambda))) throw std::runtime_error("DD scale");
        const double s=lambda-lo, mu=s*t;
        if (nodes.size()==1) {
            log_scaled=m*std::log(s)+order*std::log(t)-std::lgamma(m)-mu;
            return;
        }
        // Y = Poisson(mu)-q-sum G_j. The G_j are independent geometricals
        // with mean r_j=(x_j-lo)/(lambda-x_j). Only their generating
        // functions are used. s*Pr(Y=0) is the scaled divided difference.
        double variance=mu, rmax=0.;
        for (auto& x:nodes) {
            double r=(hi-lo-x.gap)/(u+x.gap);
            rmax=std::max(rmax,r);
            variance+=x.count*r*(1+r);
            x.gap=r;
        }
        // Bound both wraparound tails by the bilateral Chernoff inequality.
        double h=std::min(8./std::sqrt(variance),.7*std::log1p(1./rmax));
        double width=0;
        for (double b:{h,-h}) {
            double mgf=mu*std::expm1(b)-order*b;
            for (auto x:nodes) mgf-=x.count*std::log1p(-x.gap*std::expm1(-b));
            width=std::max(width,(mgf+48+std::log(std::sqrt(variance)))/h);
        }
        if (!(width>0 && width<1.e9)) throw std::runtime_error("DD coefficient range");
        int size=std::max(2,int(std::ceil(width)));
        double sum=1., omitted=0.;
        for (int k=1;k<=size/2;++k) {
            double angle=2*std::acos(-1.)*k/size;
            double half=std::sin(.5*angle), d=2*half*half, z=std::sin(angle);
            const double envelope=std::exp(-mu*d);
            if (envelope*size<1e-16) { omitted=envelope; break; }
            std::complex<double> den=1.;
            for (auto x:nodes) {
                den*=power({1+x.gap*d,x.gap*z},x.count);
                if (std::norm(den)>1.e70) break;
            }
            if (std::norm(den)>1.e70) continue;
            auto term=std::polar(envelope,mu*z-order*angle)/den;
            sum+=(2*k==size?1.:2.)*term.real();
        }
        const double p=sum/size;
        if (!(p>0) || (2*std::exp(-48.)/std::sqrt(variance)+omitted+1.e-35)>1.e-12*p)
            throw std::runtime_error("DD truncation bound");
        log_scaled=std::log(s*p);
    }

    double log_value(const std::vector<int>& histogram,double t) const {
        double v=log_scaled+lambda*t;
        for (int i=0;i<int(histogram.size());++i) if (histogram[i])
            v-=histogram[i]*std::log(lambda-i);
        return v;
    }
    double correction(const DD& old,double t,int n) const {
        const double d=lambda-old.lambda;
        return log_scaled-old.log_scaled+t*d-(n+1)*std::log1p(d/old.lambda);
    }
};
}

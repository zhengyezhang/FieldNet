#include <algorithm>
#include <cmath>
#include <cstdint>

constexpr int K=32, C=8;
bool matches(const float* a, int pa, const float* b, int pb, int hex){
    if(pa!=pb) return false;
    if(pa==0) return true;

    float w=std::abs(a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]);
    constexpr float c=.9961946980917455f;
    if(w>=c) return true;
    float x=std::abs(a[0]*b[1]-a[1]*b[0]-a[2]*b[3]+a[3]*b[2]);
    float y=std::abs(a[0]*b[2]+a[1]*b[3]-a[2]*b[0]-a[3]*b[1]);
    float z=std::abs(a[0]*b[3]-a[1]*b[2]+a[2]*b[1]-a[3]*b[0]);
    if(std::max({x,y,z})>=c) return true;
    if(pa==hex){
        auto h=[](float u,float v){return .8660254038f*std::max(u,v)+.5f*std::min(u,v);};
        return std::max(h(w,z),h(x,y))>=c;
    }
    float m=std::max({w+x,y+z,std::max(w,x)+std::max(y,z)});
    return m*.7071067812f>=c || (w+x+y+z)*.5f>=c;
}

struct V{
    float x,y,z;
    V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    V operator*(float w) const { return {x*w,y*w,z*w}; }
    float dot(V b) const { return x*b.x+y*b.y+z*b.z; }
};

extern "C" void gaussian(int n, int hex, float h,
    const int64_t *nbr, const V *sites, const V *queries,
    const float *quat, const int8_t *phase, int *output) {
    for (int row=0; row<n; ++row) {
        auto near = nbr + row*K;
        int rep[C], cls[K], nc=0;
        for (int j=0; j<K; ++j) {
            int id=near[j], k=0;
            while (k<nc && !matches(quat+4*id,phase[id],
                quat+4*near[rep[k]],phase[near[rep[k]]],hex)) ++k;
            if (k==nc && nc<C) rep[nc++]=j;
            cls[j]=k;
        }
        if (nc==1) {
            output[row]=near[0];
            continue;
        }
        V last=sites[near[K-1]]-queries[row];
        float rad=1/std::sqrt(last.dot(last));
        float r2[K], masses[C+1]={}, total=0;
        for (int j=0; j<K; ++j) {
            V delta=(sites[near[j]]-queries[row])*rad;
            r2[j]=delta.dot(delta);
            float w=std::exp((r2[0]-r2[j])*(.5f/(h*h)));
            masses[cls[j]]+=w;
            total+=w;
        }
        int winner=0;
        for (int k=1; k<nc; ++k) {
            if (masses[k]/total>masses[winner]/total) winner=k;
        }
        output[row]=near[rep[winner]];
    }
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include "../ebsd/net/route.cpp"

namespace {
constexpr int Side=9, Volume=Side*Side*Side, States=4;
struct Delta{int z,y,x,slot;float d2;};
}
extern "C" void patches(int nz,int ny,int nx,int hex,int workers,int n,
  const float *spacing, const int *rows, const uint8_t *mask, const int8_t *phase,
  const float *quat, int *reps, int8_t *grid, float *dist, int8_t *labels) {
    std::vector<Delta> offsets;
    for(int z=-4;z<=4;z++) for(int y=-4;y<=4;y++) for(int x=-4;x<=4;x++) {
        if(z==0&&y==0&&x==0)continue;
        float dz=z*spacing[0], dy=y*spacing[1], dx=x*spacing[2];
        offsets.push_back({z,y,x,364+81*z+9*y+x,dz*dz+dy*dy+dx*dx});
    }
    std::stable_sort(offsets.begin(),offsets.end(),[](auto a,auto b){return a.d2<b.d2;});
    auto compat=[&](int a,int b){
        return matches(quat+4*a,phase[a],quat+4*b,phase[b],hex);
    };
    auto process=[&](int a,int b){
        for(int i=a;i<b;i++) {
            int id=rows[i],z=id/(ny*nx),y=id/nx%ny,x=id%nx;
            int *r=reps+i*States;
            int8_t *patch=grid+i*Volume;
            int num=0,hits=0;
            for(auto &v:offsets) {
                if(unsigned(z+v.z)>=unsigned(nz)||unsigned(y+v.y)>=unsigned(ny)||unsigned(x+v.x)>=unsigned(nx)) continue;
                int m=id+(v.z*ny+v.y)*nx+v.x;
                if(!mask[m])continue;
                hits++;
                int j=0;
                while(j<num&&!compat(m,r[j]))j++;
                if(j==num && num<States && hits<=32) {
                    r[num]=m;
                    dist[i*States+num]=std::sqrt(v.d2);
                    num++;
                }
                patch[v.slot]=phase[m]==0?-1:(j<num?j+1:5);
                if(hits==32 && num==1)break;
            }
            if(labels){
                int shifts[7]={0,-ny*nx,ny*nx,-nx,nx,-1,1};
                int bounds[7]={1,z,nz-z-1,y,ny-y-1,x,nx-x-1};
                for(int h=0;h<7;h++) if(bounds[h]>0){
                    int m=id+shifts[h];
                    for(int j=0;j<num;j++)labels[(i*7+h)*States+j]=compat(m,r[j]);
                }
            }
        }
    };
    std::vector<std::thread> th;
    for(int j=0;j<workers;j++) th.emplace_back(process,n*j/workers,n*(j+1)/workers);
    for(auto &t:th)t.join();
}

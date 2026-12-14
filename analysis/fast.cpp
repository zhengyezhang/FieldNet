#include <unordered_map>
#include <string>
#include "../fieldnet/patches.cpp"
namespace {
std::unordered_map<std::string,int> memo;
std::vector<Delta> offsets[64];
}
extern "C" void reset_map(const float* spacing){
 memo.clear();
 for(int c=0;c<64;c++){
    offsets[c].clear();
    for(int z=-4;z<=4;z++)for(int y=-4;y<=4;y++)for(int x=-4;x<=4;x++){
        int a=c/16+z,b=c/4%4+y,d=c%4+x;
        if(a%2||b%2||d%2||(a+b+d)%4)continue;
        float dz=z*spacing[0], dy=y*spacing[1], dx=x*spacing[2];
        offsets[c].push_back({z,y,x,364+81*z+9*y+x,dz*dz+dy*dy+dx*dx});
    }
    std::stable_sort(offsets[c].begin(),offsets[c].end(),[](auto a,auto b){return a.d2<b.d2;});
 }
}
extern "C" int compact(int base,int hex,const int8_t* phase,const float* q,const uint8_t* mask,int* reps,int* ids,int8_t* grids,float* dist,int8_t* phases){
 int cnt=0;
 for(int i=0;i<80*96*96;i++){
    int *r=reps+i*4;
    if(mask[i]){r[0]=i;continue;}
    int z=i/9216,y=i/96%96,x=i%96,c=z%4*16+y%4*4+x%4;
    auto& off=offsets[c];
    char buf[100]={};
    buf[0]=c;
    int hits=0,num=0,k=5;
    float ds[4]={};
    for(auto &v:off){
        ++k;
        if(unsigned(z+v.z)>=80||unsigned(y+v.y)>=96||unsigned(x+v.x)>=96)continue;
        int m=i+(v.z*96+v.y)*96+v.x;
        ++hits;
        int j=0;
        while(j<num&&!matches(q+4*m,phase[m],q+4*r[j],phase[r[j]],hex))++j;
        if(j==num&&num<4&&hits<=32){
            buf[1+num]=phase[m];r[num]=m;ds[num]=std::sqrt(v.d2);++num;
        }
        buf[k]=j<num?j+1:5;
        if(hits==32&&num==1)break;
    }
    if(num<2)continue;
    auto res=memo.try_emplace(std::string(buf,k+1),base+cnt);
    ids[i]=res.first->second;
    if(!res.second)continue;
    for(int a=0;a<4;a++){dist[cnt*4+a]=ds[a];phases[cnt*4+a]=a<num?buf[1+a]:-1;}
    for(int a=0;a<(int)off.size();a++)grids[cnt*729+off[a].slot]=buf[6+a];
    ++cnt;
 }
 return cnt;
}

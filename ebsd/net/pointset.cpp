#include "route.cpp"

extern "C" void pointset(int n,int hex,const int64_t *ix,const float *quat,
        const int8_t *phase, int8_t *cls, int *ids, int8_t *y,
        const float *q,const int8_t *p){
    for(int i=0;i<n;i++){
        int *rep=ids+i*C, ng=0;
        for(int j=0;j<K;j++){
            int id=ix[i*K+j], k=0;
            while(k<ng && !matches(quat+4*id,phase[id],
                quat+4*rep[k],phase[rep[k]],hex)) k++;
            if(k==ng && ng<C){
                rep[ng++]=id;
                y[i*C+k]=q?matches(quat+4*id,phase[id],q+4*i,p[i],hex):0;
            }
            cls[i*K+j]=k;
        }
    }
}

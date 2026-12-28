#include "ebsynth.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <stdexcept>
using namespace std;
bool read_bytes(const char* path, vector<unsigned char>& dst) {
    ifstream f(path,ios::binary);
    return bool(f.read(reinterpret_cast<char*>(dst.data()),dst.size())) && f.peek()==EOF;
}
template<class T> bool write_vals(const char* path,const vector<T>& v) {
    ofstream f(path,ios::binary);
    return bool(f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T)));
}
int main(int argc,char** argv) {
    if(argc!=8) return 2;
    const int s=atoi(argv[1]), t=atoi(argv[2]), levels=atoi(argv[3]), ng=7;
    if(s<7||s>16||t<1||t>256||levels<1||levels>2||!ebsynthBackendAvailable(EBSYNTH_BACKEND_CPU))return 3;
    vector<unsigned char> src(s*s*ng),tgt(t*t*ng),out(t*t*ng);
    vector<int> nn(t*t*2,-1), searches(levels,6),iters(levels,4),stop(levels,5);
    vector<float> sw(ng,.2f),gw(ng,1.f);
    if(!read_bytes(argv[4],src)||!read_bytes(argv[5],tgt)) return 4;
    fprintf(stderr,"Original author CPU start %d -> %d, %d levels\n",s,t,levels);
    ebsynthRun(EBSYNTH_BACKEND_CPU,ng,ng,s,s,src.data(),src.data(),t,t,tgt.data(),nullptr,sw.data(),gw.data(),3500.f,3,EBSYNTH_VOTEMODE_WEIGHTED,levels,searches.data(),iters.data(),stop.data(),0,nn.data(),out.data());
    fprintf(stderr,"Original author CPU returned\n");
    for(int v:nn)if(v<0||v>=s)return 5;
    return write_vals(argv[6],nn)&&write_vals(argv[7],out)?0:6;
}

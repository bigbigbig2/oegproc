// C++20 synthetic reference for protocol 443fc2d. No production ABI changes.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using U = std::uint32_t;
using I = std::int32_t;
struct uint3 { U x, y, z; };
uint3 operator*(uint3 v, U a) { return {v.x*a,v.y*a,v.z*a}; }
uint3 operator+(uint3 v, U a) { return {v.x+a,v.y+a,v.z+a}; }
uint3 operator>>(uint3 v, U a) { return {v.x>>a,v.y>>a,v.z>>a}; }
uint3& operator^=(uint3& v, uint3 a) { v.x^=a.x;v.y^=a.y;v.z^=a.z;return v; }
// The author's original MIT HLSL body is compiled verbatim through uint3 glue.
#include "upstream/pcg3d/pcg3d.hlsl"

using Config = std::array<I,8>;
using Query = std::array<U,4>;
using Result = std::array<U,8>;
constexpr U max_points=262144, max_configs=1024;

I floor_positive(I n,I d) { return n/d-(n%d<0 ? 1:0); }
I wrap(I x,I period) { const I r=x%period;return r<0?r+period:r; }
I magnitude(I x) { return x<0?-x:x; }
I signed_round(I n) { return n<0?-((-n+2048)/4096):(n+2048)/4096; }

void validate(const Config& c) {
    if ((c[0]!=2048&&c[0]!=4096)||(c[1]!=2048&&c[1]!=4096)||c[2]<0||c[2]>7||c[3]!=0)
        throw std::runtime_error("invalid dimensions, octave or reserved field");
    for (std::size_t i=4;i<8;++i) if(c[i]<-128||c[i]>128) throw std::runtime_error("invalid B coefficient");
    if(magnitude(c[4])+magnitude(c[5])>128||magnitude(c[6])+magnitude(c[7])>128||c[4]*c[7]-c[5]*c[6]==0)
        throw std::runtime_error("invalid quantized matrix");
}

U corner(I x,I y,U seed,const std::array<I,4>& p) {
    I determinant=p[0]*p[3]-p[1]*p[2];
    I n0=p[3]*x-p[1]*y,n1=p[0]*y-p[2]*x;
    if(determinant<0){determinant=-determinant;n0=-n0;n1=-n1;}
    const I q0=floor_positive(n0,determinant),q1=floor_positive(n1,determinant);
    const I rx=x-p[0]*q0-p[1]*q1,ry=y-p[2]*q0-p[3]*q1;
    return pcg3d({std::bit_cast<U>(rx),std::bit_cast<U>(ry),seed}).x>>16u;
}

Result evaluate(const Query& query,const Config& c) {
    const I x=wrap(std::bit_cast<I>(query[0]),c[0]),y=wrap(std::bit_cast<I>(query[1]),c[1]);
    const I px=2*x+1-c[0],py=2*y+1-c[1],scale=I{1}<<c[2];
    const I nx=(c[4]*px+c[5]*py)*scale,ny=(c[6]*px+c[7]*py)*scale;
    const std::array<I,4> period={c[4]*(c[0]/2048)*scale,c[5]*(c[1]/2048)*scale,
                                c[6]*(c[0]/2048)*scale,c[7]*(c[1]/2048)*scale};
    const U nearest=corner(floor_positive(nx,4096),floor_positive(ny,4096),query[2],period);
    const I lx=floor_positive(nx-2048,4096),ly=floor_positive(ny-2048,4096);
    const U fx=static_cast<U>(nx-2048-lx*4096),fy=static_cast<U>(ny-2048-ly*4096);
    const U a=corner(lx,ly,query[2],period),b=corner(lx+1,ly,query[2],period);
    const U j=corner(lx,ly+1,query[2],period),d=corner(lx+1,ly+1,query[2],period);
    const U top=(a*(4096u-fx)+b*fx+2048u)>>12u;
    const U bottom=(j*(4096u-fx)+d*fx+2048u)>>12u;
    const U linear=(top*(4096u-fy)+bottom*fy+2048u)>>12u;
    const I gx=signed_round((static_cast<I>(b)-static_cast<I>(a))*(4096-static_cast<I>(fy))+(static_cast<I>(d)-static_cast<I>(j))*static_cast<I>(fy));
    const I gy=signed_round((static_cast<I>(j)-static_cast<I>(a))*(4096-static_cast<I>(fx))+(static_cast<I>(d)-static_cast<I>(b))*static_cast<I>(fx));
    const I native_x=gx*c[4]+gy*c[6],native_y=gx*c[5]+gy*c[7];
    if(magnitude(native_x)>=(I{1}<<24)||magnitude(native_y)>=(I{1}<<24)) throw std::runtime_error("derivative bound violated");
    const float dx=std::ldexp(static_cast<float>(native_x),-24),dy=std::ldexp(static_cast<float>(native_y),-24);
    const float cn=std::ldexp(static_cast<float>(2*static_cast<I>(nearest)-65536),-16);
    const float cb=std::ldexp(static_cast<float>(2*static_cast<I>(linear)-65536),-16);
    return {nearest,linear,std::bit_cast<U>(gx),std::bit_cast<U>(gy),std::bit_cast<U>(dx),std::bit_cast<U>(dy),std::bit_cast<U>(cn),std::bit_cast<U>(cb)};
}

template<class T> void read_exact(std::istream& stream,T* pointer,std::size_t count) {
    stream.read(reinterpret_cast<char*>(pointer),static_cast<std::streamsize>(sizeof(T)*count));
    if(!stream) throw std::runtime_error("truncated input");
}
} // namespace

int main(int argc,char** argv) {
    try {
        if(argc!=3) throw std::runtime_error("usage: stable_noise_reference input.bin output.bin");
        static_assert(std::endian::native==std::endian::little);
        std::ifstream input(argv[1],std::ios::binary);
        std::array<char,8> magic{};read_exact(input,magic.data(),magic.size());
        if(magic!=std::array<char,8>{'O','E','G','S','N','Q','0','1'}) throw std::runtime_error("bad magic");
        U points=0,configs=0;read_exact(input,&points,1);read_exact(input,&configs,1);
        if(points==0||points>max_points||configs==0||configs>max_configs) throw std::runtime_error("resource bound");
        std::vector<Config> parameters(configs);read_exact(input,parameters.data(),parameters.size());
        for(const Config& c:parameters)validate(c);
        std::vector<Query> queries(points);read_exact(input,queries.data(),queries.size());
        if(input.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("trailing input");
        std::vector<Result> output;output.reserve(points);
        for(const Query& q:queries){if(q[3]>=configs)throw std::runtime_error("config index");output.push_back(evaluate(q,parameters[q[3]]));}
        std::ofstream result(argv[2],std::ios::binary);
        result.write(reinterpret_cast<const char*>(output.data()),static_cast<std::streamsize>(output.size()*sizeof(Result)));
        if(!result)throw std::runtime_error("output write failed");
        std::cout<<"validated_points="<<points<<" configs="<<configs<<"\n";
        return 0;
    } catch(const std::exception& error){std::cerr<<error.what()<<"\n";return 2;}
}

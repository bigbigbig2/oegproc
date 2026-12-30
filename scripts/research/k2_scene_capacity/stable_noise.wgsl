// PCG3D copyright 2020 Mark Jarzynski & Marc Olano, MIT.
// Original complete license is shipped in upstream/pcg3d/LICENSE.
// New integer-periodic composition is protocol 443fc2d, synthetic qualification.
struct Query {x:u32,y:u32,seed:u32,configuration:u32}
struct Configuration {width:i32,height:i32,octave:i32,reserved:i32,b:vec4<i32>}
struct Result {values:array<u32,8>}
struct Control {points:u32,configurations:u32,reserved0:u32,reserved1:u32}
@group(0) @binding(0) var<storage,read> queries:array<Query>;
@group(0) @binding(1) var<storage,read> parameters:array<Configuration>;
@group(0) @binding(2) var<storage,read_write> results:array<Result>;
@group(0) @binding(3) var<uniform> control:Control;

fn pcg3d(input:vec3<u32>)->vec3<u32>{
    var v=input*1664525u+vec3<u32>(1013904223u);
    v.x=v.x+v.y*v.z;v.y=v.y+v.z*v.x;v.z=v.z+v.x*v.y;
    v=v^(v>>vec3<u32>(16u));
    v.x=v.x+v.y*v.z;v.y=v.y+v.z*v.x;v.z=v.z+v.x*v.y;
    return v;
}
fn floor_positive(n:i32,d:i32)->i32{let q=n/d;let r=n-q*d;return q-select(0,1,r<0);}
fn wrap(x:i32,p:i32)->i32{let r=x-(x/p)*p;return select(r,r+p,r<0);}
fn signed_round(n:i32)->i32{if(n<0){return -((-n+2048)/4096);}return (n+2048)/4096;}
fn valid(c:Configuration)->bool{
    if((c.width!=2048&&c.width!=4096)||(c.height!=2048&&c.height!=4096)||c.octave<0||c.octave>7||c.reserved!=0){return false;}
    if(any(c.b<vec4<i32>(-128))||any(c.b>vec4<i32>(128))){return false;}
    return abs(c.b.x)+abs(c.b.y)<=128&&abs(c.b.z)+abs(c.b.w)<=128&&c.b.x*c.b.w-c.b.y*c.b.z!=0;
}
fn corner(k:vec2<i32>,seed:u32,p:vec4<i32>)->u32{
    var determinant=p.x*p.w-p.y*p.z;
    var n=vec2<i32>(p.w*k.x-p.y*k.y,p.x*k.y-p.z*k.x);
    if(determinant<0){determinant=-determinant;n=-n;}
    let q=vec2<i32>(floor_positive(n.x,determinant),floor_positive(n.y,determinant));
    let r=k-vec2<i32>(p.x*q.x+p.y*q.y,p.z*q.x+p.w*q.y);
    return pcg3d(vec3<u32>(bitcast<u32>(r.x),bitcast<u32>(r.y),seed)).x>>16u;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
    let index=id.x;
    if(index>=control.points||index>=arrayLength(&results)){return;}
    results[index].values=array<u32,8>(0xffffffffu,0u,0u,0u,0u,0u,0u,0u);
    if(control.points>262144u||control.configurations>1024u||control.reserved0!=0u||control.reserved1!=0u||index>=arrayLength(&queries)){return;}
    let query=queries[index];
    if(query.configuration>=control.configurations||query.configuration>=arrayLength(&parameters)){return;}
    let c=parameters[query.configuration];if(!valid(c)){return;}
    let xy=vec2<i32>(wrap(bitcast<i32>(query.x),c.width),wrap(bitcast<i32>(query.y),c.height));
    let p2=2*xy+vec2<i32>(1-c.width,1-c.height);
    let scale=1i<<u32(c.octave);
    let n=vec2<i32>(c.b.x*p2.x+c.b.y*p2.y,c.b.z*p2.x+c.b.w*p2.y)*scale;
    let p=c.b*vec4<i32>(c.width/2048,c.height/2048,c.width/2048,c.height/2048)*scale;
    let nearest=corner(vec2<i32>(floor_positive(n.x,4096),floor_positive(n.y,4096)),query.seed,p);
    let low=vec2<i32>(floor_positive(n.x-2048,4096),floor_positive(n.y-2048,4096));
    let f=vec2<u32>(n-vec2<i32>(2048)-low*4096);
    let a=corner(low,query.seed,p);let b=corner(low+vec2<i32>(1,0),query.seed,p);
    let j=corner(low+vec2<i32>(0,1),query.seed,p);let d=corner(low+vec2<i32>(1,1),query.seed,p);
    let top=(a*(4096u-f.x)+b*f.x+2048u)>>12u;
    let bottom=(j*(4096u-f.x)+d*f.x+2048u)>>12u;
    let linear=(top*(4096u-f.y)+bottom*f.y+2048u)>>12u;
    let gx=signed_round((i32(b)-i32(a))*(4096-i32(f.y))+(i32(d)-i32(j))*i32(f.y));
    let gy=signed_round((i32(j)-i32(a))*(4096-i32(f.x))+(i32(d)-i32(b))*i32(f.x));
    let native=vec2<i32>(gx*c.b.x+gy*c.b.z,gx*c.b.y+gy*c.b.w);
    if(any(abs(native)>=vec2<i32>(16777216))){return;}
    let dn=vec2<f32>(native)*0.000000059604644775390625;
    let centered=vec2<f32>(vec2<i32>(2*i32(nearest)-65536,2*i32(linear)-65536))*0.0000152587890625;
    results[index].values=array<u32,8>(nearest,linear,bitcast<u32>(gx),bitcast<u32>(gy),bitcast<u32>(dn.x),bitcast<u32>(dn.y),bitcast<u32>(centered.x),bitcast<u32>(centered.y));
}

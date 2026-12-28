// Direct wrapper, compiled separately beside the unmodified author MapSynth crate.
// Implements only I/O and invokes original author Layer, grain, Preset and grow.
use mapsynth::{ab, preset};
use std::{env,fs,io::{BufWriter,Write},path::Path};
fn main() {
    let args:Vec<String>=env::args().collect();
    match args[1].as_str() {
        "angle" => {
            let scan=ab::Layers::load(Path::new(&args[2]),&args[3]);
            let (theta,coh)=ab::grain(&scan.lum());
            println!("{theta:.9} {coh:.9}");
        },
        "decode" => {
            let p=preset::Preset::from_text(&fs::read_to_string(&args[2]).unwrap()).expect("preset");
            let n:usize=args[3].parse().unwrap();
            let theta:f32=args[4].parse().unwrap();
            let m=p.grow(n);
            let l=ab::Layers::from_material(&m);
            let l=if p.align_grain {l.rotated(-theta)} else {l};
            let mut f=BufWriter::new(fs::File::create(&args[5]).unwrap());
            for i in 0..n*n {
                for v in [l.albedo[i][0],l.albedo[i][1],l.albedo[i][2],
                    l.normal[i][0],l.normal[i][1],l.rough.d[i]] {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        },
        _=>panic!("angle|decode"),
    }
}

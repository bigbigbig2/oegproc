// Thin I/O adapter for the exact author vtracer 1.1 LineArt pipeline.
// No curve fitting, threshold, or trace algorithm is reimplemented.
use std::{env,fs,io::{self,BufWriter,Write}};
use vtracer::{ColorImage,Config,FitMode,Preset};
use vtracer::ir::PathCmd;
fn p(w:&mut impl Write, x:f64, y:f64)->io::Result<()> { write!(w," {:.7} {:.7}",x,y) }
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<String>=env::args().collect();
    let width:usize=a[2].parse()?;let height:usize=a[3].parse()?;
    let raw=fs::read(&a[1])?;assert_eq!(raw.len(),width*height);
    let mut pixels=Vec::with_capacity(raw.len()*4);
    for g in raw {pixels.extend_from_slice(&[g,g,g,255]);}
    let img=ColorImage{pixels,width,height};
    let mut cfg=Config::from_preset(Preset::Bw);
    cfg.mode=FitMode::LineArt;cfg.simplify=Some(0.8);cfg.filter_speckle=2;cfg.optimize=0;
    let doc=cfg.build()?.run(&img)?;
    let mut w=BufWriter::new(fs::File::create(&a[4])?);
    writeln!(w,"VTRACER_LINEART_IR1 {} {} {}",doc.width,doc.height,doc.shapes.len())?;
    for s in &doc.shapes {if let Some(width)=s.stroke {for sub in &s.path.subpaths{
        writeln!(w,"P {:.7} {}",width,sub.commands.len())?;
        for c in &sub.commands{match *c{
            PathCmd::MoveTo(a)=>{write!(w,"M")?;p(&mut w,a.x,a.y)?;},
            PathCmd::LineTo(a)=>{write!(w,"L")?;p(&mut w,a.x,a.y)?;},
            PathCmd::CubicTo(a,b,c)=>{write!(w,"C")?;p(&mut w,a.x,a.y)?;p(&mut w,b.x,b.y)?;p(&mut w,c.x,c.y)?;},
            PathCmd::Close=>{write!(w,"Z")?;},
        };writeln!(w)?;}
    }}}
    Ok(())
}

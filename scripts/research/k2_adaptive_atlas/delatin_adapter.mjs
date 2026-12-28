// Thin I/O adapter to exact Mapbox Delatin 0.2.0. No refinement logic reimplemented.
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const [author, raw, sw, sh, cap, output] = process.argv.slice(2);
const {default: Delatin} = await import(pathToFileURL(author));
const w=Number(sw), h=Number(sh), n=Number(cap);
const buf=fs.readFileSync(raw);
if (buf.length!==w*h || n<4) throw Error('Invalid field/cap');
const t=performance.now(), mesh=new Delatin(buf,w,h);
const initial=mesh.getMaxError();
while (mesh.coords.length/2<n && mesh.getMaxError()>1e-6) mesh.refine();
fs.writeFileSync(output,JSON.stringify({coords:mesh.coords,triangles:mesh.triangles.length/3,initial,maximum_error:mesh.getMaxError(),rms:mesh.getRMSD(),seconds:(performance.now()-t)/1000}));

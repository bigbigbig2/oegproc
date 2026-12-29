/* Actual Mapbox Delatin original API; mechanical binary IO only. No triangulation recreation. */
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const [work, input, dimArg] = process.argv.slice(2);
const dim = Number(dimArg);
const {default: Delatin} = await import(pathToFileURL(process.argv[5] || path.join(work, 'delatin_author','index.js')));
const raw = fs.readFileSync(input);
if (raw.byteLength !== dim*dim*4) throw Error('bad float source grid');
const a = new Float32Array(raw.buffer,raw.byteOffset,dim*dim);
const tin = new Delatin(a,dim,dim);
const targets=[250,500,1000,1500,2000,3000,4000,5000,6500];
const receipts=[];
for(const goal of targets) {
  while(tin.coords.length/2<goal && tin.getMaxError()>0.03125) tin.refine();
  const coords=Uint16Array.from(tin.coords);
  const heights=new Float32Array(coords.length/2);
  for(let i=0;i<heights.length;i++) heights[i]=tin.heightAt(coords[2*i],coords[2*i+1]);
  const tris=Uint16Array.from(tin.triangles);
  const stem=path.join(work,'tin_'+goal);
  fs.writeFileSync(stem+'.xy',Buffer.from(coords.buffer));
  fs.writeFileSync(stem+'.z',Buffer.from(heights.buffer));
  fs.writeFileSync(stem+'.tri',Buffer.from(tris.buffer));
  const r={goal,points:heights.length,triangles:tris.length/3,authorMaxError:tin.getMaxError(),authorRMSD:tin.getRMSD()};
  receipts.push(r);console.log(JSON.stringify(r));
}
fs.writeFileSync(path.join(work,'actual_delatin_native_receipts.json'),JSON.stringify(receipts,null,2));

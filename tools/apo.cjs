// Reverse finite-conjugate ray transport. Output is little-endian float64,
// ordered by wavelength, field height, half-azimuth, radius and 5 coefficients.
'use strict';
const fs=require('node:fs'), path=require('node:path');
const [root, distance, iris, heights='48', angles='48', radii='16']=process.argv.slice(2);
const H=+heights,J=+angles,K=+radii,mm=+distance,N=Math.max(2,+iris);
const key='leica-apo-summicron-m-35mm-f2-asph';
const file=rel=>fs.readFileSync(path.resolve(root,rel),'utf8');
global.GLASSDB_RAW=file('js/glassdb.js').split('`')[1];
const O=require(path.resolve(root,'js/optics.js'));
const data=JSON.parse(file('data/lenses/'+key+'.json'));
const fd=JSON.parse(file('data/focus/'+key+'.json'));
const idx=data.stop-1, stop=fd.stop*2/N, surfaces=O.parsePrescription(data.tx).surfaces;
const options={lambdas:data.wl.map(row=>({nm:+row[0]})),primary:data.pri,
  stopIdx:idx,apertureMode:'stop',fno:data.fno,rayAiming:true};
const nodes=data.cfgs;
const inv=x=>x?.obj?1/x.obj:0;
function system(d,defocus=0){
  const k=d>=nodes[1].obj?0:1,a=nodes[k],b=nodes[k+1];
  const t=(1/d-inv(a))/(inv(b)-inv(a));
  const stack=surfaces.map((v,j)=>({...v,
    T:(1-t)*(a.thi[j]??v.T)+t*(b.thi[j]??v.T)+(j===surfaces.length-1?defocus:0),
    sd:j===idx?stop:data.sdAp[j]}));
  return O.buildSystem(stack,{...options,objDist:d});
}
const last=nodes.at(-1).obj, near=system(last), D=mm-near.zEP;
if(!(mm>=610&&mm<1e10&&N<=32))throw Error('outside the finite conjugate model');
function axial(s){
  let a=O.startRay(s,0,0,.02);
  let v=O.traceRay(s,a.P,a.D,+data.wl[data.pri][0]/1000,false);
  if(!v.ok)throw Error('invalid axial reference');
  return v.P[2]-v.P[1]*v.D[2]/v.D[1]-s.zImg;
}
const s=system(D,D<last?axial(system(D))-axial(near):0);
const end=surfaces.length-1;
const stack=s.surfaces.slice().reverse().map((v,j)=>{
  let k=end-j;
  if(v.doe||v.aspo)throw Error('unsupported reverse asphere');
  return {...v,R:-v.R,asph:v.asph.map(x=>-x),T:k?s.surfaces[k-1].T:0,
    n:k?s.surfaces[k-1].n:()=>1,_nk:undefined,_nv:undefined};
});
const r=O.buildSystem(stack,{...options,stopIdx:end-idx,objDist:s.surfaces[end].T});
if(Math.abs(s.efl-r.efl)>1e-6||Math.abs(s.zEP+D-mm)>1e-4)throw Error('non-reciprocal focus');
const z0=s.zImg-s.zEP+r.zObj, dr=r.zEP-r.zObj;
const out=new Float64Array(3*(H+1)*(J+1)*(K+1)*5);
let pos=0;
for(let channel of [0,2,3]){
  const lam=+data.wl[channel][0]*.001;
  for(let field=0;field<=H;field++){
    const theta=-Math.atan(21.6*field/H/dr)*180/Math.PI;
    const center=O.pupilXY(r,theta,0,0,lam);
    for(let j=0;j<=J;j++){
      const si=Math.sin(j*Math.PI/J),co=Math.cos(j*Math.PI/J);
      function sample(radius){
        let a=O.startRay(r,theta,center.ex+si*radius,center.ey+co*radius);
        let v=O.traceRay(r,a.P,a.D,lam,false);
        if(!v.ok)return;
        const b=v.D[1]/v.D[2],c=v.D[0]/v.D[2];
        return [v.P[1]+(z0-v.P[2])*b,v.P[0]+(z0-v.P[2])*c,b,c,a.D[2]**4];
      }
      let low=0,hi=1.1*Math.abs(r.epd);
      if(!sample(low)||sample(hi))throw Error('pupil not bracketed');
      for(let n=0;n<22;n++){
        let mid=(low+hi)/2;
        if(sample(mid))low=mid;
        else hi=mid;
      }
      for(let k=0;k<=K;k++){
        const p=sample(low*k/K);
        p[4]*=low*low;
        out.set(p,pos);
        pos+=5;
      }
    }
  }
}
process.stderr.write(JSON.stringify({f:s.efl,n:s.fno,focus:mm,extrapolated:D<last,ep:s.zEP}));
process.stdout.write(Buffer.from(out.buffer));

// Run the pinned Lens Bench optics engine, without a browser or eval.
// Keep ray slopes, not pre-blurred circles. y radial, x tangential.
'use strict';
const fs=require('node:fs'),path=require('node:path');
const [root,id,requested='0',rays='1024',config='0']=process.argv.slice(2);
const read=rel=>fs.readFileSync(path.join(root,rel),'utf8');
global.GLASSDB_RAW=read('js/glassdb.js').split('`')[1];
const O=require(path.resolve(root,'js/optics.js'));
function profile(key,count,N,cfg) {
  if (!/^[\w.+-]+$/.test(key)) throw Error('Invalid lens ID '+key);
  const d=JSON.parse(read('data/lenses/'+key+'.json'));
  let fd;
  try {fd=JSON.parse(read('data/focus/'+key+'.json'))} catch {}
  const at=d.cfgs?.[cfg]||{},stop=d.stop-1;
  const s=O.parsePrescription(d.tx).surfaces.map((a,i)=>({...a,
    R:at.rdy?.[i]??a.R,T:at.thi?.[i]??a.T,
    sd:i===stop?(cfg?null:fd?.stop)||null:(d.sdAp?.[i]??a.sd)}));
  const opts={lambdas:d.wl.map(row=>({nm:+row[0]})),primary:d.pri,stopIdx:stop,
    apertureMode:s[stop]?.sd?'stop':d.apmode,epd:d.epd||d.fno,
    fno:at.fno||d.fno,rayAiming:true,sdAp:d.sdAp,objDist:at.obj||d.objd||null};
  let sys=O.buildSystem(s,opts);
  const f=Math.abs(sys.efl),base=Math.abs(sys.fno);
  if(!(f>0 && base>0 && Number.isFinite(f+base)))throw Error('Bad prescription');
  if(N>base+0.001){
    s[stop].sd=sys.sdStop*base/N;
    opts.apertureMode='stop';sys=O.buildSystem(s,opts);
  }
  const ap=O.hardApertures(sys,opts);
  const wave=(+d.wl[d.pri][0])/1000;
  const radius=d.fmode==='angle'?f*Math.tan(Math.min(87,d.fov)*Math.PI/180):(+d.fov||21.63);
  const fields=[];
  for(const t of (count<100?[0,.65,1]:[0,.30,.55,.75,.90,1])){
    let angle=d.fmode==='angle'?Math.min(87,d.fov)*t:Math.atan(radius*t/f)*180/Math.PI;
    let cloud=[],stops=[],fraction=1;
    for(let tries=0;tries<10;tries++){
      function ray(u,v,l) {
        const e=O.pupilXY(sys,angle,u,v,l);
        if(!e)return null;
        const a=O.startRay(sys,angle,e.ex,e.ey);
        const r=O.traceRay(sys,a.P,a.D,l,false,undefined,!!ap,ap);
        if(!r.ok||r.apMax>1.000001||Math.abs(r.D[2])<1e-7)return null;
        const x=r.D[0]/r.D[2],y=r.D[1]/r.D[2],z=sys.zImg-r.P[2];
        return [r.P[0]+z*x,r.P[1]+z*y,x,y];
      }
      cloud=[];
      stops=[];
      const chief=ray(0,0,wave);
      if(chief){
        for(let i=0;i<count;i++){
          const a=2.399963229728653*i,r=Math.sqrt((i+.5)/count),u=r*Math.cos(a),v=r*Math.sin(a);
          const p=ray(u,v,wave);
          if(!p)continue;
          const row=p.map((x,j)=>x-chief[j]);
          if(count>=100)for(const l of [.635,.470]){
            const more=ray(u,v,l)||p;
            row.push(more[0]-chief[0],more[1]-chief[1]);
          }
          if(row.every(Number.isFinite)){
            cloud.push(row.map(x=>+x.toFixed(7)));
            if(count>=100)stops.push([u,v].map(x=>+x.toFixed(7)));
          }
        }
      }
      if(cloud.length>=Math.max(3,count*.05) || angle===0)break;
      angle*=.82;fraction*=.82;
    }
    if(cloud.length<3)throw Error('Too few rays at field '+t);
    fields.push({t,angle,fraction,cloud,stops});
  }
  return {key,f,base,n:Math.abs(sys.fno),radius,config:cfg,physicalStops:!!ap,fields};
}
if(id==='*'){
  const data=JSON.parse(read('data/index.js').split('index:')[1].split(',inline:')[0]);
  for(const {id:key} of data){
    try { console.log(JSON.stringify(profile(key,+rays,0,0))); }
    catch(e) {console.log(JSON.stringify({key,error:String(e)}));}
  }
} else process.stdout.write(JSON.stringify(profile(id,+rays,+requested,+config)));

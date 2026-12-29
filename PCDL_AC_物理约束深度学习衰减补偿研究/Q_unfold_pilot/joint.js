'use strict'
const {dataset,run,matrix,mul,sum2,T}=require('./core')
const fs=require('fs'),w=require('./weights.json')['1']
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0)
function state(y,q){
 const z=run({y},w,q).z,r=mul(matrix(q),z).map((v,i)=>v-y[i])
 const f=[100/q]
 for(const a of [y,z,r]){
  let b=a
  for(let d=0;d<3;d++){
   for(const [i,j] of [[0,T],[0,64],[64,T]])
    f.push(Math.log(1e-9+sum2(b.slice(i,j))/(j-i)))
   b=b.slice(1).map((v,i)=>v-b[i])
  }
 }
 return {z,f,res:Math.sqrt(sum2(r)/sum2(y))}
}
// Fit a shared linear correction for beta=100/Q using training labels only.
function fit(train){
 const rows=train.flatMap(({y,q})=>[25,35,45,55,65,75,85,95].map(p=>[state(y,p).f,100/q-100/p]))
 const avg=g=>rows.reduce((s,[f,b])=>s+g(f,b),0)/rows.length
 const mu=rows[0][0].map((_,i)=>avg(f=>f[i])),sd=mu.map((m,i)=>Math.sqrt(avg(f=>(f[i]-m)**2)))
 const a=rows.map(([f,b])=>[features(f,{mu,sd}),b])
 const M=a[0][0].map((_,i,F)=>[...F.map((_,j)=>a.reduce((s,[x])=>s+x[i]*x[j],i===j?8:0)),a.reduce((s,[x,b])=>s+x[i]*b,0)])
 for(let i=0;i<M.length;i++){
  M[i]=M[i].map(v=>v/M[i][i])
  for(let j=0;j<M.length;j++)if(i!==j)M[j]=M[j].map((v,k)=>v-M[j][i]*M[i][k])
 }
 return {mu,sd,c:M.map(row=>row.at(-1))}
}
function features(f,m){return [1,...f.map((v,i)=>(v-m.mu[i])/m.sd[i])]}
function compensate(y,m,q=55){
 if(y.length!==T||!Array.from(y).every(Number.isFinite)||!sum2(y))throw Error('Expected 128 finite, nonzero trace samples')
 const path=[]
 for(let k=0;k<=5;k++){
  const {z,f,res}=state(y,q)
  path.push({q,z:Array.from(z),res})
  const delta=dot(features(f,m),m.c)
  q=Math.round(Math.max(25,Math.min(95,100/Math.max(1,100/q+.55*delta))))
 }
 return path
}
module.exports={compensate}
if(require.main===module){
 const {train,test}=dataset(),model=fit(train)
 fs.writeFileSync('update.json',JSON.stringify(model))
 const lines=['trace,stage,trueQ,Q,relativeResidual,SNR'],scores=[]
 const paths=test.map(({y})=>compensate(y,model))
 for(let k=0;k<=5;k++){
  let sq=0,snr=0,wins=0
  test.forEach(({q,x},i)=>{
   const {q:p,z,res}=paths[i][k],score=a=>10*Math.log10(sum2(x)/sum2(x.map((v,j)=>v-a[j]))),s=score(z)
   sq+=(p-q)**2;snr+=s;wins+=s>score(paths[i][0].z)
   lines.push([i,k,q,p,res,s].join(','))
  })
  scores.push([k,Math.sqrt(sq/test.length),snr/test.length,wins])
 }
 console.table(scores)
 fs.writeFileSync('iterations.csv',lines.join('\n'))
 fs.writeFileSync('summary.csv',['stage,Q_RMSE,SNR,wins',...scores].join('\n'))
 fs.writeFileSync('example.json',JSON.stringify({y:Array.from(test[0].y),path:paths[0]}))
 console.log(paths.slice(0,6).map(a=>a.map(s=>s.q)))
}

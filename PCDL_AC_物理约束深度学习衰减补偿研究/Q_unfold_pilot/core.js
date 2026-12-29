'use strict'
const fs=require('node:fs'), {PI,cos,sin,exp,tanh,sqrt,log10}=Math
const T=128,N=256,dt=.004,K=4,H=6,W=9,P=H*(W+1)
const vec=n=>new Float64Array(n), sum2=x=>x.reduce((s,v)=>s+v*v,0)
let seed=4731
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
const normal=()=>sqrt(-2*Math.log(1-rand()))*cos(2*PI*rand())
const cache=new Map()
// Wang kernel, constant Q per trace, reference 30 Hz, zero time origin.
function matrix(q){
 if(cache.has(q))return cache.get(q)
 let A=vec(T*T),C=vec(N),S=vec(N)
 for(let i=0;i<N;i++){C[i]=cos(2*PI*i/N);S[i]=sin(2*PI*i/N)}
 for(let k=0;k<=N/2;k++){
  let f=k/(N*dt),p=(f/30)**(1/(PI*q))
  for(let i=0;i<T;i++){
   let a=(k===0||k===N/2?1:2)/N*exp(-PI*f*p*i*dt/q),b=2*PI*f*p*i*dt
   let c=a*cos(b),s=a*sin(b)
   for(let j=0;j<T;j++)A[i*T+j]+=c*C[j*k%N]+s*S[j*k%N]
  }
 }
 cache.set(q,A);return A
}
function mul(A,x,tr=false){
 let z=vec(T)
 for(let i=0;i<T;i++){
  if(tr){for(let j=0;j<T;j++)z[j]+=A[i*T+j]*x[i]}
  else{let s=0;for(let j=0;j<T;j++)s+=A[i*T+j]*x[j];z[i]=s}
 }
 return z
}
function data(n,qs){
 return Array.from({length:n},(_,m)=>{
 let q=qs[m%qs.length],x=vec(T),f=22+16*rand()
 for(let l=0;l<14;l++){
  let t=6+rand()*(T-12),a=normal()
  for(let i=0;i<T;i++){let u=(PI*f*dt*(i-t))**2;x[i]+=a*(1-2*u)*exp(-u)}
 }
 let scale=sqrt(sum2(x)/T);x=x.map(v=>v/scale)
 let y=mul(matrix(q),x),noise=y.map(normal),r=.1*sqrt(sum2(y)/sum2(noise))
 y=y.map((v,i)=>v+r*noise[i])
 return {q,x,y}
 })
}
function dataset(){seed=4731;const train=data(192,[25,35,45,55,65,75,85,95]),test=data(120,[30,40,50,60,70,80]);return {train,test}}
// Shared residual CNN after each Landweber step. Backprop through all steps.
function run({x,y,q},w,mode,g){
 let A=mode?matrix(mode===1?q:mode):null,z=y,tape=[]
 for(let k=0;k<K;k++){
  let u=z
  if(A){
   let d=mul(A,mul(A,z).map((v,i)=>v-y[i]),true)
   u=z.map((v,i)=>v-.95*d[i])
  }
  z=u.slice()
  if(!w)continue
  let h=vec(T*H)
  for(let a=0;a<H;a++)for(let i=0;i<T;i++){
   let s=0
   for(let j=0;j<W;j++){let l=i+j-4;if(l>=0&&l<T)s+=w[a*W+j]*u[l]}
   z[i]+=w[H*W+a]*(h[a*T+i]=tanh(s))
  }
  if(g)tape.push({u,h})
 }
 if(!x)return {z}; let e=z.map((v,i)=>v-x[i]),loss=sum2(e)/T
 if(g){
  let b=e.map(v=>2*v/T)
  for(let {u,h} of tape.reverse()){
   let r=b.slice()
   for(let a=0;a<H;a++)for(let i=0;i<T;i++){
    let v=h[a*T+i],d=b[i]*w[H*W+a]*(1-v*v)
    g[H*W+a]+=b[i]*v
    for(let j=0;j<W;j++){let l=i+j-4;if(l>=0&&l<T){g[a*W+j]+=d*u[l];r[l]+=d*w[a*W+j]}}
   }
   if(A){let d=mul(A,mul(A,r),true);b=r.map((v,i)=>v-.95*d[i])}else b=r
  }
 }
 return {loss,z}
}

module.exports={dataset,run,matrix,mul,sum2,T}


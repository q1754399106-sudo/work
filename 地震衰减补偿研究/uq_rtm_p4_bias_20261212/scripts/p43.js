// P4.2 exploratory independent spectral check. Node.js, no dependencies.
// No blind wells, no RTM. 49 independent bins. Same source for three paths.
// Order: R0, inverse, Wiener, lower-bound gate, third-path test, phase-only test, both tests.
function checkP4() {
  let seed=20261229
  function u(){seed=(Math.imul(1664525,seed)+1013904223)>>>0; return (seed+.5)/4294967296}
  function z(){let r=Math.sqrt(-Math.log(u())),a=2*Math.PI*u();return [r*Math.cos(a),r*Math.sin(a)]}
  const pi=Math.PI, F=Array.from({length:49},(_,i)=>10+i/2)
  const avg=x=>x.reduce((a,b)=>a+b,0)/x.length
  const se=x=>{let m=avg(x);return Math.sqrt(avg(x.map(t=>(t-m)**2))/(x.length-1))}
  function solve(a,b,dt){
    // noise-corrected power of a longer path and b shorter. Match their centroids.
    let x=0
    for(let j=0;j<8;j++){
      let s=0,t=0,s1=0,t1=0,s2=0,t2=0
      for(let i=0;i<F.length;i++){
        let d=F[i]-22, h=Math.exp(pi*dt*d*x), A=a[i]*h, B=b[i]/h
        s+=A; t+=B; s1+=A*d; t1+=B*d; s2+=A*d*d; t2+=B*d*d
      }
      let e=s1/s-t1/t,v=s2/s-(s1/s)**2+t2/t-(t1/t)**2
      if(!(s>0&&t>0&&v>0)) return NaN
      if(Math.abs(e)<1e-7) return x
      x-=e/(pi*dt*v)
      if(Math.abs(x)>.08) return NaN
    }
    return NaN
  }
  const out=[], N=1000, regimes={
    narrow:[120,.15,0,0,.002,0,0],wide:[120,.45,0,0,.08,0,0],
    constant:[120,0,0,0,.08,0,0],drift:[120,.2,.6,0,.002,0,0],
    weak:[800,.2,.4,.42,.08,0,0],zero:[Infinity,0,0,0,.08,0,0],
    mismatch:[120,.2,0,0,.08,.15,0],confounded:[120,.2,0,0,.08,.15,.075],delay:[120,.2,0,0,.08,0,0],alias:[120,.2,0,0,.08,0,0]
  }
  for(const [name,[Q,sd,color,mult,noise,short,mid]] of Object.entries(regimes)){
    let errors=Array.from({length:7},()=>[]), op=Array(7).fill(0), invalid=0
    for(let it=0;it<N;it++){
      let beta=color*Math.SQRT2*z()[0], phi=2*pi*u()
      const common=F.map(f=>(f/22)**beta*(1+mult*Math.cos(2*pi*.471*f+phi)*Math.exp(-.04*(f-10))))
      const draw=()=>Math.exp(sd*Math.SQRT2*z()[0]-sd*sd/2)/Q
      let xs=[],diff=[],dp=[],long=F.map(()=>0),nf=0
      for(let block=0;block<8;block++){
        let eta=draw(),floor=0,cxy=0,cxx=0,P=[[],[],[]]
        for(let j=0;j<6*F.length;j++) floor-=noise*Math.log(u())/(6*F.length)
        nf+=floor/8
        for(let i=0;i<F.length;i++){
          let f=F[i],amp=[1,.5,.75].map((t,k)=>common[i]*Math.exp(-pi*f*(eta*t-(name==='alias'?.005*(1-t):0)))*(f/22)**[0,short,mid][k])
          let row=[0,0,0],K=2*f*Math.log(f/25)
          let phase=K*.5*(eta+(name==='alias'?.005:0))+(name==='delay'?2*pi*f*.002:0)
          let co=Math.cos(phase),si=Math.sin(phase)
          for(let j=0;j<6;j++){
            let [a,b]=z(),L,M
            for(let k=0;k<3;k++){
              let [c,d]=z()
              let X=amp[k]*a+Math.sqrt(noise)*c,Y=amp[k]*b+Math.sqrt(noise)*d
              row[k]+=(X*X+Y*Y)/6
              if(k===0){L=X;M=Y}
              if(k===1){
                let re=L*X+M*Y, im=M*X-L*Y
                cxy-=2*K*(im*co-re*si)
                cxx+=K*K*(re*co+im*si)
              }
            }
          }
          // circular noise allows dropping a global phase within each power sample
          for(let k=0;k<3;k++) P[k].push(row[k]-floor)
          long[i]+=row[0]/8
        }
        let x=solve(P[0],P[1],.5)
        dp.push(x-(cxx>0?cxy/cxx:NaN));xs.push(x); diff.push(x-solve(P[0],P[2],.25))
      }
      const m=avg(xs),lo=m-2.364624*se(xs)
      if(!Number.isFinite(m)) invalid++
      const ok=m>1/600&&m<1/30&&lo>0
      const strong=ok&&lo>1/600
      const consistent=Math.abs(avg(diff))<=2.364624*se(diff)
      const pc=Math.abs(avg(dp))<=2.364624*se(dp)
      const gates=[false,ok,ok,strong,strong&&consistent,strong&&pc,strong&&pc&&consistent]
      const actual=draw(),sums=Array(7).fill(0)
      let norm=0
      for(let i=0;i<F.length;i++){
        let f=F[i],k=2*f*Math.log(f/25),a=Math.exp(-pi*f*actual),p=k*actual
        let [r,s]=z(),[nr,ns]=z()
        r*=common[i]; s*=common[i]; norm+=r*r+s*s
        let y=a*(r*Math.cos(p)+s*Math.sin(p))+Math.sqrt(noise)*nr
        let v=a*(s*Math.cos(p)-r*Math.sin(p))+Math.sqrt(noise)*ns
        let x=ok?m:0, g=Math.exp(pi*f*x),d=g*g/360+nf
        let legacy=(g+d)/(1+d)
        let obs=avg(long.slice(Math.max(0,i-3),i+4))
        let bounded=Math.min(10,Math.max(1,g*(1-nf/Math.max(obs,1e-12))))
        for(let j=0;j<7;j++){
          let ph=gates[j]?k*x:0,h=gates[j]?(j===1?legacy:bounded):1
          sums[j]+=(h*(y*Math.cos(ph)-v*Math.sin(ph))-r)**2+
                   (h*(y*Math.sin(ph)+v*Math.cos(ph))-s)**2
        }
      }
      sums.forEach((a,j)=>{errors[j].push(Math.sqrt(a/norm)); op[j]+=Number(gates[j])})
    }
    errors.forEach((v,j)=>{
      let delta=v.map((a,i)=>a-errors[0][i])
      out.push([name,j,N,invalid,op[j],avg(v),avg(delta),se(delta),delta.filter(d=>d>1e-12).length])
    })
  }
  return out
}
console.log(JSON.stringify(checkP4()))

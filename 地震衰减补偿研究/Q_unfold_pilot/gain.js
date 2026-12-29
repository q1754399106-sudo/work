const {dataset}=require('./core'),{compensate}=require('./joint'),m=require('./update.json')
for(const gain of [.8,1,1.2]){
 const {test}=dataset()
 console.log(gain,Math.sqrt(test.reduce((s,{y,q})=>s+(compensate(y.map(v=>gain*v),m).at(-1).q-q)**2,0)/test.length))
}

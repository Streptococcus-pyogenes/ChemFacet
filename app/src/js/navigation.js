const storageKey='chemfacet.v1:'+location.pathname
const domains=app.querySelector('.domains'),choices=[...domains.querySelectorAll('[data-domain]')]
const hub={pages:[],active:0,
 names:[['Small Molecule','저분자'],['Protein Sequence','아미노산 서열'],['Protein Structure','단백질 구조']],
 prediction(i,ko){return i?(ko?'기능 예측':'Function Prediction'):(ko?'물성·활성 예측':'Properties & Activity')},
 open(i,ko){
  this.active=i===0?0:1
  this.pages.forEach((v,j)=>v.root.hidden=j!==this.active)
  const target=this.pages[this.active]
  target.show(ko,i===2?'xyz':'seq')
  this.save()
 },
 save(){
  try{
   const [molecule,protein]=this.pages.map(x=>x.read())
   const view={edition:'prediction-details',active:this.active,molecule,protein}
   const encoded=JSON.stringify(view)
   if(encoded.length<=16384)localStorage.setItem(storageKey,encoded)
  }catch{} // Local file storage can be disabled.
 },
 restore(data){
  const o=data?.privateContent?.edition==='prediction-details'?data.privateContent:null
  if(o&&this.active===o.active&&JSON.stringify(this.pages.map(v=>v.read()))===JSON.stringify([o.molecule,o.protein]))return
  if(activeViewer)exitViewer()
  this.active=o?.active===1?1:0
  this.pages.forEach((v,j)=>{v.root.hidden=j!==this.active;v.restore(o?data:null)})
  this.pages[this.active].paint()
 },
 controls(root,i,ko,input){
  const domain=i===1&&input==='xyz'?2:i
  const subject=this.names[domain][ko?1:0]
  root.setAttribute('aria-label','ChemFacet · '+subject)
  if(i!==this.active)return
  const workspace=root.querySelector('.workspace')
  if(domains.parentElement!==workspace)workspace.prepend(domains)
  domains.setAttribute('aria-label',ko?'분석 대상':'Molecule or protein')
  choices.forEach((b,index)=>{
   const label=this.names[index][ko?1:0]
   b.setAttribute('aria-pressed',String(domain===index))
   b.setAttribute('aria-label',ko?label+' · '+this.names[index][0]:label)
   b.querySelector('strong').textContent=label
  })
 }
}
const ramps=[null,[[9,19,40],[23,53,104],[39,91,165],[101,153,214],[235,239,242]],[[56,12,10],[117,35,24],[180,57,41],[225,118,89],[251,236,222]],[[41,42,40],[118,120,116],[193,194,191],[226,228,222],[247,247,245]],
 [[46,26,4],[114,72,12],[198,144,25],[244,194,83],[255,246,205]],
 [[6,32,23],[16,76,49],[30,133,82],[99,178,118],[223,247,215]],
 [[32,9,44],[79,41,101],[122,79,154],[184,149,203],[245,238,253]],
 [[51,12,5],[134,55,17],[202,96,36],[239,161,94],[255,237,202]]
].map(p=>p&&Array.from({length:256},(_,i)=>{
 const x=i/255*4,j=Math.min(3,Math.floor(x))
 return p[j].map((a,k)=>a+(p[j+1][k]-a)*(x-j))
}))
function dye(p,k,mat,t,base){
 if(!mat)return
 const rgb=ramps[mat][Math.min(255,Math.max(0,Math.round((t*.70+base*.30)*255)))]
 for(let c=0;c<3;c++)p[k+c]=rgb[c]
 p[k+3]=255
}

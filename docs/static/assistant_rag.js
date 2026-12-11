/* Local RAG bridge for assistant.html.
 * Reuses the public browser index (same files, same SHA-256 verification as
 * browser_search.js) without modifying the search page. The ranking pipeline is
 * a faithful copy: lexical postings + e5-small semantic + RRF (1 / .35).
 * Exposes retrieve(query, k, onProgress) -> {mode, rows:[{title,ds_name,dtype,snippet,url}]}
 * Retrieval is not equipment diagnosis (diagnosis_supported=false).
 */
const site = new URL('../', import.meta.url);
const asset = path => new URL(path, site).href;

const st = { config:null, meta:null, docs:[], docMap:new Map(), chunks:[], lex:null,
  vectors:null, corePromise:null, vectorPromise:null, modelPromise:null, pipe:null,
  inference:Promise.resolve() };

async function json(url){const r=await fetch(url);if(!r.ok)throw new Error('파일 다운로드 실패 (HTTP '+r.status+')');return r.json();}
async function checked(name){
  const info=st.meta.assets[name];if(!info)throw new Error('인덱스 검증 정보 없음');
  const r=await fetch(asset(st.config.index_path+name));if(!r.ok)throw new Error(name+' HTTP '+r.status);
  const bytes=await r.arrayBuffer();if(bytes.byteLength!==info.bytes)throw new Error(name+' 크기 불일치');
  if(!globalThis.crypto?.subtle)throw new Error('무결성 검증에 HTTPS 또는 localhost가 필요합니다');
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if(hash!==info.sha256)throw new Error(name+' SHA-256 불일치');
  return name.endsWith('.json')?JSON.parse(new TextDecoder().decode(bytes)):bytes;
}
function loadCore(){
  if(st.corePromise)return st.corePromise;
  st.corePromise=(async()=>{
    st.config=await json(asset('static/search-config.json'));
    if(st.config.browser_search!==true||st.config.api_base)throw new Error('무료 브라우저 검색 설정이 아닙니다');
    if(st.config.index_path!=='static/browser-index-public-v1/')throw new Error('승인되지 않은 인덱스 경로');
    st.meta=await json(asset(st.config.index_path+'meta.json'));
    if(st.meta.dim!==384||st.meta.pooling!=='mean_attention_mask'||st.meta.query_prefix!=='query: '||st.meta.excerpt_limit!==200)throw new Error('인덱스 전처리 불일치');
    st.docs=await checked('docs.json');st.docMap=new Map(st.docs.map(d=>[d.id,d]));
    [st.chunks,st.lex]=await Promise.all([checked('chunks.json'),checked('lexical.json')]);
    if(st.chunks.length!==st.meta.count||st.chunks.some(c=>typeof c.t!=='string'||[...c.t].length>200||!st.docMap.has(c.d)))throw new Error('공개 발췌 구조 불일치');
    return st;
  })();return st.corePromise;
}
async function loadVectors(){
  if(!st.vectorPromise)st.vectorPromise=(async()=>{
    const bytes=await checked('vectors.bin');const v=new Float32Array(bytes);
    if(v.length!==st.meta.count*st.meta.dim)throw new Error('벡터 차원 불일치');
    for(const x of v)if(!Number.isFinite(x))throw new Error('유효하지 않은 벡터');
    st.vectors=v;return v;
  })().catch(e=>{st.vectorPromise=null;throw e;});
  return st.vectorPromise;
}
async function loadModel(onProgress){
  if(!st.modelPromise)st.modelPromise=(async()=>{
    const T=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2/dist/transformers.min.js');
    T.env.allowLocalModels=false;
    T.env.backends.onnx.wasm.numThreads=1;
    st.pipe=await T.pipeline('feature-extraction',st.meta.browser_model,{revision:st.meta.browser_model_revision,dtype:'q8',device:'wasm',progress_callback:p=>{
      if(p.status==='progress'&&p.total&&onProgress)onProgress('근거 모델 다운로드 '+Math.round(100*p.loaded/p.total)+'%');
    }});
    return st.pipe;
  })().catch(e=>{st.modelPromise=null;st.pipe=null;throw e;});
  return st.modelPromise;
}
function tokenize(query,lex){
  const stop=new Set(lex.stop),out=[];
  for(const w of String(query).toLowerCase().replace(/[^가-힣a-z0-9]+/g,' ').split(/\s+/)){out.push(w);if(lex.synonyms[w])out.push(...lex.synonyms[w].split(' '));}
  return [...new Set(out.filter(w=>w.length>=2&&!stop.has(w)))];
}
function lexicalRank(query,lex,k=20){
  const words=tokenize(query,lex),scores=new Map();
  if(!words.length)return [];
  for(const w of words)for(const [i,n] of lex.postings[w]||[]){const v=scores.get(i)||[0,0];v[0]+=Math.log(1+n);v[1]++;scores.set(i,v);}
  return [...scores].map(([i,[hit,coverage]])=>({i,score:hit*(.5+coverage/words.length)})).filter(r=>r.score>0).sort((a,b)=>b.score-a.score||a.i-b.i).slice(0,k);
}
function reciprocalRank(lex,sem){
  const scores=new Map();lex.forEach((r,i)=>scores.set(r.i,(scores.get(r.i)||0)+1/(61+i)));
  sem.forEach((r,i)=>scores.set(r.i,(scores.get(r.i)||0)+.35/(61+i)));
  return [...scores].map(([i,score])=>({i,score})).sort((a,b)=>b.score-a.score||a.i-b.i);
}
async function semanticRank(query){
  await Promise.all([loadVectors(),loadModel()]);
  const run=st.inference.catch(()=>{}).then(async()=>{
    const tensor=await st.pipe(st.meta.query_prefix+query,{pooling:'mean',normalize:true,truncation:true,max_length:st.meta.max_length});
    const q=tensor.data;if(q.length!==st.meta.dim||Array.from(q).some(x=>!Number.isFinite(x)))throw new Error('질의 임베딩 차원/값 불일치');
    let norm=0;for(const x of q)norm+=x*x;if(Math.abs(norm-1)>.01)throw new Error('질의 정규화 불일치');
    const ranked=[];
    for(let i=0;i<st.chunks.length;i++){let score=0;const offset=i*st.meta.dim;for(let d=0;d<q.length;d++)score+=st.vectors[offset+d]*q[d];ranked.push({i,score});}
    return ranked.sort((a,b)=>b.score-a.score||a.i-b.i).slice(0,10);
  });st.inference=run;return run;
}
export async function retrieve(query,k=5,onProgress){
  query=String(query).trim().slice(0,500);
  if(!query)return {mode:'none',rows:[]};
  await loadCore();
  const lex=lexicalRank(query,st.lex,20);
  let mode='lexical',ranked=lex;
  try{
    if(onProgress)onProgress('근거 벡터 검색 준비 중…');
    const sem=await semanticRank(query);
    ranked=reciprocalRank(lex,sem);mode='hybrid';
  }catch(e){mode='lexical';}
  const rows=ranked.slice(0,k).map(r=>{
    const c=st.chunks[r.i],d=st.docMap.get(c.d);
    const url=new URL('document/'+encodeURIComponent(d.id)+'.html',site);
    url.hash='chunk-'+c.i;
    return {title:c.l||d.title,ds_name:d.ds_name||d.title,dtype:d.dtype,snippet:c.t,url:url.href,doc_id:d.id,chunk_id:c.i};
  });
  return {mode,rows};
}

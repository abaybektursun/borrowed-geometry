/* ---------- theme toggle ---------- */
(function(){
  const root=document.documentElement, btn=document.getElementById('theme');
  const saved=localStorage.getItem('theme');
  if(saved) root.dataset.theme=saved;
  const sysDark=matchMedia('(prefers-color-scheme:dark)');
  const icon=()=>{const d=(root.dataset.theme||(sysDark.matches?'dark':'light'))==='dark';btn.textContent=d?'☀':'☾';};
  icon();
  btn.addEventListener('click',()=>{
    const cur=root.dataset.theme||(sysDark.matches?'dark':'light');
    root.dataset.theme=cur==='dark'?'light':'dark';
    localStorage.setItem('theme',root.dataset.theme); icon();
  });
})();

/* ---------- reading progress ---------- */
(function(){
  const bar=document.querySelector('.progress'), de=document.documentElement;
  const upd=()=>{const s=de.scrollTop/(de.scrollHeight-de.clientHeight||1);bar.style.transform='scaleX('+Math.min(1,Math.max(0,s))+')';};
  addEventListener('scroll',upd,{passive:true}); addEventListener('resize',upd); upd();
})();

/* ---------- scroll reveal ---------- */
(function(){
  const io=new IntersectionObserver((es)=>{es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target);}});},{threshold:0,rootMargin:'0px 0px -8% 0px'});
  document.querySelectorAll('.reveal').forEach(el=>io.observe(el));
  // Fallback: an element taller than the viewport can never satisfy a high
  // intersection threshold; threshold:0 above fixes that, but if IntersectionObserver
  // is unavailable, reveal everything so content is never stuck invisible.
  if(!('IntersectionObserver' in window)) document.querySelectorAll('.reveal').forEach(el=>el.classList.add('in'));
})();

/* ---------- dashboard detail ---------- */
(function(){
  const data={
    features:{side:'holds',title:'Features — the model’s vocabulary',
      body:'A sparse autoencoder reads which concept-directions exist inside the model. After fine-tuning, every concept it scans is still present and decodable.',
      blind:'Blind to: whether those features are still used. A concept can be perfectly present and causally inert.'},
    geometry:{side:'holds',title:'Geometry — the arrangement',
      body:'A within-model overlap measure checks whether the text-token geometry is intact. It sits 10–18× above the random-overlap floor — by this measure, preserved.',
      blind:'Blind to: the change in the map ΔW. The arrangement is largely intact while the linear map that combines these directions is rewritten. (A coarser cross-model measure — Figure 3 — shows the language tower substantially rebuilt; geometry is the least consistent of the three witnesses.)'},
    distribution:{side:'holds',title:'Distribution — what it says',
      body:'A low-rank graft closes 58% of the KL gap between the adapted and base output distributions.',
      blind:'Blind to: how the outputs are produced. The same graft installs 0% of the task — matching the distribution does not require the computation.'},
    capability:{side:'does',title:'Capability — what it can do',
      body:'Behavioral evaluation: free-standing factual questions, scored. Through a choice-letter readout: 25% (chance for a balanced four-way item), down from 53% for the pretrained backbone. This is the only one of the four that reads computation — where ΔW acts. But "capability" is interface-relative: on the same deleted checkpoint, a content readout (score the answer text, no letters shown) retains ~85% — the choice-letter readout collapsed, the knowledge mostly did not.',
      blind:'Blind to: which interface you read through. The choice-letter axis reads "gone" while the content axis reads "kept"; the relearning that "restores" the letter score re-prices the readout, not the knowledge (REPRICE, sealed n=7453). The swap-back diagnostic still localizes the letter-readout loss to the decoder weights — but it is the readout that moved.'}
  };
  const el=document.getElementById('dashDetail');
  const tabs=[...document.querySelectorAll('.light')];
  function show(k){
    const d=data[k];
    el.innerHTML='<span class="side '+d.side+'">'+(d.side==='holds'?'reads what it holds':'reads what it does')+'</span>'
      +'<h4>'+d.title+'</h4><p>'+d.body+'</p><span class="blind">'+d.blind+'</span>';
    tabs.forEach(t=>t.setAttribute('aria-selected',t.dataset.k===k));
  }
  tabs.forEach(t=>{
    t.addEventListener('click',()=>show(t.dataset.k));
    t.addEventListener('mouseenter',()=>show(t.dataset.k));
    t.addEventListener('focus',()=>show(t.dataset.k));
  });
  show('capability');
})();

/* ---------- animated bars on view ---------- */
(function(){
  const io=new IntersectionObserver((es)=>{es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target);}});},{threshold:.4});
  ['asymFig','graftFig'].forEach(id=>{const n=document.getElementById(id);if(n)io.observe(n);});
})();

/* ---------- mechanism: real outer-product accumulation + Jacobi spectrum ---------- */
(function(){
  const d=10, N=40;
  // deterministic gaussian vectors (mulberry32 + Box-Muller)
  function rng(seed){return function(){seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
  const rand=rng(20260601);
  function gauss(){let u=0,v=0;while(u===0)u=rand();while(v===0)v=rand();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
  const deltas=[],xs=[];
  for(let i=0;i<N;i++){const D=[],X=[];for(let j=0;j<d;j++){D.push(gauss());X.push(gauss());}deltas.push(D);xs.push(X);}

  function buildM(t){const M=[];for(let a=0;a<d;a++){M.push(new Array(d).fill(0));}
    for(let i=0;i<t;i++){const D=deltas[i],X=xs[i];for(let a=0;a<d;a++){const da=D[a];for(let b=0;b<d;b++)M[a][b]+=da*X[b];}}return M;}
  function gram(M){const A=[];for(let a=0;a<d;a++)A.push(new Array(d).fill(0));
    for(let a=0;a<d;a++)for(let b=0;b<d;b++){let s=0;for(let k=0;k<d;k++)s+=M[k][a]*M[k][b];A[a][b]=s;}return A;}
  function jacobi(Ain){const A=Ain.map(r=>r.slice());
    for(let sweep=0;sweep<60;sweep++){let off=0;
      for(let p=0;p<d;p++)for(let q=p+1;q<d;q++)off+=A[p][q]*A[p][q];
      if(off<1e-10)break;
      for(let p=0;p<d;p++)for(let q=p+1;q<d;q++){if(Math.abs(A[p][q])<1e-14)continue;
        const phi=.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]),c=Math.cos(phi),s=Math.sin(phi);
        for(let i=0;i<d;i++){const ip=A[i][p],iq=A[i][q];A[i][p]=c*ip-s*iq;A[i][q]=s*ip+c*iq;}
        for(let i=0;i<d;i++){const pi=A[p][i],qi=A[q][i];A[p][i]=c*pi-s*qi;A[q][i]=s*pi+c*qi;}
      }}
    const ev=[];for(let i=0;i<d;i++)ev.push(Math.max(0,A[i][i]));return ev;}

  const mx=document.getElementById('mxSvg'), sp=document.getElementById('spSvg');
  const tOut=document.getElementById('tOut'), rOut=document.getElementById('rOut'), slider=document.getElementById('steps');
  const NS='http://www.w3.org/2000/svg';
  function cell(x,y,w,h,fill){const r=document.createElementNS(NS,'rect');r.setAttribute('x',x);r.setAttribute('y',y);r.setAttribute('width',w);r.setAttribute('height',h);r.setAttribute('rx',1.5);r.setAttribute('fill',fill);return r;}
  const accent=()=>getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()||'#bf3b1e';
  const faint=()=>getComputedStyle(document.documentElement).getPropertyValue('--faint').trim()||'#ece8df';

  function render(t){
    const M=buildM(t), ev=jacobi(gram(M));
    let sig=ev.map(Math.sqrt).sort((a,b)=>b-a);
    const smax=Math.max(...sig,1e-9);
    // effective rank: energy participation ratio (Σσ²)² / Σσ⁴
    let s2=0,s4=0; sig.forEach(s=>{const e=s*s;s2+=e;s4+=e*e;});
    const erank=s4>0?(s2*s2/s4):0;
    // matrix heatmap
    let maxA=0;for(let a=0;a<d;a++)for(let b=0;b<d;b++)maxA=Math.max(maxA,Math.abs(M[a][b]));maxA=maxA||1;
    const pad=10,cs=(220-2*pad)/d,ac=accent(),fc=faint();mx.textContent='';
    for(let a=0;a<d;a++)for(let b=0;b<d;b++){
      const v=Math.abs(M[a][b])/maxA, op=0.06+0.94*Math.pow(v,.7);
      const c=cell(pad+b*cs+1,pad+a*cs+1,cs-2,cs-2,fc);mx.appendChild(c);
      const c2=cell(pad+b*cs+1,pad+a*cs+1,cs-2,cs-2,ac);c2.setAttribute('opacity',op.toFixed(3));mx.appendChild(c2);
    }
    // spectrum bars
    sp.textContent='';const bw=(220-2*pad)/d, base=210;
    for(let i=0;i<d;i++){
      const h=Math.max(2,(sig[i]/smax)*(base-pad));
      sp.appendChild(cell(pad+i*bw+1.5,base-h,bw-3,h,i<Math.round(erank)?accent():faint()));
    }
    const axis=document.createElementNS(NS,'line');axis.setAttribute('x1',pad);axis.setAttribute('y1',base);axis.setAttribute('x2',220-pad);axis.setAttribute('y2',base);axis.setAttribute('stroke','currentColor');axis.setAttribute('opacity','.25');sp.appendChild(axis);
    tOut.textContent=t; rOut.textContent=erank.toFixed(1);
  }
  slider.addEventListener('input',()=>render(+slider.value));

  const reduce=matchMedia('(prefers-reduced-motion:reduce)').matches;
  let played=false;
  const io=new IntersectionObserver((es)=>{es.forEach(e=>{if(!e.isIntersecting)return;
    if(played){return;} played=true;
    if(reduce){slider.value=40;render(40);return;}
    let t=1;render(1);const id=setInterval(()=>{t++;slider.value=t;render(t);if(t>=40)clearInterval(id);},55);
  });},{threshold:.45});
  io.observe(document.getElementById('mxSvg').closest('.mech'));
  render(1);
  // re-render on theme change so heatmap colors track
  new MutationObserver(()=>render(+slider.value)).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
})();

/* (per-tower split chart folded into the consolidated scientific-charts block below) */

/* ===== native scientific charts from committed S3 data (figures/blog_data/*.json) ===== */
(function(){
  const NS="http://www.w3.org/2000/svg", MONO="'JetBrains Mono',ui-monospace,Menlo,monospace";
  const cv=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const C=()=>({green:cv("--green")||"#1f9a64",red:cv("--red")||"#cf3a2c",blue:cv("--ink-blue")||"#3a4d8f",
    accent:cv("--accent")||"#bf3b1e",muted:cv("--muted")||"#888",rule:cv("--rule")||"#ddd",
    rules:cv("--rule-strong")||"#bbb",bg:cv("--bg")||"#fff",fg:cv("--fg")||"#222"});
  const E=(n,a,t)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;return e;};
  const add=(svg,n,a,t)=>svg.appendChild(E(n,a,t));
  const T=(svg,x,y,s,o)=>{o=o||{};return add(svg,"text",{x,y,"font-size":o.fs||10.5,"text-anchor":o.an||"middle",
    fill:o.fill||"#888","font-weight":o.fw||400,...(o.mono?{"font-family":MONO}:{}),...(o.tf?{transform:o.tf}:{})},s);};
  const mount=(id,draw)=>{const svg=document.getElementById(id);if(!svg)return;
    const go=()=>{svg.textContent="";draw(svg,C());};go();
    new MutationObserver(go).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});};
  // shared scientific furniture: hairline horizontal grid + outward ticks, axis spines, capped error bars, legend
  const yaxis=(svg,c,L,R,Y,vals,fmt)=>vals.forEach(v=>{const y=Y(v);
    add(svg,"line",{x1:L,y1:y,x2:R,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.65});
    add(svg,"line",{x1:L-4,y1:y,x2:L,y2:y,stroke:c.rules,"stroke-width":1});
    T(svg,L-8,y+3.3,fmt(v),{an:"end",fs:9.5,fill:c.muted,mono:true});});
  const spine=(svg,c,L,R,T0,B)=>{add(svg,"line",{x1:L,y1:T0,x2:L,y2:B,stroke:c.rules,"stroke-width":1});
    add(svg,"line",{x1:L,y1:B,x2:R,y2:B,stroke:c.rules,"stroke-width":1});};
  const whisk=(svg,x,y0,y1,col,w)=>{w=w||2.6;
    add(svg,"line",{x1:x,y1:y0,x2:x,y2:y1,stroke:col,"stroke-width":1,opacity:.65});
    if(Math.abs(y0-y1)>1){add(svg,"line",{x1:x-w,y1:y0,x2:x+w,y2:y0,stroke:col,"stroke-width":1,opacity:.65});
      add(svg,"line",{x1:x-w,y1:y1,x2:x+w,y2:y1,stroke:col,"stroke-width":1,opacity:.65});}};
  const ytitle=(svg,c,ym,s)=>T(svg,14,ym,s,{fs:9.5,fill:c.muted,tf:"rotate(-90 14 "+ym+")"});
  const legend=(svg,c,x,y,items,kind)=>{let cx=x;items.forEach(([col,t])=>{
    if(kind==="ln"){add(svg,"line",{x1:cx,y1:y-3.5,x2:cx+16,y2:y-3.5,stroke:col,"stroke-width":2.2});
      add(svg,"circle",{cx:cx+8,cy:y-3.5,r:2.6,fill:c.bg,stroke:col,"stroke-width":1.5});}
    else add(svg,"rect",{x:cx,y:y-9,width:10,height:10,fill:col,opacity:.85});
    const tx=cx+(kind==="ln"?22:14);T(svg,tx,y,t,{an:"start",fs:10.5,fill:c.fg});
    cx=tx+t.length*5.7+16;});};

  /* Figure 3 — per-tower split: vision translated vs language rewritten (5 tasks, 95% CI) */
  const TW={SA:0.9327,SB:0.1594,tasks:[
    ["VQAv2",0.9316,0.1841,[0.901,0.960],[0.126,0.237]],["COCO-Cap",0.9296,0.2486,[0.880,0.970],[0.206,0.294]],
    ["RefCOCO",0.9946,0.0,[0.988,1.0],[0.0,0.0]],["TextVQA",0.8811,0.2228,[0.863,0.896],[0.205,0.246]],
    ["VSR",0.9264,0.1417,[0.878,0.977],[0.074,0.204]]]};
  mount("towerSvg",(svg,c)=>{
    const W=520,H=300,L=52,R=W-18,pt=28,pb=44,B=H-pb,ph=B-pt,Y=v=>B-v*ph;
    yaxis(svg,c,L,R,Y,[0,.25,.5,.75,1],v=>v*100); spine(svg,c,L,R,pt,B);
    const groups=[["Vision encoder",TW.SA,c.green,1,3,"translated"],["Language model",TW.SB,c.red,2,4,"rewritten"]];
    const bw=118,gap=(R-L-2*bw)/3;
    groups.forEach((g,gi)=>{const x=L+gap+gi*(bw+gap),m=g[1],col=g[2];
      add(svg,"rect",{x,y:Y(m),width:bw,height:B-Y(m),fill:col,opacity:.85});
      TW.tasks.forEach((t,ti)=>{const dx=x+bw*(0.18+0.64*ti/(TW.tasks.length-1)),ci=t[g[4]];
        whisk(svg,dx,Y(ci[0]),Y(ci[1]),c.fg); add(svg,"circle",{cx:dx,cy:Y(t[g[3]]),r:2.4,fill:c.bg,stroke:col,"stroke-width":1.4});});
      T(svg,x+bw/2,Y(m)+18,Math.round(m*100)+"%",{fs:15,fw:700,fill:c.bg,mono:true});
      T(svg,x+bw/2,B+16,g[0],{fs:11.5,fill:c.fg}); T(svg,x+bw/2,pt-9,g[5],{fs:9.5,fw:600,fill:col});});
    ytitle(svg,c,pt+ph/2,"task gain a base tower recovers (%)");
  });

  /* Figure 2 — W9: Diff-SAE reconstruction vs residual error of behavioural KL (L5/L12/L20, 95% CI) */
  const W9={layers:[5,12,20],
    recon:[[0.9861,0.9839,0.9882],[0.9730,0.9693,0.9763],[0.9733,0.9699,0.9763]],
    error:[[0.0160,0.0137,0.0182],[0.0133,0.0110,0.0158],[0.0333,0.0295,0.0375]]};
  mount("w9Svg",(svg,c)=>{
    const W=520,H=300,L=52,R=W-16,pt=32,pb=42,B=H-pb,ph=B-pt,Y=v=>B-v*ph,gw=(R-L)/3,bw=42;
    yaxis(svg,c,L,R,Y,[0,.25,.5,.75,1],v=>v*100); spine(svg,c,L,R,pt,B);
    W9.layers.forEach((Lr,i)=>{const cx=L+gw*i+gw/2;
      [[W9.recon[i],c.green,cx-bw-2],[W9.error[i],c.red,cx+2]].forEach(([d,col,bx])=>{
        add(svg,"rect",{x:bx,y:Y(d[0]),width:bw,height:B-Y(d[0]),fill:col,opacity:.85});
        whisk(svg,bx+bw/2,Y(d[1]),Y(d[2]),c.fg);});
      T(svg,cx,B+16,"layer "+Lr,{fs:11,fill:c.fg});
      T(svg,cx-bw/2-2,Y(W9.recon[i][0])+15,W9.recon[i][0].toFixed(2),{fs:11,fw:600,fill:c.bg,mono:true});
      T(svg,cx+bw/2+2,Y(W9.error[i][0])-6,W9.error[i][0].toFixed(2),{fs:10,fw:600,fill:c.red,mono:true});});
    legend(svg,c,L,pt-13,[[c.green,"reconstruction"],[c.red,"residual error"]],"sq");
    ytitle(svg,c,pt+ph/2,"behavioural KL recovered (%)");
  });

  /* Figure 4 — graft rank ladder: output-dist KL closed vs RefCOCO grounding (no-retrain SVD truncation) */
  const G={ranks:[8,32,128,512,1024],
    RKL:[0.5826,0.6168,0.6586,0.7385,0.871],RKLci:[[0.5761,0.5884],[0.6104,0.6227],[0.6528,0.6642],[0.7335,0.7436],[0.8682,0.8741]],
    Rcap:[0,0,0,0,0.7974],Rcapci:[[0,0],[0,0],[0,0],[0,0],[0.7454,0.8493]],rand:[0,2]};
  mount("graftSvg",(svg,c)=>{
    const W=520,H=312,L=52,R=W-18,pt=34,pb=50,B=H-pb,ph=B-pt,Y=v=>B-v*ph,n=5,X=i=>L+(R-L)*(i+0.5)/n;
    yaxis(svg,c,L,R,Y,[0,.25,.5,.75,1],v=>v*100); spine(svg,c,L,R,pt,B);
    G.ranks.forEach((r,i)=>{add(svg,"line",{x1:X(i),y1:B,x2:X(i),y2:B+4,stroke:c.rules,"stroke-width":1});
      T(svg,X(i),B+16,String(r),{fs:10,fill:c.fg,mono:true});});
    T(svg,(L+R)/2,B+34,"graft rank  (full effective rank ≈ 1440)",{fs:10,fill:c.muted});
    const ser=(arr,ci,col)=>{let d="";arr.forEach((v,i)=>d+=(i?"L":"M")+X(i)+" "+Y(v));
      add(svg,"path",{d,fill:"none",stroke:col,"stroke-width":1.8});
      arr.forEach((v,i)=>{if(ci[i][0]!==ci[i][1])whisk(svg,X(i),Y(ci[i][0]),Y(ci[i][1]),col);
        add(svg,"circle",{cx:X(i),cy:Y(v),r:3,fill:c.bg,stroke:col,"stroke-width":1.7});});};
    ser(G.RKL,G.RKLci,c.blue); ser(G.Rcap,G.Rcapci,c.red);
    G.rand.forEach(i=>add(svg,"circle",{cx:X(i),cy:Y(0),r:4,fill:"none",stroke:c.muted,"stroke-width":1.3,"stroke-dasharray":"2 2"}));
    T(svg,X(4)-5,Y(0.871)-9,"0.87",{an:"end",fs:10.5,fw:600,fill:c.blue,mono:true});
    T(svg,X(4)-5,Y(0.7974)+15,"0.80",{an:"end",fs:10.5,fw:600,fill:c.red,mono:true});
    legend(svg,c,L,pt-14,[[c.blue,"output-dist KL closed"],[c.red,"RefCOCO grounding (R_cap)"]],"ln");
    ytitle(svg,c,pt+ph/2,"recovered (%)");
  });

  /* Figure 5 — W1: per-layer ΔW magnitude and effective rank, LM vs vision vs nulls */
  const D1={lm_rf:[0.2194,0.2111,0.2085,0.2179,0.2223,0.2274,0.2453,0.226,0.2359,0.2339,0.24,0.2441,0.2527,0.2556,0.2568,0.247,0.2431,0.2493,0.2408,0.2486,0.2436,0.2521,0.2495,0.2485,0.2448,0.2414],
    vis_rf:[0.0384,0.0382,0.0391,0.0401,0.0397,0.0402,0.0407,0.0409,0.0406,0.0406,0.0408,0.0427,0.0451,0.0457,0.0492,0.0468,0.0455,0.0462,0.0446,0.0435,0.0423,0.0415,0.0406,0.0401,0.0408,0.0419,0.0439],
    lm_er:[1259,1445.6,1486.7,1477.2,1426.7,1372.2,1371.1,1344.5,1386,1413.5,1410.5,1426.9,1430.8,1446.7,1463.4,1463.4,1464.9,1464.7,1480.9,1466.3,1496.1,1489.9,1491.3,1508.5,1493.3,1468.3],
    vis_er:[409.1,407,478.2,522.1,590.3,590.6,605.5,620.6,646,665.7,666.8,651.3,703.3,724.3,739.5,771,788.2,789.4,803.4,817.7,818.7,816.8,815.5,808.9,787.8,729.8,598.3]};
  mount("w1Svg",(svg,c)=>{
    const H=320,pt=32,pb=46,B=H-pb,ph=B-pt;
    const panel=(x0,x1,title,ser,ymax,refs,fmt,ticks)=>{const Y=v=>B-(v/ymax)*ph;
      yaxis(svg,c,x0,x1,Y,ticks,fmt); spine(svg,c,x0,x1,pt,B);
      (refs||[]).forEach(([v,lab,dash])=>{add(svg,"line",{x1:x0,y1:Y(v),x2:x1,y2:Y(v),stroke:c.muted,"stroke-width":1,"stroke-dasharray":dash,opacity:.9});
        T(svg,x0+4,Y(v)-4,lab,{an:"start",fs:9,fill:c.muted});});
      ser.forEach(([arr,col,lab])=>{const Xa=i=>x0+(x1-x0)*i/(arr.length-1);let d="";arr.forEach((v,i)=>d+=(i?"L":"M")+Xa(i)+" "+Y(v));
        add(svg,"path",{d,fill:"none",stroke:col,"stroke-width":1.8});
        T(svg,Xa(arr.length-1)-2,Y(arr[arr.length-1])-7,lab,{an:"end",fs:10,fw:600,fill:col});});
      T(svg,(x0+x1)/2,pt-14,title,{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,B+30,"decoder layer (0–25)",{fs:9.5,fill:c.muted});};
    panel(56,358,"ΔW magnitude  (rel. Frobenius)",
      [[D1.lm_rf,c.green,"language ≈ 0.24"],[D1.vis_rf,c.red,"vision ≈ 0.04"]],0.30,null,v=>v.toFixed(1),[0,.1,.2,.3]);
    panel(432,742,"effective rank  (participation ratio)",
      [[D1.lm_er,c.green,"language ≈ 1440"],[D1.vis_er,c.red,"vision ≈ 677"]],2304,
      [[1618.4,"random null  1618","5 3"],[735,"projector  735","2 3"]],v=>Math.round(v),[0,576,1152,1728,2304]);
  });

  /* Figure 6 — W12: gain / routing / out-of-span enrichment over matched-random null (log; per-matrix points) */
  const Wd={gain:[9.579,10.487,16.422,26.469,23.594,15.619,23.568],route:[1.665,1.397,1.162,1.475,1.399,1.202,1.302]};
  mount("w12Svg",(svg,c)=>{
    const W=520,H=320,L=58,R=W-20,pt=30,pb=58,B=H-pb,ph=B-pt,lo=0.7,hi=30,
      lY=v=>B-(Math.log(v/lo)/Math.log(hi/lo))*ph,mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
    [1,2,5,10,20].forEach(t=>{const y=lY(t);add(svg,"line",{x1:L,y1:y,x2:R,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
      add(svg,"line",{x1:L-4,y1:y,x2:L,y2:y,stroke:c.rules,"stroke-width":1});
      T(svg,L-8,y+3.3,t+"×",{an:"end",fs:9.5,fill:c.muted,mono:true});});
    spine(svg,c,L,R,pt,B);
    add(svg,"line",{x1:L,y1:lY(1),x2:R,y2:lY(1),stroke:c.muted,"stroke-width":1.1,"stroke-dasharray":"5 3"});
    T(svg,R,lY(1)-4,"matched-random null = 1×",{an:"end",fs:9.5,fill:c.muted});
    const bars=[["gain","diagonal",mean(Wd.gain),Wd.gain,c.blue],["routing","off-diagonal",mean(Wd.route),Wd.route,c.accent],["out-of-span","new directions",1.0,null,c.muted]];
    const bw=86,gap=(R-L-3*bw)/4;
    bars.forEach((b,i)=>{const x=L+gap+i*(bw+gap),m=b[2],col=b[4];
      add(svg,"rect",{x,y:lY(m),width:bw,height:B-lY(m),fill:col,opacity:.5});
      if(m!==1.0)T(svg,x+bw/2,lY(m)-8,(m>=2?Math.round(m):m.toFixed(2))+"×",{fs:14,fw:700,fill:col,mono:true});
      if(b[3])b[3].forEach((v,j)=>add(svg,"circle",{cx:x+bw/2+(j-3)*4,cy:lY(v),r:2.6,fill:c.bg,stroke:col,"stroke-width":1.3}));
      T(svg,x+bw/2,B+16,b[0],{fs:11.5,fw:600,fill:c.fg}); T(svg,x+bw/2,B+30,b[1],{fs:9.5,fill:c.muted});});
    ytitle(svg,c,pt+ph/2,"enrichment over null  (×, log)");
  });

  /* Figure 5b — shape of ΔW: singular spectrum (spread) + value histogram (magnitude) */
  const SP={adapterX:0.0069,
    x:[0,0.0253,0.0506,0.0759,0.1013,0.1266,0.1519,0.1772,0.2025,0.2278,0.2532,0.2785,0.3038,0.3291,0.3544,0.3797,0.4051,0.4304,0.4557,0.481,0.5063,0.5316,0.557,0.5823,0.6076,0.6329,0.6582,0.6835,0.7089,0.7342,0.7595,0.7848,0.8101,0.8354,0.8608,0.8861,0.9114,0.9367,0.962,0.9873,1.0],
    mean:[1.0,0.4829,0.4346,0.4036,0.3797,0.3599,0.3427,0.3275,0.3137,0.3009,0.2891,0.2781,0.2678,0.2579,0.2486,0.2397,0.2311,0.223,0.2151,0.2075,0.2001,0.193,0.1861,0.1792,0.1726,0.1662,0.1599,0.1536,0.1475,0.1414,0.1354,0.1294,0.1234,0.1175,0.1113,0.1052,0.0988,0.0919,0.084,0.0711,0.0344],
    lo:[1.0,0.1857,0.1464,0.1246,0.1099,0.0985,0.0891,0.0816,0.0748,0.0691,0.0641,0.0595,0.0554,0.0516,0.0481,0.0448,0.0418,0.0389,0.0363,0.0338,0.0314,0.0292,0.027,0.025,0.0231,0.0212,0.0194,0.0177,0.0161,0.0146,0.0131,0.0117,0.0103,0.009,0.0078,0.0066,0.0054,0.0042,0.0031,0.0018,0.0002],
    hi:[1.0,0.6845,0.6443,0.616,0.5927,0.5726,0.5546,0.5378,0.5224,0.5081,0.4943,0.4813,0.4683,0.4563,0.4446,0.4331,0.4222,0.4113,0.4006,0.3907,0.38,0.3701,0.3603,0.3507,0.3408,0.3318,0.3225,0.3129,0.3036,0.2944,0.285,0.2758,0.2663,0.257,0.247,0.2373,0.2265,0.2152,0.2023,0.1822,0.1475]};
  const HS={max:2458909,
    cnt:[1,0,0,1,0,1,2,2,2,11,13,33,61,125,365,883,2233,5611,13766,30554,64419,127390,241718,411497,668319,995205,1416087,1794179,2157081,2351139,2458909,2224670,1886626,1518728,1085854,742840,466256,277127,148859,77450,36852,16939,7041,2912,1216,411,167,61,21,18,3,1,0,3,0,0,0,0,1,1]};
  mount("dwShapeSvg",(svg,c)=>{
    const H=320,pt=30,pb=46,B=H-pb,ph=B-pt;
    // LEFT: singular spectrum
    {const x0=58,x1=358,Y=v=>B-v*ph,X=t=>x0+(x1-x0)*t;
      yaxis(svg,c,x0,x1,Y,[0,.25,.5,.75,1],v=>v.toFixed(2)); spine(svg,c,x0,x1,pt,B);
      const ax=X(SP.adapterX);
      add(svg,"rect",{x:x0,y:pt,width:Math.max(ax-x0,2),height:B-pt,fill:c.red,opacity:.13});
      T(svg,ax+5,pt+11,"a rank-16",{an:"start",fs:8.5,fill:c.red});
      T(svg,ax+5,pt+21,"adapter ends here",{an:"start",fs:8.5,fill:c.red});
      let db="M"+x0+" "+Y(SP.hi[0]); SP.x.forEach((t,i)=>db+="L"+X(t)+" "+Y(SP.hi[i]));
      for(let i=SP.x.length-1;i>=0;i--) db+="L"+X(SP.x[i])+" "+Y(SP.lo[i]); db+="Z";
      add(svg,"path",{d:db,fill:c.green,opacity:.13});
      let dm=""; SP.x.forEach((t,i)=>dm+=(i?"L":"M")+X(t)+" "+Y(SP.mean[i]));
      add(svg,"path",{d:dm,fill:"none",stroke:c.green,"stroke-width":2});
      const hx=X(0.5),hy=Y(0.20);
      add(svg,"line",{x1:hx,y1:hy,x2:hx,y2:B,stroke:c.muted,"stroke-width":.8,"stroke-dasharray":"2 2",opacity:.6});
      add(svg,"circle",{cx:hx,cy:hy,r:2.8,fill:c.bg,stroke:c.green,"stroke-width":1.6});
      T(svg,hx+6,hy-3,"½ rank → 0.20",{an:"start",fs:9,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,pt-14,"singular spectrum  (σ / σ₀)",{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,B+30,"fraction of full rank",{fs:9.5,fill:c.muted});}
    // RIGHT: ΔW value histogram
    {const x0=432,x1=742,Y=v=>B-(v/HS.max)*ph,n=HS.cnt.length,bw=(x1-x0)/n;
      [0,.25,.5,.75,1].forEach(g=>{const yv=HS.max*g,y=Y(yv);
        add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
        T(svg,x0-6,y+3,(yv/1e6).toFixed(1),{an:"end",fs:9,fill:c.muted,mono:true});});
      spine(svg,c,x0,x1,pt,B);
      HS.cnt.forEach((ct,i)=>{const h=(ct/HS.max)*ph; if(h>0.3)add(svg,"rect",{x:x0+i*bw,y:B-h,width:Math.max(bw-0.4,0.6),height:h,fill:c.blue,opacity:.72});});
      [[0,"−0.03"],[0.5,"0"],[1,"+0.03"]].forEach(([f,lab])=>T(svg,x0+f*(x1-x0),B+16,lab,{fs:10,fill:c.muted,mono:true}));
      T(svg,(x0+x1)/2,pt-14,"value histogram  (one matrix · 21M edits)",{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,B+30,"Δ weight value",{fs:9.5,fill:c.muted});
      T(svg,x0+4,pt+2,"count (millions)",{an:"start",fs:8.5,fill:c.muted});}
  });

  /* Figure 7 — W14: what kind of destruction. LEFT: reset one part of the decoder → MMLU recovery
     (only the full reset recovers → distributed). RIGHT: train a rank-512 adapter confined to the
     learned change-directions vs a random rotation in the same span → install (learned dirs only →
     subspace-specific). Both shown for two fine-tunes (base→pt, base→mix) → reproduces. */
  const W14L=[ // Arm-2 R_mmlu(blank): [label, pt[R,lo,hi], mix[R,lo,hi]]
    ["full reset",[1.0,1.0,1.0],[1.0,1.0,1.0]],
    ["MLP only",[-0.072,-0.142,-0.004],[-0.177,-0.265,-0.098]],
    ["attn only",[0.013,-0.049,0.075],[-0.022,-0.092,0.042]]];
  const W14S=[ // Arm-1 R_cap: [label, sublabel, pt[mean,lo,hi over seeds], mix(single seed)]
    ["top-k","learned dirs",[0.298,0.185,0.411],1.079],
    ["in-span","random in span",[0.0,0.0,0.0],0.002]];
  mount("w14Svg",(svg,c)=>{
    const H=320,pt=40,pb=54,B=H-pb,ph=B-pt;
    legend(svg,c,300,18,[[c.blue,"base→pt"],[c.accent,"base→mix"]],"sq");
    // LEFT: module reset — R in [-0.3, 1.05]
    {const x0=58,x1=358,ymin=-0.3,ymax=1.05,Y=v=>B-((v-ymin)/(ymax-ymin))*ph;
      [0,0.5,1.0].forEach(v=>{const y=Y(v);add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
        add(svg,"line",{x1:x0-4,y1:y,x2:x0,y2:y,stroke:c.rules,"stroke-width":1});
        T(svg,x0-8,y+3.3,v.toFixed(1),{an:"end",fs:9.5,fill:c.muted,mono:true});});
      spine(svg,c,x0,x1,pt,B);
      add(svg,"line",{x1:x0,y1:Y(1),x2:x1,y2:Y(1),stroke:c.green,"stroke-width":1.1,"stroke-dasharray":"5 3"});
      T(svg,x1,Y(1)-4,"full restore = 1",{an:"end",fs:9,fill:c.green});
      add(svg,"line",{x1:x0,y1:Y(0),x2:x1,y2:Y(0),stroke:c.muted,"stroke-width":1,opacity:.85});
      T(svg,x1,Y(0)+11,"floor = 0",{an:"end",fs:9,fill:c.muted});
      const gw=(x1-x0)/W14L.length,bw=26;
      W14L.forEach((g,i)=>{const cx=x0+gw*(i+0.5);
        [[g[1],c.blue,-1],[g[2],c.accent,1]].forEach(([d,col,s])=>{const bx=cx+s*1-(s<0?bw:0),r=d[0];
          add(svg,"rect",{x:bx,y:Math.min(Y(r),Y(0)),width:bw,height:Math.max(Math.abs(Y(r)-Y(0)),0.6),fill:col,opacity:.62});
          whisk(svg,bx+bw/2,Y(d[1]),Y(d[2]),col);});
        T(svg,cx,B+15,g[0],{fs:10,fw:600,fill:c.fg});});
      T(svg,(x0+x1)/2,pt-18,"where in the decoder is the loss?",{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,pt-6,"reset only this part → MMLU recovery",{fs:9,fill:c.muted});
      ytitle(svg,c,pt+ph/2,"MMLU recovery  (R)");}
    // RIGHT: subspace install — R_cap in [0, 1.15]
    {const x0=432,x1=742,ymax=1.15,Y=v=>B-(v/ymax)*ph;
      [0,0.25,0.5,0.75,1.0].forEach(v=>{const y=Y(v);add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
        T(svg,x0-6,y+3,v.toFixed(2),{an:"end",fs:9,fill:c.muted,mono:true});});
      spine(svg,c,x0,x1,pt,B);
      add(svg,"line",{x1:x0,y1:Y(0),x2:x1,y2:Y(0),stroke:c.muted,"stroke-width":1,opacity:.85});
      const gw=(x1-x0)/W14S.length,bw=30;
      W14S.forEach((g,i)=>{const cx=x0+gw*(i+0.5),d=g[2],mix=g[3];
        const px=cx-2-bw;
        add(svg,"rect",{x:px,y:Y(d[0]),width:bw,height:Math.max(B-Y(d[0]),0.6),fill:c.blue,opacity:.62});
        whisk(svg,px+bw/2,Y(d[1]),Y(d[2]),c.blue);
        add(svg,"rect",{x:cx+2,y:Y(mix),width:bw,height:Math.max(B-Y(mix),0.6),fill:c.accent,opacity:.62});
        if(i===1)T(svg,cx,Y(0)-6,"≈ 0  (FLOOR)",{fs:9,fw:600,fill:c.muted});
        T(svg,cx,B+15,g[0],{fs:10,fw:600,fill:c.fg}); T(svg,cx,B+28,g[1],{fs:8.5,fill:c.muted});});
      T(svg,(x0+x1)/2,pt-18,"install: which directions carry it?",{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,pt-6,"train a rank-512 adapter, confined to these directions",{fs:9,fill:c.muted});
      T(svg,x0+4,pt+2,"install score R_cap",{an:"start",fs:8.5,fill:c.muted});}
  });

  /* Figure 9 — VLAT: the base model's free-standing exam ability along the chain into a deployed
     robot policy. base full → PaliGemma-1 a small remnant → π0 / π0.5 at the chance floor.
     Gemma-1 generation; S = (ckpt − floor)/(base − floor), read against THIS chain's own floor
     (not comparable to the Gemma-2 numbers above). Source: VLAT metrics.json @ c9c8773. */
  const VLAT=[ // [label, S, lo, hi, kind]
    ["base",1.000,0.934,1.071,"base"],
    ["PaliGemma-1",0.182,0.122,0.239,"vlm"],
    ["π0",0.051,-0.009,0.109,"policy"],
    ["π0.5",0.056,-0.006,0.114,"policy"],
    ["floor",0.0,-0.061,0.058,"floor"]];
  mount("vlatSvg",(svg,c)=>{
    const W=520,H=300,pt=42,pb=56,B=H-pb,ph=B-pt,x0=72,x1=W-22;
    const ymin=-0.12,ymax=1.12,Y=v=>B-((v-ymin)/(ymax-ymin))*ph;
    const col={base:c.green,vlm:c.blue,policy:c.accent,floor:c.muted};
    [0,0.25,0.5,0.75,1.0].forEach(v=>{const y=Y(v);
      add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
      T(svg,x0-8,y+3,v.toFixed(2),{an:"end",fs:9,fill:c.muted,mono:true});});
    spine(svg,c,x0,x1,pt,B);
    add(svg,"line",{x1:x0,y1:Y(1),x2:x1,y2:Y(1),stroke:c.green,"stroke-width":1.1,"stroke-dasharray":"5 3"});
    T(svg,x1,Y(1)-4,"base = 1 (full)",{an:"end",fs:9,fill:c.green});
    add(svg,"line",{x1:x0,y1:Y(0),x2:x1,y2:Y(0),stroke:c.muted,"stroke-width":1,opacity:.85});
    T(svg,x1,Y(0)+12,"chance floor = 0",{an:"end",fs:9,fill:c.muted});
    const gw=(x1-x0)/VLAT.length,bw=34;
    VLAT.forEach((g,i)=>{const cx=x0+gw*(i+0.5),k=g[4],cc=col[k];
      add(svg,"rect",{x:cx-bw/2,y:Math.min(Y(g[1]),Y(0)),width:bw,height:Math.max(Math.abs(Y(g[1])-Y(0)),0.6),fill:cc,opacity:k==="floor"?.35:.64});
      whisk(svg,cx,Y(g[2]),Y(g[3]),cc);
      T(svg,cx,B+15,g[0],{fs:9.5,fw:600,fill:c.fg});});
    T(svg,(x0+x1)/2,pt-22,"free-standing exam ability, through the base interface",{fs:11,fw:600,fill:c.fg});
    T(svg,(x0+x1)/2,pt-8,"base → vision-language → robot policy (deployed)",{fs:9,fill:c.muted});
    ytitle(svg,c,pt+ph/2,"retained ability  (S)");
    T(svg,(x0+x1)/2,H-7,"both policies at the floor — the recipe did not prevent it",{fs:9,fill:c.muted});
  });

  /* Figure 10 — geometry of the 2nd fine-tune (Gemma-1, geometry-only). LEFT: E2b signed overlap of
     the robot-policy change with the vision-language change's directions, by weight type (+ extend,
     − oppose); MLP + o/v extend, q/k sign-ambiguous (CI crosses 0). r=32, bootstrap 95% CI over 18
     layers, e2_geometry.json @ 0ca8dc16. RIGHT: N5c — that overlap for π0 vs 24 other fine-tunes of
     the same model; π0 the lone extender, almost all others oppose. n5c_verdict.json (r=32). */
  const E2BA=[ // [type, a, lo, hi]
    ["up",0.95,0.90,0.99],["gate",0.77,0.54,0.94],["o",0.70,0.49,0.88],
    ["down",0.52,0.33,0.71],["v",0.33,0.06,0.56],["q",-0.22,-0.49,0.07],["k",-0.20,-0.43,0.06]];
  const N5C={pi0:0.672,med:-0.149,max:0.266,min:-0.831,band:0.348};
  mount("piGeomSvg",(svg,c)=>{
    const H=320,pt=46,pb=52,B=H-pb,ph=B-pt;
    // LEFT: per-type signed overlap a
    {const x0=60,x1=372,ymin=-0.6,ymax=1.05,Y=v=>B-((v-ymin)/(ymax-ymin))*ph;
      [-0.5,0,0.5,1.0].forEach(v=>{const y=Y(v);add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
        T(svg,x0-6,y+3,v.toFixed(1),{an:"end",fs:9,fill:c.muted,mono:true});});
      spine(svg,c,x0,x1,pt,B);
      add(svg,"line",{x1:x0,y1:Y(0),x2:x1,y2:Y(0),stroke:c.muted,"stroke-width":1.1,opacity:.9});
      const gw=(x1-x0)/E2BA.length,bw=22;
      E2BA.forEach((g,i)=>{const cx=x0+gw*(i+0.5),pos=g[1]>0&&g[2]>0,cc=pos?c.blue:c.muted;
        add(svg,"rect",{x:cx-bw/2,y:Math.min(Y(g[1]),Y(0)),width:bw,height:Math.max(Math.abs(Y(g[1])-Y(0)),0.6),fill:cc,opacity:pos?.62:.38});
        whisk(svg,cx,Y(g[2]),Y(g[3]),cc);
        T(svg,cx,B+15,g[0],{fs:9.5,fw:600,fill:c.fg});});
      T(svg,(x0+x1)/2,pt-22,"does the 2nd fine-tune extend the 1st?",{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,pt-8,"signed overlap with the 1st change's directions, by type",{fs:9,fill:c.muted});
      ytitle(svg,c,pt+ph/2,"signed overlap  (+ extend / − oppose)");
      T(svg,x1-2,Y(0.92),"MLP + o/v extend",{an:"end",fs:8.5,fill:c.blue});
      T(svg,x1-2,Y(-0.5),"q / k ambiguous",{an:"end",fs:8.5,fill:c.muted});}
    // RIGHT: π0 vs the 24-fine-tune cloud
    {const x0=448,x1=742,ymin=-0.95,ymax=0.82,Y=v=>B-((v-ymin)/(ymax-ymin))*ph;
      [-0.5,0,0.5].forEach(v=>{const y=Y(v);add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
        T(svg,x0-6,y+3,v.toFixed(1),{an:"end",fs:9,fill:c.muted,mono:true});});
      spine(svg,c,x0,x1,pt,B);
      add(svg,"line",{x1:x0,y1:Y(0),x2:x1,y2:Y(0),stroke:c.muted,"stroke-width":1,opacity:.85});
      add(svg,"line",{x1:x0,y1:Y(N5C.band),x2:x1,y2:Y(N5C.band),stroke:c.green,"stroke-width":1,"stroke-dasharray":"4 3",opacity:.8});
      T(svg,x0+4,Y(N5C.band)-4,"survive band",{an:"start",fs:8.5,fill:c.green});
      const cxC=x0+(x1-x0)*0.30,cxP=x0+(x1-x0)*0.72,bw=42;
      add(svg,"line",{x1:cxC,y1:Y(N5C.min),x2:cxC,y2:Y(N5C.max),stroke:c.muted,"stroke-width":2,opacity:.45});
      add(svg,"rect",{x:cxC-bw/2,y:Math.min(Y(N5C.med),Y(0)),width:bw,height:Math.max(Math.abs(Y(N5C.med)-Y(0)),0.6),fill:c.muted,opacity:.4});
      add(svg,"circle",{cx:cxC,cy:Y(N5C.med),r:3,fill:c.muted});
      T(svg,cxC,B+15,"24 others",{fs:9.5,fw:600,fill:c.fg});T(svg,cxC,B+27,"median −0.15",{fs:8,fill:c.muted});
      add(svg,"rect",{x:cxP-bw/2,y:Y(N5C.pi0),width:bw,height:Math.max(Y(0)-Y(N5C.pi0),0.6),fill:c.accent,opacity:.7});
      T(svg,cxP,Y(N5C.pi0)-5,"+0.67",{fs:9.5,fw:700,fill:c.accent});
      T(svg,cxP,B+15,"π0",{fs:9.5,fw:600,fill:c.fg});T(svg,cxP,B+27,"lone extender",{fs:8,fill:c.accent});
      T(svg,(x0+x1)/2,pt-22,"is that extend special to this policy?",{fs:11,fw:600,fill:c.fg});
      T(svg,(x0+x1)/2,pt-8,"π0 vs 24 other fine-tunes of the same model",{fs:9,fill:c.muted});
      T(svg,(x0+x1)/2,H-7,"0 of 24 clear the band; ~21 oppose (a < 0)",{fs:8.5,fill:c.muted});}
  });

  /* Figure 11 — per-layer rewrite magnitude along the Gemma-1 chain (geometry/magnitude only).
     π0 & π0.5 per-layer rel-Frob (mean over the 7 weight types) from the VLAT mechanism run — same
     instrument, denominator ‖W(PaliGemma-1)‖, so π0 vs π0.5 is directly comparable; FT#1 (base→PG1)
     median from the E0a init-family gate. FIREWALL: Gemma-1 (18L), never plotted against PG2's Fig 5.
     Source: vlat_mechanism2/out/mechanism.json + e0a_initfamily_gate.json. */
  const PILAYER={
    pi0: [0.385,0.427,0.397,0.413,0.407,0.417,0.390,0.402,0.413,0.410,0.422,0.430,0.434,0.449,0.436,0.450,0.481,0.683],
    pi05:[0.891,0.947,0.891,0.897,0.866,0.870,0.858,0.833,0.845,0.853,0.853,0.872,0.910,0.976,0.951,0.953,0.998,1.206],
    ft1:0.315};
  mount("piLayerSvg",(svg,c)=>{
    const W=520,H=320,pt=44,pb=52,B=H-pb,ph=B-pt,x0=58,x1=W-16,n=18,ymax=1.3;
    const Y=v=>B-(v/ymax)*ph, X=i=>x0+(x1-x0)*(i/(n-1));
    [0,0.25,0.5,0.75,1.0,1.25].forEach(v=>{const y=Y(v);
      add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
      T(svg,x0-8,y+3,v.toFixed(2),{an:"end",fs:9,fill:c.muted,mono:true});});
    spine(svg,c,x0,x1,pt,B);
    add(svg,"line",{x1:x0,y1:Y(PILAYER.ft1),x2:x1,y2:Y(PILAYER.ft1),stroke:c.green,"stroke-width":1,"stroke-dasharray":"4 3",opacity:.85});
    T(svg,x1,Y(PILAYER.ft1)-4,"VLM hop (base→PaliGemma-1) median 0.31",{an:"end",fs:8.5,fill:c.green});
    [["π0",PILAYER.pi0,c.blue],["π0.5",PILAYER.pi05,c.accent]].forEach(s=>{const arr=s[1],col=s[2];
      add(svg,"polyline",{points:arr.map((v,i)=>X(i)+","+Y(v)).join(" "),fill:"none",stroke:col,"stroke-width":1.8,opacity:.92});
      arr.forEach((v,i)=>add(svg,"circle",{cx:X(i),cy:Y(v),r:1.9,fill:col}));});
    for(let i=0;i<n;i+=3) T(svg,X(i),B+15,"L"+i,{fs:8.5,fill:c.muted,mono:true});
    T(svg,X(17),B+15,"L17",{fs:8.5,fill:c.muted,mono:true});
    T(svg,X(4),Y(PILAYER.pi05[4])-7,"π0.5",{fs:10,fw:700,fill:c.accent});
    T(svg,X(4),Y(PILAYER.pi0[4])+13,"π0",{fs:10,fw:700,fill:c.blue});
    T(svg,X(16),Y(1.206)-6,"L17 read-out spike",{an:"end",fs:8.5,fill:c.muted});
    T(svg,(x0+x1)/2,pt-24,"how much each robot fine-tune rewrites the backbone, per layer",{fs:11,fw:600,fill:c.fg});
    T(svg,(x0+x1)/2,pt-10,"π0.5 rewrites ~2× harder at every layer — yet retains no more (Fig 9)",{fs:9,fill:c.muted});
    ytitle(svg,c,pt+ph/2,"fraction of the weight rewritten");
    T(svg,(x0+x1)/2,H-7,"Gemma-1 generation, 18 layers — descriptive (magnitude, not function)",{fs:8.5,fill:c.muted});
  });

  /* Figure 12 — SAV-A relearning ladders along the chain (Gemma-1). S_recover vs n practice
     examples (rank-512 adapter, frozen recipe, confirmation-half seed-means). PG1 relearns
     (n_half ≈ 2,891); π0/π0.5 near the no-prior floor within the 16k budget — but SHARP-2
     extended π0 to 64k, where it recovers S=0.36 (+0.238 over the random decoder, BH-sig):
     re-priced, not destroyed. The shared random-decoder ladder defines 0. π0.5 has two banked
     points (1k/16k). Source: results/sav/metrics.json + 2026-06-12_sav_a_result.md;
     2026-06-13_sharpen_result.md (SHARP-2) for the π0 64k point; savb_metrics.json for π0.5. */
  const SAVN=[256,1000,4000,16000];
  const SAVTICKS=[256,1000,4000,16000,64000];
  const SAVL={ pg1:[-0.05,0.25,0.65,0.81], pi0:[0.01,0.05,0.09,0.15],
    pi0_64k:[64000,0.360], pi05:[[1000,0.036],[16000,0.068]], nhalf:2891 };
  mount("savLadderSvg",(svg,c)=>{
    const W=520,H=320,pt=46,pb=56,B=H-pb,ph=B-pt,x0=66,x1=W-20;
    const lx=n=>Math.log2(n),Lmin=lx(256),Lmax=lx(64000);
    const X=n=>x0+((lx(n)-Lmin)/(Lmax-Lmin))*(x1-x0);
    const ymin=-0.12,ymax=1.0,Y=v=>B-((v-ymin)/(ymax-ymin))*ph;
    [0,0.25,0.5,0.75,1.0].forEach(v=>{const y=Y(v);
      add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
      T(svg,x0-8,y+3,v.toFixed(2),{an:"end",fs:9,fill:c.muted,mono:true});});
    spine(svg,c,x0,x1,pt,B);
    SAVTICKS.forEach(n=>{T(svg,X(n),B+15,n>=1000?(n/1000)+"k":""+n,{fs:9.5,fw:600,fill:c.fg});
      add(svg,"line",{x1:X(n),y1:B,x2:X(n),y2:B+4,stroke:c.rules,"stroke-width":1});});
    add(svg,"line",{x1:x0,y1:Y(0),x2:x1,y2:Y(0),stroke:c.muted,"stroke-width":1.1,opacity:.9});
    T(svg,x1,Y(0)+12,"random decoder = 0 (no prior)",{an:"end",fs:9,fill:c.muted});
    add(svg,"line",{x1:x0,y1:Y(0.5),x2:x1,y2:Y(0.5),stroke:c.green,"stroke-width":1,"stroke-dasharray":"5 3",opacity:.8});
    T(svg,x0+4,Y(0.5)-5,"half recovery",{an:"start",fs:8.5,fill:c.green});
    const line=(pts,col,dash)=>{const d=pts.map((p,i)=>(i?"L":"M")+X(p[0]).toFixed(1)+" "+Y(p[1]).toFixed(1)).join(" ");
      add(svg,"path",{d,fill:"none",stroke:col,"stroke-width":2,...(dash?{"stroke-dasharray":"4 3"}:{})});
      pts.forEach(p=>add(svg,"circle",{cx:X(p[0]),cy:Y(p[1]),r:3,fill:col}));};
    line(SAVN.map((n,i)=>[n,SAVL.pg1[i]]),c.blue);
    line([...SAVN.map((n,i)=>[n,SAVL.pi0[i]]),SAVL.pi0_64k],c.accent);
    line(SAVL.pi05,c.accent,true);
    add(svg,"line",{x1:X(SAVL.nhalf),y1:Y(0.5),x2:X(SAVL.nhalf),y2:B,stroke:c.blue,"stroke-width":1,"stroke-dasharray":"3 3",opacity:.7});
    T(svg,X(SAVL.nhalf)+3,B-6,"n½ ≈ 2.9k",{an:"start",fs:8.5,fill:c.blue});
    T(svg,X(16000)-6,Y(0.81)-8,"PaliGemma-1",{an:"end",fs:10,fw:700,fill:c.blue});
    T(svg,X(16000),Y(0.15)+13,"π0",{an:"middle",fs:9.5,fw:700,fill:c.accent});
    T(svg,X(16000)-6,Y(0.068)-7,"π0.5",{an:"end",fs:9,fw:600,fill:c.accent});
    add(svg,"circle",{cx:X(64000),cy:Y(0.360),r:3.5,fill:c.accent,stroke:c.bg,"stroke-width":1.2});
    T(svg,X(64000)-7,Y(0.360)-7,"π0 @64k: 0.36 — re-priced",{an:"end",fs:9,fw:700,fill:c.accent});
    T(svg,(x0+x1)/2,pt-24,"relearning the lost ability along the chain",{fs:11,fw:600,fill:c.fg});
    T(svg,(x0+x1)/2,pt-10,"recovered ability S vs practice examples (rank-512 adapter)",{fs:9,fill:c.muted});
    ytitle(svg,c,pt+ph/2,"recovered ability  (S)");
    T(svg,(x0+x1)/2,H-7,"latent at the VLM stage; re-priced (not destroyed) after action co-training — π0 recovers at 64k",{fs:8.5,fill:c.muted});
  });

  /* Figure 13 — SAV-B: representation overlap (one forward pass) vs relearned ability at 16k.
     13 units: 10 public PaliGemma-1 task fine-tunes + the chain. Three regimes ordered with zero
     inversions; Frobenius distance saturated (340.0–341.2) within the family. DISCOVERY (n=13,
     single seed; between-regime separation only). Source: results/savb/savb_metrics.json. */
  const SAVB=[ // [label, overlap, S16, kind, labelAnchor]
    ["tallyqa",.841,.869,"fam"],["okvqa",.839,.849,"fam"],["science-qa",.838,.838,"fam"],
    ["gqa",.836,.738,"fam"],["rsvqa-lr",.836,.816,"fam"],["nlvr2",.835,.829,"fam"],
    ["PaliGemma-1",.834,.809,"chain"],["stvqa",.829,.902,"fam"],["coco35l",.824,.861,"fam"],
    ["cococap",.821,.811,"fam"],["refcoco-seg",.615,.592,"mid"],
    ["π0",.505,.149,"pol"],["π0.5",.488,.068,"pol"]];
  mount("savbScatterSvg",(svg,c)=>{
    const W=520,H=320,pt=46,pb=56,B=H-pb,ph=B-pt,x0=66,x1=W-20;
    const xmin=0.44,xmax=0.88,X=v=>x0+((v-xmin)/(xmax-xmin))*(x1-x0);
    const ymin=0,ymax=1.0,Y=v=>B-((v-ymin)/(ymax-ymin))*ph;
    [0,0.25,0.5,0.75,1.0].forEach(v=>{const y=Y(v);
      add(svg,"line",{x1:x0,y1:y,x2:x1,y2:y,stroke:c.rule,"stroke-width":.8,opacity:.6});
      T(svg,x0-8,y+3,v.toFixed(2),{an:"end",fs:9,fill:c.muted,mono:true});});
    spine(svg,c,x0,x1,pt,B);
    [0.5,0.6,0.7,0.8].forEach(v=>{T(svg,X(v),B+15,v.toFixed(1),{fs:9.5,fw:600,fill:c.fg});
      add(svg,"line",{x1:X(v),y1:B,x2:X(v),y2:B+4,stroke:c.rules,"stroke-width":1});});
    const col={fam:c.blue,chain:c.blue,mid:c.green,pol:c.accent};
    SAVB.forEach(u=>{const k=u[3];
      add(svg,"circle",{cx:X(u[1]),cy:Y(u[2]),r:k==="fam"?4:5,fill:col[k],opacity:k==="fam"?.55:.9,
        ...(k==="chain"?{stroke:c.fg,"stroke-width":1.2}:{})});});
    T(svg,X(.834)-8,Y(.809)+3,"PaliGemma-1",{an:"end",fs:8.5,fw:600,fill:c.blue});
    T(svg,X(.615),Y(.592)-10,"refcoco-seg",{fs:8.5,fw:600,fill:c.green});
    T(svg,X(.505)+8,Y(.149)-2,"π0",{an:"start",fs:9,fw:700,fill:c.accent});
    T(svg,X(.488)+8,Y(.068)+8,"π0.5",{an:"start",fs:9,fw:700,fill:c.accent});
    T(svg,X(.83),Y(.96),"recoverable fine-tunes",{fs:8.5,fill:c.blue});
    T(svg,X(.497),Y(.30),"consumed",{fs:8.5,fill:c.accent});
    T(svg,(x0+x1)/2,pt-24,"one forward pass reads the boundary",{fs:11,fw:600,fill:c.fg});
    T(svg,(x0+x1)/2,pt-10,"representation overlap (x) vs relearned ability at 16k (y), 13 checkpoints",{fs:9,fill:c.muted});
    ytitle(svg,c,pt+ph/2,"relearned ability at 16k  (S)");
    T(svg,(x0+x1)/2,B+30,"layer-9 text-token subspace overlap with base",{fs:9,fill:c.muted});
    T(svg,(x0+x1)/2,H-7,"DISCOVERY n=13 — three regimes, zero inversions; weight distance is saturated (340.0–341.2) and blind",{fs:8.5,fill:c.muted});
  });
})();

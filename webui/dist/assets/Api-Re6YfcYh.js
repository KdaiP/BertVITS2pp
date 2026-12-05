import{c as j,v as R,b as B,k as O,l as K,r as d,i as V,a as C,j as e,S as U,C as S,F as g,B as $,g as D}from"./index-z7a9CWU4.js";import{L as F,M as H,V as J,c as Y,E as q}from"./controls-CqWkdrPA.js";import{R as W,A as G}from"./AddModel-bkEPXoZZ.js";import"./trash-2-5W2J4JhK.js";import"./refresh-cw-CNLELt9T.js";import"./upload-DBYJM23Y.js";import"./folder-open-C6MaV8bT.js";/**
 * @license lucide-react v0.577.0 - ISC
 *
 * This source code is licensed under the ISC license.
 * See the LICENSE file in the root directory of this source tree.
 */const Q=[["path",{d:"M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0",key:"1nclc0"}],["circle",{cx:"12",cy:"12",r:"3",key:"1v7zrd"}]],X=j("eye",Q);/**
 * @license lucide-react v0.577.0 - ISC
 *
 * This source code is licensed under the ISC license.
 * See the LICENSE file in the root directory of this source tree.
 */const Z=[["path",{d:"M2.586 17.414A2 2 0 0 0 2 18.828V21a1 1 0 0 0 1 1h3a1 1 0 0 0 1-1v-1a1 1 0 0 1 1-1h1a1 1 0 0 0 1-1v-1a1 1 0 0 1 1-1h.172a2 2 0 0 0 1.414-.586l.814-.814a6.5 6.5 0 1 0-4-4z",key:"1s6t7t"}],["circle",{cx:"16.5",cy:"7.5",r:".5",fill:"currentColor",key:"w0ekpg"}]],ee=j("key-round",Z);/**
 * @license lucide-react v0.577.0 - ISC
 *
 * This source code is licensed under the ISC license.
 * See the LICENSE file in the root directory of this source tree.
 */const ae=[["path",{d:"M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z",key:"oel41y"}],["path",{d:"M12 8v4",key:"1got3b"}],["path",{d:"M12 16h.01",key:"1drbdi"}]],se=j("shield-alert",ae),b="你好，世界。";function re(){const l=R(),T=B(),{models:I}=O(),{run:v}=K(),[s,r]=d.useState(null),[p,k]=d.useState(""),[o,u]=d.useState(null),[h,f]=d.useState(null),[_,M]=V("api-sample",b);if(d.useEffect(()=>void C("/api/openai").then(r).catch(()=>{}),[]),!s)return null;const t=a=>v(async()=>{const c=await $("/api/openai",a);r(c),c.api_key&&u(c.api_key)}),P=async a=>{f(a);const c=await v(()=>$("/api/openai",{enabled:a}));c&&r(c),f(null)},i=`${window.location.origin}/v1`,m=o||(s.api_key_set?"<YOUR_API_KEY>":"local"),n=I.find(a=>a.id===s.default_model||a.name===s.default_model),x=(n==null?void 0:n.name)||"tts-1",y=s.default_voice||"alloy",N=a=>D(a).then(()=>T(l("copied"),"ok")),w=s.public&&!s.api_key_set,A=_.trim()?_:b,E=JSON.stringify(A),L=JSON.stringify({model:x,voice:y,input:A,response_format:"wav"}).replaceAll("'","'\\''"),z=[{title:"Base URL",body:i},{title:"SillyTavern",body:`TTS Provider: OpenAI Compatible
Provider Endpoint: ${i}/audio/speech
API Key: ${m}
Model: ${x}
Available Voices: ${y}`},{title:"Open WebUI",body:`Admin → Settings → Audio
Text-to-Speech Engine: OpenAI
API Base URL: ${i}
API Key: ${m}
TTS Model: ${x}
TTS Voice: ${y}`},{title:"Python (openai)",body:`from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="${i}", api_key="${m}")
speech = client.audio.speech.create(
    model="${x}",
    voice="${y}",
    input=${E},
    response_format="wav",
)
Path("speech.wav").write_bytes(speech.content)`},{title:"curl",body:`curl ${i}/audio/speech \\
  -H "Authorization: Bearer ${m}" \\
  -H "Content-Type: application/json" \\
  -d '${L}' \\
  -o speech.wav`}];return e.jsx("div",{className:"page",children:e.jsxs("div",{className:"split",children:[e.jsxs("div",{className:"stack",children:[e.jsxs("div",{className:"card row",children:[e.jsx(U,{checked:h??s.enabled,disabled:h!==null||w&&!s.enabled,onChange:P,label:e.jsx("b",{children:"/v1"})}),h!==null?e.jsxs("span",{className:"chip accent",children:[e.jsx(F,{size:12,className:"spin"})," ",l(h?"enabling":"disabling")]}):e.jsx("span",{className:`chip ${s.enabled?"ok":""}`,children:s.enabled?l("enabled"):l("disabled")}),e.jsx("span",{className:"mono muted ellipsis grow",children:i}),w&&e.jsxs("span",{className:"chip bad",children:[e.jsx(se,{size:12})," ",l("api_key_required_public")]})]}),e.jsx("div",{className:"stack",children:z.map(a=>e.jsxs("div",{className:"card copy-card stack",style:{gap:8},children:[e.jsxs("div",{className:"row",children:[e.jsx("span",{className:"card-title grow",style:{margin:0},children:a.title}),e.jsx("button",{className:"btn sm ghost",onClick:()=>N(a.body),children:e.jsx(S,{size:13})})]}),e.jsx("pre",{children:a.body})]},a.title))})]}),e.jsxs("div",{className:"stack sticky",children:[e.jsxs("div",{className:"card stack",children:[e.jsx(g,{label:l("default_model"),children:e.jsxs("div",{className:"row",style:{gap:6},children:[e.jsx(H,{value:(n==null?void 0:n.id)??s.default_model,onChange:a=>t({default_model:a}),emptyLabel:l("last_loaded_model")}),e.jsx(W,{}),e.jsx(G,{onAdded:a=>t({default_model:a})})]})}),e.jsx(g,{label:`${l("default_voice")} (alloy)`,children:n?e.jsx(J,{modelId:n.id,value:s.default_voice,onChange:a=>t({default_voice:a}),allowRef:!1}):e.jsx("input",{className:"input",value:s.default_voice,onChange:a=>r({...s,default_voice:a.target.value}),onBlur:()=>t({default_voice:s.default_voice})})}),e.jsx(g,{label:l("language"),children:e.jsx(Y,{value:s.language,onChange:a=>t({language:a})})}),s.language==="auto"&&e.jsx(q,{value:s.exclude_languages,onChange:a=>t({exclude_languages:a})})]}),e.jsx("div",{className:"card stack",children:e.jsx(g,{label:l("sample_text"),children:e.jsx("textarea",{className:"textarea",rows:3,placeholder:b,value:_,onChange:a=>M(a.target.value)})})}),e.jsxs("div",{className:"card stack",children:[e.jsxs("div",{className:"card-title",children:[e.jsx(ee,{size:14})," API Key"]}),e.jsxs("div",{className:"row",children:[e.jsx("span",{className:"mono grow ellipsis",children:o||(s.api_key_set?s.api_key_hint:"—")}),s.api_key_set&&!o&&e.jsx("button",{className:"btn ghost icon sm",onClick:()=>v(async()=>u((await C("/api/openai/key")).api_key)),children:e.jsx(X,{size:13})}),o&&e.jsx("button",{className:"btn ghost icon sm",onClick:()=>N(o),children:e.jsx(S,{size:13})})]}),e.jsxs("div",{className:"row",children:[e.jsx("input",{className:"input mono",placeholder:"sk-…",value:p,onChange:a=>k(a.target.value)}),e.jsx("button",{className:"btn",disabled:!p,onClick:()=>t({api_key:p}).then(()=>{u(p),k("")}),children:l("set")})]}),e.jsxs("div",{className:"row",children:[e.jsx("button",{className:"btn sm",onClick:()=>t({generate_key:!0}),children:l("generate")}),s.api_key_set&&e.jsx("button",{className:"btn sm danger",disabled:s.public&&s.enabled,onClick:()=>t({api_key:""}).then(()=>u(null)),children:l("clear")})]})]})]})]})})}export{re as default};

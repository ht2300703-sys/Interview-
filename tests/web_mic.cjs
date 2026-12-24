const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('web/index.html','utf8');
const js=fs.readFileSync('web/app.js','utf8');
async function run(hasSpeech,toggle,corr) {
 const calls=[], nodes={}, noop=()=>{}, dummy=new Proxy({},{get:()=>noop});
 const element=()=>({addEventListener(e,f){this[e]=f},classList:dummy,style:{},files:[],setAttribute:noop,appendChild:noop,getContext:()=>dummy,value:'',checked:false});
 for(const [,tag,id] of html.matchAll(/(<[^>]*\bid="([^"]+)"[^>]*>)/gs))nodes[id]={...element(),checked:/\bchecked\b/.test(tag)};
 if(toggle!==undefined)nodes['handsfree-toggle'].checked=toggle;
 if(corr!==undefined)nodes['post-corr-toggle'].checked=corr;
 let recog;
 class ASR{start(){recog=this;this.onstart()}stop(){}}
 class Recorder{static isTypeSupported(){return true}start(){}stop(){this.ondataavailable({data:new Blob(['sample'])});this.onstop()}}
 const window={matchMedia:()=>({matches:true}),addEventListener:noop,SpeechRecognition:hasSpeech?ASR:null,MediaRecorder:Recorder};
 const ctx={document:{getElementById:id=>nodes[id],createElement:element},window,FormData,Blob,MediaRecorder:Recorder,setTimeout:noop,clearTimeout:noop,setInterval:noop,clearInterval:noop,navigator:{mediaDevices:{getUserMedia:async()=>({getTracks:()=>[]})}},fetch:async (path,opt)=>{
  calls.push([path,opt?.body instanceof FormData ? opt.body.get('use_post_correction'):null]);
  return {ok:true,json:async()=>({session_id:'mock',analysis:{},question_bank_size:125,turn_count:1,interview_progress:{interview_completed:true},speech_metrics:{},latency:{}})}
 }};
 vm.runInNewContext(js,ctx);
 await nodes['start-form'].submit({preventDefault:noop});
 nodes['record-btn'].click();
 await new Promise(setImmediate);
 if(recog)recog.onresult({resultIndex:0,results:[[{transcript:'Xin chào'}]]});
 nodes['record-btn'].click();
 await new Promise(setImmediate);
 assert.equal(recog,undefined);
 assert.equal(nodes['record-btn'].disabled,true);
 assert.equal(nodes['evaluate-btn'].disabled,false);
 assert.deepEqual(calls.at(-1),['/api/session/mock/voice',String(nodes['post-corr-toggle'].checked)]);
 console.log('SpeechRecognition',hasSpeech,'handsfree',nodes['handsfree-toggle'].checked,'post',nodes['post-corr-toggle'].checked,JSON.stringify(calls.at(-1)));
}
(async()=>{await run(true);await run(false);await run(true,true,false);await run(true,true,true);await run(false,true,true)})();

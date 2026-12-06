"""Browser WebRTC answerer, preserving the R1.6 two-process dialogue contract."""
import asyncio, sys
from types import SimpleNamespace
from playwright.async_api import async_playwright
import gateway_r16_peers as original

JS = r"""
async ({token}) => {
  const core = '/janus';
  const pc = new RTCPeerConnection({iceServers: []});
  const state = {session:null,handle:null,pc,dc:null,closed:false,events:[],pending:new Map(),candidates:[],remote:false,error:null,trace:[]};
  window.janusPeer = state;
  const trace = (event,value) => {state.trace.push({event,value});};
  for (const e of ['iceconnectionstatechange','connectionstatechange','icegatheringstatechange','signalingstatechange'])
    pc.addEventListener(e,()=>trace(e,[pc.iceConnectionState,pc.connectionState,pc.iceGatheringState,pc.signalingState,pc.sctp?.state??null]));
  const tx = ()=>crypto.randomUUID();
  const delay = ms=>new Promise(r=>setTimeout(r,ms));
  async function post(path,cmd,fields={}) {
    const t=tx();
    const res=await fetch(core+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({janus:cmd,transaction:t,token,...fields}),signal:AbortSignal.timeout(10000)});
    if(!res.ok)throw Error('HTTP '+res.status);
    const d=await res.json();
    if(d.transaction!==t || d.janus==='error')throw Error('Core '+cmd+' rejected '+(d.error?.code??''));
    return d;
  }
  state.post=post;
  function bind(dc) {
    dc.addEventListener('open',()=>trace('channel-open',dc.label));
    dc.addEventListener('close',()=>trace('channel-close',dc.label));
    dc.addEventListener('message',ev=>{
      const d=JSON.parse(ev.data);
      const f=state.pending.get(d.transaction);
      if(f){state.pending.delete(d.transaction);f(d);}
      else state.events.push(d);
    });
    if(!state.dc || state.dc.readyState==='closed')state.dc=dc;
  }
  pc.addEventListener('datachannel',e=>bind(e.channel));
  async function add(c) {
    if(c.completed)await pc.addIceCandidate(null);
    else if(c.candidate)await pc.addIceCandidate(c);
  }
  async function process(d) {
    if(d.janus==='error')throw Error('poll error '+(d.error?.code??''));
    if(d.plugindata?.data?.error_code)throw Error('plugin error '+d.plugindata.data.error_code);
    if(d.jsep && !state.offer)state.offer=d.jsep;
    if(d.janus==='trickle'){
      if(state.remote)await add(d.candidate);
      else state.candidates.push(d.candidate);
    }
    if(['webrtcup','hangup','detached'].includes(d.janus))trace('gateway-event',d.janus);
  }
  async function until(fn,ms,label){
    const end=performance.now()+ms;
    while(!fn()){
      if(state.error)throw Error(state.error);
      if(performance.now()>end)throw Error(label+' timeout');
      await delay(50);
    }
  }
  state.until=until;
  state.session='/'+(await post('','create')).data.id;
  state.handle=state.session+'/'+(await post(state.session,'attach',{plugin:'janus.plugin.textroom'})).data.id;
  state.poll=(async()=>{
    while(!state.closed){
      const url=core+state.session+'?'+new URLSearchParams({rid:String(Date.now()),maxev:'10',token});
      const r=await fetch(url,{signal:AbortSignal.timeout(40000)});
      if(!r.ok)throw Error('poll HTTP '+r.status);
      const data=await r.json();
      for(const d of (Array.isArray(data)?data:[data]))await process(d);
    }
  })().catch(e=>{if(!state.closed)state.error=String(e);});
  await process(await post(state.handle,'message',{body:{request:'setup'}}));
  await until(()=>state.offer,30000,'SDP offer');
  trace('offer',{type:state.offer.type,candidates:(state.offer.sdp.match(/^a=candidate:/gm)||[]).length,setup:(state.offer.sdp.match(/^a=setup:(\w+)/m)||[])[1]??null});
  await pc.setRemoteDescription(state.offer);
  for(const c of state.candidates)await add(c);
  state.remote=true;
  bind(pc.createDataChannel('JanusDataChannel',{ordered:true}));
  await pc.setLocalDescription(await pc.createAnswer());
  await until(()=>pc.iceGatheringState==='complete',15000,'local ICE gathering');
  trace('answer',{candidates:(pc.localDescription.sdp.match(/^a=candidate:/gm)||[]).length,setup:(pc.localDescription.sdp.match(/^a=setup:(\w+)/m)||[])[1]??null});
  await process(await post(state.handle,'message',{body:{request:'ack'},jsep:{type:'answer',sdp:pc.localDescription.sdp,trickle:false}}));
  await until(()=>state.dc?.readyState==='open',30000,'data channel');
  return true;
}
"""
class BrowserPeer:
    def __init__(self,http,token):
        self.token=token
        self.channel=SimpleNamespace(readyState="connecting")
        self.play=None;self.browser=None;self.page=None
    async def connect(self):
        self.play=await async_playwright().start()
        self.browser=await self.play.chromium.launch(headless=True,args=["--disable-features=WebRtcHideLocalIpsWithMdns"])
        self.page=await self.browser.new_page()
        await self.page.goto("http://127.0.0.1:8088/janus/info")
        try:
            await self.page.evaluate(JS,{"token":self.token})
            self.channel.readyState="open"
        except Exception:
            await self.diagnostics()
            raise
    async def diagnostics(self):
        if self.page:
            try:
                result=await self.page.evaluate("""() => {const s=window.janusPeer;return s?{trace:s.trace,ice:s.pc.iceConnectionState,connection:s.pc.connectionState,sctp:s.pc.sctp?.state??null}:null;}""")
                print("R161_WEBRTC_STATE "+original.canon(result),flush=True)
            except Exception:
                print("R161_WEBRTC_STATE unavailable",flush=True)
    async def command(self,kind,**fields):
        return await self.page.evaluate("""async ({kind,fields,room})=>{
          const s=window.janusPeer,t=crypto.randomUUID();
          return await new Promise((resolve,reject)=>{
            const timer=setTimeout(()=>{s.pending.delete(t);reject(Error('TextRoom command timeout'));},15000);
            s.pending.set(t,d=>{clearTimeout(timer);resolve(d);});
            s.dc.send(JSON.stringify({textroom:kind,transaction:t,room,...fields}));
          });
        }""",{"kind":kind,"fields":fields,"room":original.ROOM})
    async def join(self,name,pin):
        return await self.command("join",username=name,pin=pin,history=False)
    async def send(self,to,packet):
        d=await self.command("message",to=to,text=original.canon(packet),ack=True)
        assert d.get("textroom")=="success" and "error_code" not in d
        assert d.get("sent",{}).get(to,True) is True
    async def receive(self,sender):
        d=await self.page.evaluate("""async () => {
          const s=window.janusPeer;
          await s.until(()=>s.events.some(e=>e.textroom==='message'),100000,'message');
          const i=s.events.findIndex(e=>e.textroom==='message');
          return s.events.splice(i,1)[0];
        }""")
        assert d.get("from")==sender and d.get("whisper") is True and d.get("room")==original.ROOM
        import json
        return json.loads(d["text"])
    async def close(self):
        try:
            if self.page:
                await self.diagnostics()
                await self.page.evaluate("""async () => {
                  const s=window.janusPeer;if(!s)return;
                  s.closed=true;s.pc.close();
                  if(s.session){const d=await s.post(s.session,'destroy');if(d.janus!=='success')throw Error('destroy failed');}
                }""")
        finally:
            if self.browser:await self.browser.close()
            if self.play:await self.play.stop()
if __name__=="__main__":
    original.Peer=BrowserPeer
    asyncio.run(asyncio.wait_for(original.run(sys.argv[1]),300))

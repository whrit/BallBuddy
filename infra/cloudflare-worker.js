import { DurableObject } from "cloudflare:workers";
export class Trainer extends DurableObject {
  starting;
  async start() {
    const c=this.ctx.container;
    if (!c.running) {
      const env={};
      for(const k of ["CF_ACCOUNT_ID","CF_D1_DATABASE_ID","CF_D1_TOKEN","R2_BUCKET","R2_ACCESS_KEY_ID","R2_SECRET_ACCESS_KEY","R2_PREFIX"]){
        if(!this.env[k]) throw new Error("Missing training configuration: "+k);
        env[k]=this.env[k];
      }
      c.start({image:c.images.base,instance:"standard-4",enableInternet:true,env});
    }
    await c.setInactivityTimeout(2*60*60*1000);
    const port=c.getTcpPort(8080);
    for(let i=0;i<100;i++){
      try{const r=await port.fetch("http://container/health",{signal:AbortSignal.timeout(1000)});await r.body?.cancel();if(r.ok)return;}
      catch{}
      await scheduler.wait(200);
    }
    throw new Error("Trainer not ready");
  }
  async fetch(request){
    this.starting??=this.start().finally(()=>{this.starting=undefined;});
    await this.starting;
    return this.ctx.container.getTcpPort(8080).fetch("http://container/run",{method:"POST"});
  }
}
export default {
  async fetch(request,env){
    if(request.method!=="POST"||new URL(request.url).pathname!=="/run")return new Response("Not found",{status:404});
    if(!env.TRAINER_TOKEN||request.headers.get("Authorization")!=="Bearer "+env.TRAINER_TOKEN)return new Response("Unauthorized",{status:401});
    return env.TRAINER.get(env.TRAINER.idFromName("cpu")).fetch(new Request("https://trainer/run",{method:"POST"}));
  }
};

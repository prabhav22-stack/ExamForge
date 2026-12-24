import { chromium } from "playwright-core";
import { AxeBuilder } from "@axe-core/playwright";

const browser=await chromium.launch({channel:process.env.CHROME_CHANNEL||"msedge"});
try{
  for(const width of [390,1440]){
    const context=await browser.newContext({viewport:{width,height:900}});
    const page=await context.newPage();
    for(const path of ["/","/plan","/revision"]){
      await page.goto("http://127.0.0.1:3181"+path);
      await page.locator(path==="/plan"?".atlas-phase":path==="/"?".agenda":"h1").first().waitFor();
      const {violations}=await new AxeBuilder({page}).analyze();
      console.log(width,path,violations.map(v=>[v.id,v.impact,v.nodes.length,v.nodes.map(n=>n.target.join(" ")).slice(0,22)]));
      if(violations.some(v=>v.impact==="critical"||v.impact==="serious"))process.exitCode=1;
    }
    await context.close();
  }
}finally{await browser.close()}

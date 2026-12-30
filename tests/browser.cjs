const {chromium}=require('playwright-core')
const {pathToFileURL}=require('node:url')
const assert=require('node:assert/strict')
const fs=require('node:fs')
async function run(){
 const browser=await chromium.launch({channel:'msedge'})
 try {
 const page=await browser.newPage({viewport:{width:1440,height:1160}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto(pathToFileURL('demo/index.html').href)
 assert.equal(await page.locator('#plot polyline').count(),4)
 fs.mkdirSync('docs',{recursive:true})
 await page.screenshot({path:'docs/dashboard.png',fullPage:true})
 for(const scenario of ['business','continuous']){
 await page.selectOption('#scenario',scenario)
 for(const fold of [0,1,2,3,4]){
 await page.locator('#folds button').nth(fold).click()
 assert.equal(await page.locator('.tile b').first().innerText(),fold?'100':'400')
 assert.equal(await page.locator('#plot polyline').first().evaluate(node=>node.points.length),fold?100:400)
 await page.locator('#plot').hover()
 assert.match(await page.locator('#detail').innerText(),/LSTM/)
 }}
 await page.setViewportSize({width:390,height:844})
 await page.waitForTimeout(200)
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390)
 assert.deepEqual(errors,[])
 console.log('Edge passed: 10 views, cursor, narrow viewport')
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})

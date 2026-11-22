"""Self-contained HTML 360 viewer: drag to look around, wheel to zoom."""
from __future__ import annotations

import functools
import http.server
import socketserver
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>360 viewer</title>
<style>
html,body{margin:0;height:100%;background:#000;overflow:hidden}
#c{width:100%;height:100%;display:block;cursor:grab}
#tip{position:fixed;left:12px;top:10px;color:#fff;font:13px system-ui;opacity:.85;
     background:rgba(0,0,0,.45);padding:6px 10px;border-radius:8px}
#go{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;
    color:#fff;font:16px system-ui;background:rgba(0,0,0,.6);border:0;cursor:pointer}
</style></head>
<body>
<canvas id="c"></canvas>
<div id="tip">drag = look around &middot; wheel = zoom &middot; R = reset</div>
<button id="go">click to play (audio on)</button>
<script>
const V = "__VIDEO__";
const cv = document.getElementById('c');
const gl = cv.getContext('webgl');
const vs = `attribute vec2 p;varying vec2 vUv;void main(){vUv=p*.5+.5;gl_Position=vec4(p,0.,1.);}`;
const fs = `precision highp float;varying vec2 vUv;uniform sampler2D T;
uniform float Y,P,F;uniform vec2 R;
void main(){
 vec2 n=vUv*2.-1.;
 vec3 d=normalize(vec3(n.x*tan(F*.5),n.y*tan(F*.5)*R.y/R.x,-1.));
 float cy=cos(Y),sy=sin(Y),cp=cos(P),sp=sin(P);
 vec3 q=vec3(d.x*cy+d.z*sy,d.y*cp-d.z*sp,-d.x*sy+d.z*cy+d.y*sp);
 float lat=asin(clamp(q.y,-1.,1.));
 float lon=atan(q.x,-q.z);
 gl_FragColor=texture2D(T,vec2(.5+lon/6.2831853,.5-lat/3.14159265));
}`;
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}
const pr=gl.createProgram();
gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));
gl.linkProgram(pr);gl.useProgram(pr);
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
const loc=gl.getAttribLocation(pr,'p');gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
const v=document.createElement('video');v.src=V;v.loop=true;v.crossOrigin='anonymous';
v.playsInline=true;v.preload='auto';
const uY=gl.getUniformLocation(pr,'Y'),uP=gl.getUniformLocation(pr,'P'),
      uF=gl.getUniformLocation(pr,'F'),uR=gl.getUniformLocation(pr,'R'),uT=gl.getUniformLocation(pr,'T');
let yaw=0,pitch=0,fov=90*Math.PI/180;
function resize(){const d=devicePixelRatio||1;
 cv.width=innerWidth*d;cv.height=innerHeight*d;gl.viewport(0,0,cv.width,cv.height);}
addEventListener('resize',resize);resize();
let drag=null;
cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',e=>{if(!drag)return;
 yaw+=(e.clientX-drag.x)/cv.width*fov; pitch+=(e.clientY-drag.y)/cv.height*fov;
 pitch=Math.max(-1.55,Math.min(1.55,pitch)); drag={x:e.clientX,y:e.clientY};});
cv.addEventListener('pointerup',()=>drag=null);
addEventListener('wheel',e=>{fov*=e.deltaY>0?1.1:0.9;fov=Math.max(.35,Math.min(2.6,fov));},{passive:true});
addEventListener('keydown',e=>{if(e.key==='r'||e.key==='R'){yaw=0;pitch=0;fov=90*Math.PI/180;}});
const go=document.getElementById('go');
go.onclick=()=>{v.muted=false;v.play();go.remove();};
function frame(){
 if(v.readyState>=2){gl.bindTexture(gl.TEXTURE_2D,tex);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,v);}
 gl.uniform1f(uY,yaw);gl.uniform1f(uP,pitch);gl.uniform1f(uF,fov);
 gl.uniform2f(uR,cv.width,cv.height);gl.uniform1i(uT,0);
 gl.drawArrays(gl.TRIANGLE_STRIP,0,4);requestAnimationFrame(frame);}
frame();
</script></body></html>
"""


def write_viewer(video: Path, out: Path | None = None) -> Path:
    out = out or video.parent / "viewer.html"
    out.write_text(TEMPLATE.replace("__VIDEO__", video.name))
    return out


def serve(directory: Path, port: int = 8123):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                directory=str(directory))
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("", port), handler) as httpd:
        print(f"serving {directory} at http://localhost:{port}/viewer.html  (Ctrl-C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass

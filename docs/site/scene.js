/* 600 recorded runs, one small Go1 each, drawn at low resolution and dithered. Scroll is the only clock. */
(function () {
  "use strict";
  var D = window.FC, T = window.THREE, $ = function (s) { return document.querySelector(s); };
  var hot = 0; for (var q = 0; q < D.n; q++) if (D.fell[q] !== null && D.bin4[q] === 3) hot++;
  var V = {falls: D.falls, n: D.n, rate: (100 * D.falls / D.n).toFixed(1), lo: (100 * D.lo).toFixed(1), hi: (100 * D.hi).toFixed(1), hot: hot, mujoco: D.mujoco};
  document.querySelectorAll("[data-v]").forEach(function (e) { e.textContent = V[e.dataset.v]; });
  $("#copy").addEventListener("click", function () {
    var b = this, say = function (t) { b.textContent = t; setTimeout(function () { b.textContent = "Copy the commands"; }, 1600); };
    try { navigator.clipboard.writeText($("#cmd").textContent).then(function () { say("Copied"); }, pick); } catch (e) { pick(); }
    function pick() { getSelection().selectAllChildren($("#cmd")); say("Selected, now press copy"); }
  });
  var calm = matchMedia("(prefers-reduced-motion: reduce)").matches, canvas = $("#stage"), gl;
  try { gl = new T.WebGLRenderer({canvas: canvas, antialias: false}); } catch (e) { return; }
  gl.outputEncoding = T.LinearEncoding; gl.setPixelRatio(1);

  var scene = new T.Scene(), cam = new T.PerspectiveCamera(40, 1, .05, 160);
  var W = new T.Group(); W.rotation.x = -Math.PI / 2; scene.add(W);
  scene.add(new T.HemisphereLight(0xb9b4ff, 0x3a1830, .62));
  var sun = new T.DirectionalLight(0xffb070, 1.25); sun.position.set(6, 2.2, -1.5); scene.add(sun);
  var fill = new T.DirectionalLight(0x8f9dff, .45); fill.position.set(-4, 5, 5); scene.add(fill);
  scene.fog = new T.Fog(0x35183a, 20, 90);

  /* sky: the logo's colours, ink to teal to orange to cream at the horizon */
  var sky = new T.Mesh(new T.SphereGeometry(120, 32, 24), new T.ShaderMaterial({side: T.BackSide, depthWrite: false,
    vertexShader: "varying vec3 d;void main(){d=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
    fragmentShader: "varying vec3 d;float n(vec2 p){return sin(p.x*3.1+sin(p.y*7.)*1.3)*.5+sin(p.x*7.7-p.y*11.+2.)*.3+sin(p.x*1.3+p.y*23.)*.2;}void main(){vec3 v=normalize(d);float h=v.y+.0;" +
      "float s=max(0.,dot(normalize(v.xz),normalize(vec2(1.,-.25))));float e=h*(2.6-1.5*s)+n(vec2(atan(v.z,v.x)*3.,h*4.))*.05*smoothstep(0.,.2,h);" +
      "vec3 c=mix(vec3(1.,.86,.62),vec3(1.,.48,.08),smoothstep(-.02,.13,e));c=mix(c,vec3(.62,.12,.16),smoothstep(.10,.34,e));c=mix(c,vec3(.12,.24,.44),smoothstep(.28,.62,e));c=mix(c,vec3(.043,.027,.078),smoothstep(.5,1.15,e));" +
      "if(h<0.)c=vec3(.30,.115,.20);gl_FragColor=vec4(c,1.);}"}));
  scene.add(sky);
  var ground = new T.Mesh(new T.PlaneGeometry(240, 240), new T.ShaderMaterial({
    vertexShader: "varying vec3 w;varying float z;void main(){vec4 p=modelMatrix*vec4(position,1.);w=p.xyz;vec4 q=viewMatrix*p;z=-q.z;gl_Position=projectionMatrix*q;}",
    fragmentShader: "varying vec3 w;varying float z;void main(){float f=smoothstep(16.,90.,z);float g=smoothstep(4.,-9.,length(w.xz)-14.);vec3 c=mix(vec3(.10,.063,.17),vec3(.19,.115,.27),g);gl_FragColor=vec4(mix(c,vec3(.30,.115,.20),f),1.);}"}));
  W.add(ground);

  /* data */
  var raw = Uint8Array.from(atob(D.bin), function (c) { return c.charCodeAt(0); }).buffer, N = D.n, ST = D.steps, P = new Int16Array(raw, 0, N * ST * 19), QK = 4 / 32767;
  var geos = D.meshes.map(function (m) {
    var g = new T.BufferGeometry(); g.setAttribute("position", new T.BufferAttribute(new Float32Array(raw, m.at, m.nv * 3), 3));
    g.setAttribute("normal", new T.BufferAttribute(new Float32Array(raw, m.at + m.nv * 12, m.nv * 3), 3)); g.setIndex(new T.BufferAttribute(new Uint16Array(raw, m.at + m.nv * 24, m.nf * 3), 1)); return g;
  });
  var mat = new T.MeshLambertMaterial({color: 0xffffff}), UP = new T.Color(0x8d87a8), UP2 = new T.Color(0x5f5980), OR = new T.Color(0xff6a0a), col = new T.Color();
  var parts = D.parts.map(function (p) {
    var im = new T.InstancedMesh(geos[p.mesh], mat, N); im.frustumCulled = false; im.instanceMatrix.setUsage(T.DynamicDrawUsage);
    for (var i = 0; i < N; i++) im.setColorAt(i, UP); W.add(im);
    return {im: im, body: p.body, m: new T.Matrix4().compose(new T.Vector3().fromArray(p.pos), new T.Quaternion(p.quat[1], p.quat[2], p.quat[3], p.quat[0]), new T.Vector3(1, 1, 1)), trunk: p.body === 0};
  });
  var blob = new T.InstancedMesh(new T.CircleGeometry(1, 14), new T.MeshBasicMaterial({color: 0x07040e, transparent: true, opacity: .55, depthWrite: false}), N); blob.frustumCulled = false; W.add(blob);

  /* where each robot stands: a field in run order, then four blocks by push, falls in front */
  var CO = 30, GAP = 1.15, home = [], sorted = [], byBin = [[], [], [], []], BLOCK = 8.4;
  for (var i = 0; i < N; i++) { var c = i % CO, r = Math.floor(i / CO); home.push([(r - (N / CO - 1) / 2) * GAP, -(c - (CO - 1) / 2) * GAP]); byBin[D.bin4[i]].push(i); }
  byBin.forEach(function (b) { b.sort(function (x, y) { return (D.fell[x] === null) - (D.fell[y] === null) || D.push[y] - D.push[x]; }); });
  function blocks(across) {                                      // narrow blocks on a phone, so all four fit
    BLOCK = across * .92 + 1.04;
    byBin.forEach(function (b, k) { b.forEach(function (id, j) { sorted[id] = [-5.4 + Math.floor(j / across) * .98, (1.5 - k) * BLOCK + ((across - 1) / 2 - j % across) * .92]; }); });
  }
  var box = $("#labels"), tags = byBin.map(function (b, k) {
    var e = document.createElement("div"), f = b.filter(function (x) { return D.fell[x] !== null; }).length; e.className = k === 3 ? "hot" : "";
    e.innerHTML = "<b>" + f + " of " + b.length + "</b>" + k * 5 + " to " + (k * 5 + 5) + " N·s"; box.appendChild(e); return e;
  });

  /* pose every robot at its own clock, t seconds after its window opens */
  var link = D.link.map(function (l) { return {p: l.pos, x: l.axis[0] !== 0}; }), B = []; for (i = 0; i < 13; i++) B.push(new T.Matrix4());
  var L = new T.Matrix4(), M = new T.Matrix4(), v = new Float32Array(19), pv = new T.Vector3(), qv = new T.Quaternion(), one = new T.Vector3(1, 1, 1), span = (ST - 1) * D.dt;
  function hinge(p, a, alongX) { var c = Math.cos(a), s = Math.sin(a); return alongX ? L.set(1, 0, 0, p[0], 0, c, -s, p[1], 0, s, c, p[2], 0, 0, 0, 1) : L.set(c, 0, s, p[0], 0, 1, 0, p[1], -s, 0, c, p[2], 0, 0, 0, 1); }
  function poseAll(clock, sort, down) {
    var fell = 0;
    for (var i = 0; i < N; i++) {
      var lag = (home[i][1] + CO * GAP / 2) * .022, t = Math.max(0, Math.min(span - .001, clock - lag)), x = t / D.dt, k = Math.floor(x), u = x - k, o = (i * ST + k) * 19;
      for (var j = 0; j < 19; j++) v[j] = (P[o + j] + (P[o + 19 + j] - P[o + j]) * u) * QK;
      var s = sort <= 0 ? 0 : sort >= 1 ? 1 : ss(0, 1, sort * 1.5 - (i % 97) / 97 * .5), hx = home[i][0] + (sorted[i][0] - home[i][0]) * s, hy = home[i][1] + (sorted[i][1] - home[i][1]) * s, hop = Math.sin(s * Math.PI) * .7;
      qv.set(v[4], v[5], v[6], v[3]).normalize(); B[0].compose(pv.set(hx + v[0] * (1 - s * .7), hy + v[1] * (1 - s * .7), v[2] + hop), qv, one);
      for (j = 0; j < 12; j++) B[j + 1].multiplyMatrices(B[j % 3 ? j : 0], hinge(link[j].p, v[7 + j], link[j].x));
      var gone = D.fell[i] !== null && t >= D.fell[i]; if (gone) fell++;
      for (j = 0; j < parts.length; j++) { var p = parts[j]; M.multiplyMatrices(B[p.body], p.m); M.toArray(p.im.instanceMatrix.array, i * 16); }
      if (state[i] !== (gone ? 2 : down)) { state[i] = gone ? 2 : down; for (j = 0; j < parts.length; j++) parts[j].im.setColorAt(i, gone ? OR : down ? col.copy(parts[j].trunk ? UP : UP2).multiplyScalar(.8) : parts[j].trunk ? UP : UP2); paint = true; }
      M.makeScale(.3, .2, 1).setPosition(pv.x, pv.y, .004); M.toArray(blob.instanceMatrix.array, i * 16);
    }
    parts.forEach(function (p) { p.im.instanceMatrix.needsUpdate = true; if (paint) p.im.instanceColor.needsUpdate = true; }); blob.instanceMatrix.needsUpdate = true; paint = false;
    return fell;
  }
  var state = new Int8Array(N).fill(-1), paint = true;

  /* low-resolution target, then ordered dithering */
  var rt = new T.WebGLRenderTarget(8, 8, {minFilter: T.LinearFilter, magFilter: T.NearestFilter}), post = new T.Scene(), pc = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  post.add(new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({uniforms: {t: {value: rt.texture}, r: {value: new T.Vector2()}}, depthTest: false,
    vertexShader: "void main(){gl_Position=vec4(position.xy,0.,1.);}",
    fragmentShader: "uniform sampler2D t;uniform vec2 r;float b2(vec2 a){a=floor(a);return fract(a.x/2.+a.y*a.y*.75);}float b4(vec2 a){return b2(.5*a)*.25+b2(a);}float b8(vec2 a){return b4(.5*a)*.25+b2(a);}" +
      "void main(){vec3 c=texture2D(t,gl_FragCoord.xy/r).rgb;float d=b8(gl_FragCoord.xy)-.5;c=floor(c*7.+d+.5)/7.;gl_FragColor=vec4(max(c,vec3(.043,.027,.078)),1.);}"})));

  var up = function (x, y, z) { return new T.Vector3(x, z, -y); };
  /* camera: MuJoCo frame, x is away from the reader */
  var SHOT = {hero: {p: [-12.35, .62, .42], t: [-8, -1.1, 1.15], f: 46}, crowd: {p: [-20, 0, 4.2], t: [-2, 0, 1.9], f: 46}, push: {p: [-17, 7, 4.2], t: [-2, 1.2, 1.5], f: 44},
    result: {p: [-24, 0, 17], t: [1.4, 0, 0], f: 42}, sort: {p: [-22, 0, 14], t: [2.6, 0, 0], f: 46}};
  var secs = [].map.call(document.querySelectorAll("[data-scene]"), function (e) { return {e: e, n: e.dataset.scene}; }), vw, vh, phone, key = "", y = scrollY, dirty = true, last = 0;
  var Z = {hero: 1, crowd: 1.5, push: 1.5, result: 1.5, sort: 1.95};
  function ss(a, b, x) { x = Math.max(0, Math.min(1, (x - a) / (b - a))); return x * x * (3 - 2 * x); }
  function mix(a, b, u) { return a + (b - a) * u; }
  function size() {
    vw = innerWidth; vh = canvas.clientHeight; phone = vw <= 760; var px = phone ? 2 : vw > 1700 ? 3 : 2.5, w = Math.round(vw / px), h = Math.round(vh / px);
    gl.setSize(w, h, false); rt.setSize(w, h); post.children[0].material.uniforms.r.value.set(w, h); cam.aspect = vw / vh; blocks(cam.aspect < .9 ? 4 : 8); key = "";
    secs.forEach(function (s) { s.top = s.e.offsetTop; s.pin = s.e.offsetHeight - innerHeight; }); dirty = true;
  }
  var A = new T.Vector3();
  function frame(now) {
    requestAnimationFrame(frame); var dt = Math.min(.05, (now - last) / 1000); last = now; if (document.hidden) return;
    var goal = scrollY, py = y; y = calm ? goal : y + (goal - y) * (1 - Math.exp(-dt * 10)); if (Math.abs(goal - y) < .3) y = goal;
    var endTop = $("#run").offsetTop; if ((py === y && !dirty) || (y > endTop && !dirty)) return; dirty = false;
    var i = 0; while (i < secs.length - 1 && y >= secs[i + 1].top) i++;
    var s = secs[i], p = Math.max(0, Math.min(1, (y - s.top) / s.pin)), u = i < secs.length - 1 ? ss(0, 1, (y - s.top - s.pin) / (secs[i + 1].top - s.top - s.pin)) : 0;
    function prog(n) { return s.n === n ? p : secs.findIndex(function (q) { return q.n === n; }) > i ? 0 : 1; }
    var pp = prog("push"), clock = pp < .8 ? pp / .8 * 1.9 : mix(1.9, span + .8, (pp - .8) / .2), sort = ss(.08, .62, prog("sort")), down = prog("push") >= 1 ? 1 : 0, k2 = clock.toFixed(4) + "|" + sort.toFixed(4) + down;
    if (k2 !== key) { key = k2; $("#count").textContent = poseAll(clock, sort, down); }
    var a = SHOT[s.n], b = u > 0 ? SHOT[secs[i + 1].n] : a, f = phone ? 1.0 : 1, zoom = phone ? Z[s.n] : 1, zb = phone && i + 1 < secs.length ? Z[secs[i + 1].n] : 1;
    var wide = function (n, z) { return n !== "sort" ? z : cam.aspect < .9 ? Math.max(1.2, 1 / cam.aspect) : Math.max(1, 1.85 / cam.aspect); };  // all four blocks in view
    zoom = wide(s.n, zoom); if (i + 1 < secs.length) zb = wide(secs[i + 1].n, zb);
    var t = up.apply(null, a.t).lerp(up.apply(null, b.t), u); A.copy(up.apply(null, a.p)).lerp(up.apply(null, b.p), u);
    if (s.n === "push") A.x += p * (1 - u) * 1.6; if (s.n === "hero") A.y += p * (1 - u) * .15;
    A.sub(t).multiplyScalar(mix(zoom, zb, u)).add(t);
    cam.position.copy(A); cam.fov = mix(a.f, b.f, u) * f; cam.lookAt(t); cam.updateProjectionMatrix(); cam.updateMatrixWorld(); sky.position.copy(A);
    var la = s.n === "sort" ? ss(.62, .74, p) : 0;
    tags.forEach(function (e, k) { e.style.opacity = la; if (!la) return; pv.copy(up(-7.0, (1.5 - k) * BLOCK, 0)).project(cam); var half = e.offsetWidth / 2 + 4; e.style.transform = "translate(" + Math.max(half, Math.min(vw - half, (pv.x + 1) / 2 * vw)) + "px," + (1 - pv.y) / 2 * vh + "px) translate(-50%,0)"; });
    gl.setRenderTarget(rt); gl.render(scene, cam); gl.setRenderTarget(null); gl.render(post, pc);
  }
  addEventListener("resize", size); addEventListener("load", size); if (document.fonts && document.fonts.ready) document.fonts.ready.then(size);
  document.addEventListener("visibilitychange", function () { dirty = true; });
  size(); requestAnimationFrame(frame);
})();

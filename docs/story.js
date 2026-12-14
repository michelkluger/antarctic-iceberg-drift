(function(){
'use strict';
var NS = 'http://www.w3.org/2000/svg', $ = function(id){ return document.getElementById(id); };
var still = /still/.test(location.search); if (still) document.documentElement.classList.add('still');
function el(tag, a, parent){ var e = document.createElementNS(NS, tag); for (var k in a) e.setAttribute(k, a[k]); if (parent) parent.appendChild(e); return e; }
function label(g, x, y, text, size, z, fill, anchor, weight){ var t = el('text', {x: x, y: y, 'font-size': (size / z).toFixed(2), fill: fill || '#EEF3F7', 'text-anchor': anchor || 'start', 'font-family': 'Inter, Arial, sans-serif', 'font-weight': weight || 600, 'paint-order': 'stroke', stroke: '#0B1B2E', 'stroke-width': (6 / z).toFixed(2), 'stroke-linejoin': 'round'}, g); t.textContent = text; return t; }
var rnd = (function(s){ return function(){ s = (s * 16807) % 2147483647; return s / 2147483647; }; })(42);
function gauss(){ return Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd()); }
var NSS = 'non-scaling-stroke';

/* ---------- the map ---------- */
[-60, -70, -80].forEach(function(lat){ var r = 12430 * Math.tan(Math.PI / 4 + lat * Math.PI / 360) * D.S; el('circle', {cx: D.CX, cy: D.CY, r: r.toFixed(0), fill: 'none', stroke: '#ffffff14', 'stroke-width': 1, 'vector-effect': NSS}, $('rings')); });
var RMAX = 12430 * Math.tan(Math.PI / 4 - 52 * Math.PI / 360) * D.S;
D.coast.filter(function(d){ var n = d.match(/-?\d+(\.\d+)?/g) || []; for (var i = 0; i + 1 < n.length; i += 2) if (Math.hypot(n[i] - D.CX, n[i + 1] - D.CY) > RMAX) return false; return true; }).forEach(function(d){ el('path', {d: d, fill: '#2A4560', stroke: '#3B5A78', 'stroke-width': 1, 'vector-effect': NSS}, $('coast')); });
el('path', {d: D.tracks, fill: 'none', stroke: '#7FD3F0', 'stroke-width': 1.3, 'vector-effect': NSS, 'stroke-linejoin': 'round', pathLength: 1, 'class': 'draw', opacity: .85}, $('L-tracks'));
el('path', {d: D.tracks9299, fill: 'none', stroke: '#F4A261', 'stroke-width': 2, 'vector-effect': NSS, 'stroke-linejoin': 'round'}, $('L-t9299'));
el('path', {d: D.seaice, fill: 'none', stroke: '#C9B6F2', 'stroke-width': 1, 'vector-effect': NSS, opacity: .8}, $('L-seaice'));
el('path', {d: D.noaa, fill: 'none', stroke: '#F4A261', 'stroke-width': .9, 'vector-effect': NSS, opacity: .65}, $('L-noaa'));
D.field.forEach(function(r, i){ var m = Math.hypot(r[2], r[3]); if (m < .3) return; var L = Math.min(44, Math.max(10, m * 5)), ux = r[2] / m, uy = r[3] / m;
  var ln = el('line', {x1: (r[0] - ux * L / 2).toFixed(1), y1: (r[1] - uy * L / 2).toFixed(1), x2: (r[0] + ux * L / 2).toFixed(1), y2: (r[1] + uy * L / 2).toFixed(1), stroke: '#7FD3F0', 'stroke-width': 2, 'vector-effect': NSS, 'marker-end': 'url(#ah)', 'class': 'fa'}, $('L-field'));
  ln.style.transitionDelay = (Math.hypot(r[0] - D.CX, r[1] - D.CY) / 1450 * 1.6).toFixed(2) + 's'; });
D.grounded.forEach(function(p){ el('circle', {cx: p[0], cy: p[1], r: 2.4, fill: '#F4A261', opacity: .8}, $('L-grounded')); });
el('path', {d: D.gap, fill: '#FBFBF810', stroke: '#FBFBF8', 'stroke-width': 3, 'stroke-dasharray': '10 8', 'vector-effect': NSS}, $('L-gap'));
label($('L-gap'), D.gapc[0] - 60, D.gapc[1] + 10, 'no tracks here', 26, .5, '#FBFBF8', 'end');

/* ---------- A68a, the actor ---------- */
var A = D.a68, P = A.pts;
function idx(date){ for (var i = 0; i < A.dates.length; i++) if (A.dates[i] >= date) return i; return A.dates.length - 1; }
function addDays(d, n){ var t = new Date(d + 'T00:00:00Z'); t.setUTCDate(t.getUTCDate() + n); return t.toISOString().slice(0, 10); }
var qi = idx('2020-10-01'), Q = P[qi], ri = idx(addDays(A.dates[qi], 30)), RP = P[ri], pi = idx(addDays(A.dates[qi], -30));
function pl(pts){ return 'M' + pts.map(function(p){ return p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' '); }
el('path', {d: pl(P), fill: 'none', stroke: '#FBFBF8', 'stroke-width': 2.6, 'vector-effect': NSS, 'stroke-linejoin': 'round', pathLength: 1, 'class': 'draw'}, $('L-a68'));
var AZ = fit(P, 60).z;
label($('L-a68'), P[0][0] + 14, P[0][1] + 6, 'A68a, Sep 2017', 26, AZ, '#FBFBF8');
label($('L-a68'), P[P.length - 1][0] + 14, P[P.length - 1][1] + 6, 'Apr 2021', 26, AZ, '#FBFBF8');
var fxg = $('L-fixes'); var seg = P.slice(idx('2020-08-15'), idx('2020-10-20'));
el('path', {d: pl(A.smooth.slice(idx('2020-08-15'), idx('2020-10-20'))), fill: 'none', stroke: '#7FD3F0', 'stroke-width': 4, 'vector-effect': NSS}, fxg);
seg.forEach(function(p){ el('circle', {cx: p[0], cy: p[1], r: .75, fill: '#F4A261'}, fxg); });
var fxL = Math.min.apply(0, seg.map(function(p){ return p[0]; })) - 4, fxY = seg[Math.floor(seg.length / 2)][1];
label(fxg, fxL, fxY, 'orange: real daily fixes', 24, 7, '#F4A261', 'end');
label(fxg, fxL, fxY + 4.5, 'blue: 7-day average', 24, 7, '#7FD3F0', 'end');
var qg = $('L-q');
el('circle', {cx: Q[0], cy: Q[1], r: 9, fill: 'none', stroke: '#FBFBF8', 'stroke-width': 2, 'stroke-dasharray': '4 4', 'vector-effect': NSS}, qg);
el('circle', {cx: Q[0], cy: Q[1], r: 2.6, fill: '#FBFBF8'}, qg);
label(qg, Q[0] + 13, Q[1] + 4, '1 Oct 2020', 24, 2.4, '#FBFBF8');
label(qg, Q[0] + 13, Q[1] + 15, 'stays put: guess it won’t move', 22, 2.4, '#B9CBD8', 'start', 400);
var tl = $('L-timeline');
el('path', {d: pl(P.slice(pi, qi + 1)), fill: 'none', stroke: '#2B7FB0', 'stroke-width': 10, 'stroke-linecap': 'round', 'vector-effect': NSS}, tl);
el('path', {d: pl(P.slice(qi, ri + 1)), fill: 'none', stroke: '#E07A2E', 'stroke-width': 10, 'stroke-linecap': 'round', 'vector-effect': NSS}, tl);
label(tl, RP[0] + 12, RP[1] - 4, 'next 30 days: the old rule peeked here', 24, 2.2, '#F4A261');
label(tl, P[pi][0] + 12, P[pi][1] + 10, 'past 30 days: the fair rule looks here', 24, 2.2, '#7FD3F0');

/* drift-map simulation: a berg pushed only by the learned field */
function field(x, y){ var sx = 0, sy = 0, sw = 0; for (var i = 0; i < D.field.length; i++){ var r = D.field[i], d2 = (r[0] - x) * (r[0] - x) + (r[1] - y) * (r[1] - y); if (d2 > 9000) continue; var w = 1 / (d2 + 200); sx += w * r[2]; sy += w * r[3]; sw += w; } return sw ? [sx / sw, sy / sw] : [0, 0]; }
function drift(p, days){ var out = [p.slice()], x = p[0], y = p[1]; for (var t = 0; t < days * 4; t++){ var f = field(x, y); x += f[0] * D.S / 4; y += f[1] * D.S / 4; if (t % 4 === 3) out.push([x, y]); } return out; }
var DR = drift(Q, 30), E = DR[DR.length - 1];
el('path', {d: pl(DR), fill: 'none', stroke: '#FBFBF8', 'stroke-width': 3, 'stroke-dasharray': '2 6', 'stroke-linecap': 'round', 'vector-effect': NSS, pathLength: 1, 'class': 'draw'}, $('L-drop'));
label($('L-drop'), E[0] + 10, E[1] - 6, 'pushed by the map for 30 days', 22, 2.4, '#FBFBF8');
var actor = el('g', {}, $('L-actor')); el('rect', {x: -7, y: -4.5, width: 14, height: 9, rx: 1.5, fill: '#FBFBF8', stroke: '#0B1B2E', 'stroke-width': 1.5, 'vector-effect': NSS}, actor);

/* the cloud: a sketch around the drift-map path, with spread growing in time */
var spread = Math.max(14, Math.hypot(E[0] - Q[0], E[1] - Q[1]) * .45), cloudPts = [], stuckPts = [];
for (var i = 0; i < 110; i++){ cloudPts.push([E[0] + gauss() * spread, E[1] + gauss() * spread * .8]); stuckPts.push(i < 60 ? [Q[0] + gauss() * 2.5, Q[1] + gauss() * 2.5] : [E[0] + gauss() * spread, E[1] + gauss() * spread * .8]); }
var cg = $('L-cloud'), cdots = cloudPts.map(function(){ return el('circle', {cx: Q[0], cy: Q[1], r: 1.6, fill: '#7FD3F0', opacity: .75}, cg); });
var ell = el('ellipse', {cx: E[0], cy: E[1], rx: (spread * 2.15).toFixed(1), ry: (spread * 1.72).toFixed(1), fill: '#7FD3F010', stroke: '#7FD3F0', 'stroke-width': 2.5, 'stroke-dasharray': '8 6', 'vector-effect': NSS, 'class': 'sub-on'}, cg);
label(cg, E[0] + spread * 1.6, E[1] - spread * 1.75, '90% area', 24, 2.2, '#7FD3F0').setAttribute('class', 'sub-on');
el('circle', {cx: E[0], cy: E[1], r: 4, fill: '#0B1B2E', stroke: '#FBFBF8', 'stroke-width': 3, 'vector-effect': NSS}, cg).setAttribute('class', 'sub-on');
var rg = $('L-real');
el('line', {x1: E[0], y1: E[1], x2: RP[0], y2: RP[1], stroke: '#FBFBF8', 'stroke-width': 3, 'vector-effect': NSS}, rg);
el('circle', {cx: RP[0], cy: RP[1], r: 4.5, fill: '#F4A261'}, rg);
label(rg, RP[0] + 10, RP[1] + 4, 'where A68a really was, 31 Oct 2020', 24, 2.2, '#F4A261');
label(rg, (E[0] + RP[0]) / 2 + 8, (E[1] + RP[1]) / 2 + 4, 'the miss', 24, 2.2, '#FBFBF8');
var sg = $('L-split'), sdots = stuckPts.map(function(p, i){ return el('circle', {cx: Q[0], cy: Q[1], r: 1.6, fill: i < 60 ? '#F4A261' : '#7FD3F0', opacity: .8}, sg); });
var mean = stuckPts.reduce(function(s, p){ return [s[0] + p[0] / stuckPts.length, s[1] + p[1] / stuckPts.length]; }, [0, 0]);
var mx = el('g', {'class': 'sub-on'}, sg); el('path', {d: 'M' + (mean[0] - 4) + ',' + (mean[1] - 4) + 'L' + (mean[0] + 4) + ',' + (mean[1] + 4) + 'M' + (mean[0] + 4) + ',' + (mean[1] - 4) + 'L' + (mean[0] - 4) + ',' + (mean[1] + 4), stroke: '#FBFBF8', 'stroke-width': 3, 'vector-effect': NSS}, mx);
label(mx, mean[0] + 9, mean[1] + 4, 'average: lands where no berg is', 22, 2.2, '#FBFBF8');
el('circle', {cx: Q[0], cy: Q[1], r: 6, fill: 'none', stroke: '#FBFBF8', 'stroke-width': 3, 'vector-effect': NSS, 'class': 'sub-on'}, sg);
label(sg, Q[0] - 10, Q[1] + 4, 'median: sits with the bigger group', 22, 2.2, '#FBFBF8', 'end').setAttribute('class', 'sub-on');
label(sg, Q[0] - 10, Q[1] - 10, 'orange: stuck paths', 22, 2.2, '#F4A261', 'end');
label(sg, E[0] + spread * 1.2, E[1] - spread * 1.9, 'blue: free paths', 22, 2.2, '#7FD3F0');
var fg = $('L-fan'), dist = Math.hypot(RP[0] - Q[0], RP[1] - Q[1]), fanEnds = [];
for (var k = 0; k < 14; k++){ var ang = (-150 + k * 200 / 13 + gauss() * 3) * Math.PI / 180, d = dist * (1 + gauss() * .06); fanEnds.push([Q[0] + d * Math.cos(ang), Q[1] + d * Math.sin(ang)]); }
var fanLines = fanEnds.map(function(e){ return el('line', {x1: Q[0], y1: Q[1], x2: e[0], y2: e[1], stroke: '#7FD3F0', 'stroke-width': 2, 'vector-effect': NSS, pathLength: 1, 'class': 'draw'}, fg); });
fanEnds.forEach(function(e){ el('circle', {cx: e[0], cy: e[1], r: 2.4, fill: '#7FD3F0'}, fg); });
var fc = fanEnds.reduce(function(s, p){ return [s[0] + p[0] / 14, s[1] + p[1] / 14]; }, [0, 0]);
el('circle', {cx: fc[0], cy: fc[1], r: 5, fill: '#0B1B2E', stroke: '#FBFBF8', 'stroke-width': 3, 'vector-effect': NSS, 'class': 'sub-on'}, fg);
label(fg, fc[0] + 10, fc[1] + 4, 'centre of the cloud', 22, 1.3, '#FBFBF8').setAttribute('class', 'sub-on');

/* ---------- boards ---------- */
var BOARD = {};
function board(id, x, y, w, h, v, inner){ var b = document.createElement('div'); b.className = 'board'; b.id = id; b.setAttribute('data-v', v); b.style.cssText = 'left:' + x + 'px;top:' + y + 'px;width:' + w + 'px;height:' + h + 'px'; b.innerHTML = inner; $('boards').appendChild(b); BOARD[id] = [x, y, w, h]; }
function row(t, sub, km, col, i, maxkm){ return '<div class="rowin" style="--d:' + (.25 + i * .18) + 's;display:flex;align-items:center;gap:24px;height:82px;border-top:1px solid #2A4560"><div style="width:470px;flex:none"><p style="color:#EEF3F7;font-weight:600;font-size:32px">' + t + '</p><p style="font-size:24px">' + sub + '</p></div>' + (km == null ? '<p style="font-size:26px;color:#7F93A6">test set changed here</p>' : '<div class="barx" style="--d:' + (.45 + i * .18) + 's;height:28px;width:' + Math.max(10, km / maxkm * 380) + 'px;border-radius:6px;background:' + col + '"></div><p style="font-family:Space Grotesk;font-size:34px;font-weight:700;color:#EEF3F7">−' + km + ' km</p>') + '</div>'; }
board('L1', 0, 150, 1100, 700, '11:on', '<p class="k">Act 1 · Dec 9 to 12</p><h2>Each idea, one step down</h2>' +
  row('Drift map', '105 → 80 km on held-out icebergs', 25, '#2B7FB0', 0, 25) + row('Momentum', 'honest 90% areas: 39% → 83%', .6, '#2B7FB0', 1, 25) +
  row('Position-error term', 'wobble read as error', 2.5, '#2B7FB0', 2, 25) + row('Depth terms', 'follow contours, slow on banks', 2.5, '#2B7FB0', 3, 25) +
  row('Grounding, finer map', 'new test: 60.9 km, 2014 to 2017', null, '', 4, 25) + row('Berg mobility', 'slow bergs stay slow', 3.3, '#E07A2E', 5, 25));
board('L1b', 0, 150, 1100, 700, '13:on', '<p class="k">The fair test · moving bergs, 2018 to 2026</p><h2>The lead was gone</h2><div style="display:flex;gap:40px;margin-top:60px">' +
  [['50.2', 'stays put', '#B9CBD8'], ['50.7', 'our best SFI', '#7FD3F0'], ['46.4', 'boosted trees', '#F4A261']].map(function(c, i){ return '<div class="rowin" style="--d:' + (.3 + i * .25) + 's;flex:1"><p class="num" style="color:' + c[2] + '">' + c[0] + '</p><p style="margin-top:12px">km typical miss<br><b style="color:#EEF3F7">' + c[1] + '</b></p></div>'; }).join('') +
  '</div><p class="rowin" style="--d:1.2s;margin-top:70px">Most of the 23% lead came from the starts the test had thrown away.</p>');
function bars(vals, labels, cols, max, w, h, unit){ var bw = w / vals.length * .55, out = ''; vals.forEach(function(v, i){ var x = (i + .5) * w / vals.length - bw / 2, bh = v / max * (h - 90); out += '<rect class="bary" style="--d:' + (.4 + i * .3) + 's" x="' + x.toFixed(0) + '" y="' + (h - 50 - bh).toFixed(0) + '" width="' + bw.toFixed(0) + '" height="' + bh.toFixed(0) + '" rx="8" fill="' + cols[i] + '"/><text x="' + (x + bw / 2).toFixed(0) + '" y="' + (h - 64 - bh).toFixed(0) + '" text-anchor="middle" font-family="Space Grotesk" font-size="46" font-weight="700" fill="#EEF3F7">' + v + unit + '</text><text x="' + (x + bw / 2).toFixed(0) + '" y="' + (h - 12) + '" text-anchor="middle" font-family="Inter" font-size="26" fill="#B9CBD8">' + labels[i] + '</text>'; }); return '<svg width="' + w + '" height="' + h + '" aria-label="bar chart">' + out + '</svg>'; }
board('R1', 4100, 150, 1100, 700, '15:on', '<p class="k">Act 2 · stuck age</p><h2>Chance a stuck berg breaks free, per day</h2>' + bars([2.2, .25], ['stuck under 2 months', 'stuck over 2 months'], ['#E07A2E', '#2B7FB0'], 2.5, 1000, 420, '%') + '<p class="rowin" style="--d:1.2s">About 9 times less likely. One-year misses on stuck bergs: 72 → 34 km.</p>');
function gbars(){ var g = [['2014-17', [63.0, 55.7, 51.9, 49.4]], ['2010-13', [89.7, 76.5, 71.9, 63.2]]], cols = ['#5B6B7C', '#E07A2E', '#7DB6D6', '#7FD3F0'], out = '', w = 1000, h = 400, k = 0;
  g.forEach(function(gr, gi){ gr[1].forEach(function(v, i){ var x = gi * 520 + 40 + i * 110, bh = v / 95 * 300; out += '<rect class="bary" style="--d:' + (.3 + (k++) * .1) + 's" x="' + x + '" y="' + (350 - bh).toFixed(0) + '" width="92" height="' + bh.toFixed(0) + '" rx="6" fill="' + cols[i] + '"/><text x="' + (x + 46) + '" y="' + (338 - bh).toFixed(0) + '" text-anchor="middle" font-family="Space Grotesk" font-size="28" font-weight="700" fill="#EEF3F7">' + v + '</text>'; }); out += '<text x="' + (gi * 520 + 245) + '" y="392" text-anchor="middle" font-family="Inter" font-size="26" fill="#B9CBD8">' + gr[0] + '</text>'; });
  return '<svg width="' + w + '" height="' + h + '" aria-label="30-day miss on moving bergs by model">' + out + '</svg>'; }
board('R2', 4100, 1000, 1100, 700, '16:on', '<p class="k">Act 2 · slow memory</p><h2>Typical 30-day miss on moving bergs, km</h2>' + gbars() +
  '<p class="rowin" style="--d:1.1s;font-size:28px"><b style="color:#9AA6B2">■</b> stays put &nbsp; <b style="color:#E07A2E">■</b> boosted trees &nbsp; <b style="color:#7DB6D6">■</b> SFI, stuck or free &nbsp; <b style="color:#7FD3F0">■</b> SFI + slow memory</p>');
var lk = '<svg width="1000" height="420" aria-label="Trees jump to the average of two branches; SFI follows both">' +
  '<path d="M70 210 C 300 200 420 90 900 60" fill="none" stroke="#2A4560" stroke-width="46" stroke-linecap="round"/><path d="M70 210 C 300 220 420 330 900 360" fill="none" stroke="#2A4560" stroke-width="46" stroke-linecap="round"/>' +
  '<g class="rowin" style="--d:.5s"><line x1="90" y1="210" x2="860" y2="210" stroke="#F4A261" stroke-width="7" marker-end="url(#ahO)"/><circle cx="890" cy="210" r="14" fill="#F4A261"/><text x="870" y="180" text-anchor="end" font-family="Inter" font-size="28" font-weight="600" fill="#F4A261">trees: jump to the average, where no berg goes</text></g>' +
  '<g class="rowin" style="--d:1.2s">' + [-10, 8, -4, 12, 0].map(function(a){ return '<path d="M70 210 C ' + (300 + a * 3) + ' ' + (200 + a) + ' ' + (420 + a * 2) + ' ' + (90 + a * 2) + ' ' + (900 + a) + ' ' + (60 + a * 2) + '" fill="none" stroke="#7FD3F0" stroke-width="3"/><path d="M70 210 C ' + (300 + a * 3) + ' ' + (220 - a) + ' ' + (420 + a * 2) + ' ' + (330 - a * 2) + ' ' + (900 + a) + ' ' + (360 - a * 2) + '" fill="none" stroke="#7FD3F0" stroke-width="3"/>'; }).join('') + '<text x="500" y="300" font-family="Inter" font-size="28" font-weight="600" fill="#7FD3F0">SFI: follows the currents, keeps both</text></g><circle cx="70" cy="210" r="16" fill="#FBFBF8"/></svg>';
board('L3', 0, 1850, 1100, 700, '17:on', '<p class="k">Why trees win short and SFI wins long</p><h2>Look up the answer, or simulate the trip</h2>' + lk);
var H = [1, 3, 7, 14, 30, 60, 90, 180, 365, 730], HL = ['1 d', '3 d', '1 wk', '2 wk', '1 mo', '2 mo', '3 mo', '6 mo', '1 yr', '2 yr'];
var st = [3.0, 8.8, 19.2, 33.5, 63, 113.5, 171.6, 371, 687, 990], tr = [3.3, 8.6, 16.9, 29.9, 55.7, 95.3, 138.4, 240, 408, 596], sf = [3.7, 8.9, 16.9, 28.9, 49.4, 87.9, 117.6, 209, 423, 807];
function hz(){ var X = function(i){ return 80 + i * 100; }, Y = function(r){ return 30 + (1.3 - r) / .8 * 360; }, path = function(a){ return a.map(function(v, i){ return (i ? 'L' : 'M') + X(i) + ' ' + Y(v / st[i]).toFixed(1); }).join(' '); };
  var s = '<svg width="1040" height="460" aria-label="Miss as a share of stays put by forecast length: SFI lowest from two weeks to six months">';
  s += '<rect x="' + (X(3) - 30) + '" y="20" width="' + (X(7) - X(3) + 60) + '" height="380" rx="10" fill="#7FD3F012"/>';
  [.6, .8, 1, 1.2].forEach(function(r){ s += '<line x1="70" y1="' + Y(r) + '" x2="1000" y2="' + Y(r) + '" stroke="' + (r === 1 ? '#7F93A6' : '#2A4560') + '" stroke-width="2"' + (r === 1 ? ' stroke-dasharray="8 8"' : '') + '/><text x="60" y="' + (Y(r) + 9) + '" text-anchor="end" font-family="Inter" font-size="24" fill="#B9CBD8">' + Math.round(r * 100) + '%</text>'; });
  s += '<text x="1000" y="' + (Y(1) - 12) + '" text-anchor="end" font-family="Inter" font-size="24" fill="#B9CBD8">stays put</text>';
  HL.forEach(function(l, i){ s += '<text x="' + X(i) + '" y="440" text-anchor="middle" font-family="Inter" font-size="24" fill="#B9CBD8">' + l + '</text>'; });
  s += '<path class="draw" pathLength="1" d="' + path(tr) + '" fill="none" stroke="#F4A261" stroke-width="5"/><path class="draw" pathLength="1" d="' + path(sf) + '" fill="none" stroke="#7FD3F0" stroke-width="6"/>';
  s += '<text x="' + (X(9) - 8) + '" y="' + (Y(tr[9] / st[9]) + 34) + '" text-anchor="end" font-family="Space Grotesk" font-size="28" font-weight="700" fill="#F4A261">trees</text><text x="' + X(7) + '" y="' + (Y(sf[7] / st[7]) + 40) + '" text-anchor="middle" font-family="Space Grotesk" font-size="28" font-weight="700" fill="#7FD3F0">SFI 56%</text></svg>'; return s; }
board('L2', 0, 1000, 1100, 700, '18:on', '<p class="k">Forecast length · moving bergs, 2014 to 2017</p><h2>The lead grows up to six months</h2>' + hz());
var NOPE = [['Wind, NCEP or ERA5', '±1 km'], ['Ocean currents, GLORYS', 'no gain'], ['Ocean drifters', '−0.2 km'], ['Better seafloor map', 'no gain'], ['Sea ice in the motion', 'no gain'], ['Berg size', '0 to 1%'], ['Quadratic drag', 'no gain'], ['Wagner physics model', '+28 km'], ['Seasonal drift maps', '+5.3 km'], ['Past heading', '+0.6 km'], ['Coastal 300 km bumps', '+9.1 km'], ['Thin-data fallback', '+8.9 km'], ['Heavy-tailed noise', 'n.s.'], ['64-bit fit', '0 km'], ['LightGBM, XGBoost, GRU', 'tie at best']];
board('R3', 4100, 1850, 1100, 700, '20:on', '<p class="k">Fifteen ideas that didn’t help</p><div style="display:grid;grid-template-columns:1fr 1fr;column-gap:48px">' + NOPE.map(function(n, i){ return '<div class="rowin" style="--d:' + (.1 + i * .06) + 's;display:flex;justify-content:space-between;border-top:1px solid #2A4560;padding:12px 0"><p style="font-size:26px;text-decoration:line-through;text-decoration-color:#7F93A6">' + n[0] + '</p><p style="font-size:26px;font-weight:600;color:#F4A261">' + n[1] + '</p></div>'; }).join('') + '</div><p class="rowin" style="--d:1.1s;margin-top:24px;font-size:28px">Change in typical miss; + is worse. Outside data was too coarse, or followed water a keel doesn’t feel.</p>');
function card(n1, n2, t, s, i){ return '<div class="rowin" style="--d:' + (.3 + i * .3) + 's;flex:1"><p style="font-size:28px;color:#EEF3F7;font-weight:600;margin-bottom:14px">' + t + '</p><p><span class="num" style="color:#F4A261;font-size:80px">' + n1 + '</span>&nbsp;&nbsp;<span class="num" style="color:#7FD3F0;font-size:80px">' + n2 + '</span></p><p style="margin-top:12px;font-size:26px">' + s + '</p></div>'; }
board('B1', 1300, 3150, 1100, 700, '22:on', '<p class="k">Sealed test · 1992 to 1999</p><h2>Best machine learning vs best SFI</h2><div style="display:flex;gap:40px;margin-top:40px">' + card('52.2', '58.5', 'Moving bergs, 30 days', 'Trees ahead, not significant', 0) + card('25.6', '4.0', 'Stuck bergs, 6 months', 'SFI clearly ahead', 1) + card('54.9', '16.3', 'All bergs, 6 months', 'SFI clearly ahead', 2) + '</div><p class="rowin" style="--d:1.3s;margin-top:44px;font-size:30px">Km, <b style="color:#F4A261">trees</b> vs <b style="color:#7FD3F0">SFI</b>. The score for the whole forecast cloud was a tie at every horizon.</p>');
var LS = [['The test moved the result more than any model', 'Fix how starts are chosen before tuning anything.'], ['Behaviour beat extra data', 'Momentum, grounding, depth and slow-stays-slow worked; wind, currents and drifters didn’t.'], ['SFI matches machine learning and explains itself', 'Every term is a map you can check.'], ['Next: a fresh test on 2027 tracks', 'And wider forecast areas at long range.']];
board('B2', 2800, 3150, 1100, 700, '24:on', '<p class="k">What six days taught us</p>' + LS.map(function(l, i){ return '<div class="rowin" style="--d:' + (.3 + i * .35) + 's;display:flex;gap:28px;margin-top:30px"><p class="num" style="font-size:64px;color:#7FD3F0;width:56px">' + (i + 1) + '</p><div><p style="color:#EEF3F7;font-weight:600;font-size:34px">' + l[0] + '</p><p style="font-size:26px">' + l[1] + '</p></div></div>'; }).join(''));

/* ---------- beats ---------- */
function fit(pts, pad, z0){ var xs = pts.map(function(p){ return p[0]; }), ys = pts.map(function(p){ return p[1]; }), x0 = Math.min.apply(0, xs), x1 = Math.max.apply(0, xs), y0 = Math.min.apply(0, ys), y1 = Math.max.apply(0, ys);
  var z = z0 || Math.min(1150 / (x1 - x0 + 2 * pad), 640 / (y1 - y0 + 2 * pad)); return {x: (x0 + x1) / 2, y: (y0 + y1) / 2, z: z}; }
function bcam(id){ var b = BOARD[id]; return {x: b[0] + b[2] / 2, y: b[1] + b[3] / 2, z: .85, ax: 1260, ay: 430}; }
var MAP = {x: 2600, y: 1500, z: .36, ax: 1180, ay: 520}, QC = fit([Q, RP, E], 40), DRC = fit([Q, E, RP], 60);
var FIX = fit(seg, 6, 7);
var BEATS = [
 {cam: MAP, k: 'Antarctic icebergs', h: 'How we taught a model to forecast icebergs', s: 'Six days of experiments, told as one iceberg’s journey. Click or press → to move on.', n: 'The whole talk happens on this one map. The camera moves; the story follows one real iceberg, A68a.'},
 {cam: MAP, k: 'The data', h: '48 years of satellite tracks', s: '285 giant icebergs, one position a day, 1978 to 2026.', c: '[1] BYU/NIC Antarctic Iceberg Tracking Database, Budge and Long 2018', n: 'Every line is one iceberg. They hug the coast because that is where icebergs drift. Positions come from radar satellites with pixels of 2 to 9 km.'},
 {cam: fit(P, 60), k: 'The actor', h: 'Follow one of them: A68a', s: 'It broke off the Larsen C ice shelf in 2017 and drifted north for almost four years.', c: '[1] track ' + A.d0 + ' to ' + A.d1 + ', ' + A.n + ' daily fixes', go: 'tour', n: 'A68a is the actor for the rest of the talk. We will ask the same question at one point on its path.'},
 {cam: QC, k: 'The question', h: 'Where will it be in 30 days?', s: 'A forecast is a cloud of possible positions. The simplest guess is that the berg stays put, and it is harder to beat than it sounds.', n: 'Many icebergs sit grounded for months, so stays put is a strong baseline.'},
 {cam: Object.assign({}, MAP, {z: .4}), k: 'Concept 1 · the drift map', h: 'The ocean pushes harder in some places', s: 'SFI learned this map from the tracks alone. Each arrow shows the average push at that spot.', c: 'Learned drift field, 80 km grid, every second cell shown, only where tracks are dense', n: 'Near the coast the current runs one way around Antarctica; further out the circumpolar current runs the other way. The model found both from tracks alone.'},
 {cam: DRC, k: 'Concept 1 · the drift map', h: 'Drop a berg and the map carries it', s: 'A simulated berg pushed only by the learned map for 30 days. This map alone cut the 30-day miss from 105 to 80 km.', c: '[2] held-out icebergs, 30-day forecasts', go: 'drop', n: 'The path is computed live from the real learned field, with no randomness yet.'},
 {cam: DRC, k: 'Concept 2 · momentum', h: 'Icebergs glide before they forget', s: 'Today’s speed still says something about tomorrow’s, for about 2.5 days. With that memory the 90% area held the real berg 83% of the time instead of 39%.', n: 'Momentum barely changed the miss but made the uncertainty honest.'},
 {cam: Object.assign({}, FIX, {ax: 1150, ay: 430}), k: 'Concept 3 · position error', h: 'Every position is a few km off', s: 'Orange dots are A68a’s real daily fixes; the blue line is a 7-day average. SFI reads the wobble as about 2.7 km of error, not motion, which cut the miss by 2.5 km.', c: '[1] A68a, Aug to Oct 2020', n: 'Read naively, the wobble looks like fast zig-zag motion and the model learns too much noise.'},
 {cam: QC, k: 'Concept 4 · the forecast cloud', h: 'One start, many futures', s: 'Random kicks stand in for eddies and storms the map can’t see. Hundreds of paths give a cloud and its 90% area.', c: 'Sketch: the cloud is drawn around the drift-map path', go: 'cloud', n: 'In the real model we run 300 paths per forecast.'},
 {cam: QC, k: 'Concept 4 · the score', h: 'The score is the miss', s: 'The distance from the cloud’s centre to where A68a really was 30 days later. Every number from here on is a typical miss in km.', go: 'cloudEnd', n: 'Here the drift map sends A68a too far west; real A68a went north toward South Georgia.'},
 {cam: {x: D.bank[0], y: D.bank[1], z: 1.6}, k: 'Concept 5 · grounding', h: 'Deep keels get stuck on shallow banks', s: 'Each orange dot is a spot where some berg sat still. Half of all forecast starts are stuck bergs.', c: '[3] grounded fixes from the track database, one dot per 25 km', n: 'Keels of large tabular bergs reach a few hundred metres, so banks catch them. Depth was the strongest learned term.'},
 {cam: bcam('L1'), k: 'Act 1 · the climb', h: 'Each idea took a step down', s: 'On the 2014 to 2017 test the miss fell from 75 km for stays put to 58 km for SFI.', n: 'Test sets changed a few times in this phase, so the bars are gains, not a running total.'},
 {cam: Object.assign({}, fit(P.slice(pi, ri + 1), 40)), k: 'The plot twist', h: 'Our test peeked at the answer', s: 'It skipped any start where the berg would stay stuck over the next 30 days. That removed 55 to 62% of starts, mostly the ones where staying put wins.', n: 'A forecaster cannot know the next 30 days. The fair rule judges stuck from the past 30 days only.'},
 {cam: bcam('L1b'), k: 'The plot twist', h: 'On a fair test the lead was gone', s: 'Every start kept, moving bergs, 2018 to 2026. From here on we chose models on 2010 to 2017 only.', n: 'This came out of an adversarial review of our own method. 2018 to 2026 was used up after this.'},
 {cam: QC, k: 'Act 2 · stuck or free', h: 'Each simulated berg is stuck or free', s: 'Odds come from depth, sea ice and recent motion. The cloud splits, and its median follows the bigger group: 26.2 → 12.4 km on every start, 2014 to 2017.', go: 'split', n: 'The average of a split cloud lands between the groups, where no berg is.'},
 {cam: bcam('R1'), k: 'Act 2 · stuck age', h: 'The longer a berg is stuck, the longer it stays', s: 'One break-free rate for all freed far too many bergs over a year.', n: 'This is the kind of fix that worked all along: a rule about how icebergs behave.'},
 {cam: bcam('R2'), k: 'Act 2 · slow memory', h: 'Slow bergs stay slow', s: 'Each simulated berg remembers its 10-day speed, and slow, normal and fast bergs get their own drift correction. SFI now ties or beats the trees.', n: 'At 7 days: 16.9 vs 16.9 km and 21.5 vs 22.0 km.'},
 {cam: bcam('L3'), k: 'Why the horizon matters', h: 'Look up the answer, or simulate the trip', s: 'Trees jump to where similar bergs ended up. SFI moves the berg day by day, so over months it follows the currents and keeps both branches.', n: 'This explains the next chart.'},
 {cam: bcam('L2'), k: 'Forecast length', h: 'SFI is best from two weeks to six months', s: 'Miss on moving bergs as a share of stays put. Beyond a year SFI frees too many stuck bergs.', c: 'SFI at 1 week and 1 month is the latest model; other points use the version before it', n: 'At short range the recent motion is enough, so everything ties.'},
 {cam: MAP, k: 'Looking for more data', h: 'Can drifters fill the empty coast?', s: 'Sea-ice buoys (purple) and NOAA ocean drifters (orange, one in three shown) cover the open ocean. Nothing covers the Amundsen coast.', c: 'PANGAEA sea-ice drifters 1985 to 2008; NOAA Global Drifter Program 1989 to 2022', n: 'Drifters float at 15 m and follow surface water, while a keel reaches 200 m. Adding drifter currents changed the miss by 0.2 km.'},
 {cam: bcam('R3'), k: 'What didn’t work', h: 'Fifteen ideas that didn’t help', s: 'Most added outside data. The ideas that worked described how icebergs behave.', n: 'Negative results tell a reviewer we tried the obvious alternatives.'},
 {cam: MAP, k: 'The fair fight', h: 'Sealed rules, unseen years', s: 'Rules written down first. Each side picked its best version on 2014 to 2017, then both forecast 1992 to 1999, shown in orange. Once.', n: 'This is pre-registration: it stops the common trap of trying many versions and reporting the winner.'},
 {cam: bcam('B1'), k: 'The fair fight', h: 'Best SFI and best machine learning tie', s: 'Trees lead on moving bergs, SFI on stuck bergs and at six months. One iceberg family in the Amundsen Sea caused most of the moving-berg gap.', n: 'B10 had almost no training tracks nearby.'},
 {cam: Object.assign(fit(fanEnds.concat([Q]), 30), {}), k: 'Where it stops', h: 'Right distance, uncertain direction', s: 'Each simulated path travels about as far as the real berg, but they point different ways. The cloud’s centre sits only about halfway out, and pushing it further never helped.', go: 'fan', n: 'This is the main limit on the point forecast, and why the cloud is the real product.'},
 {cam: bcam('B2'), k: 'Lessons', h: 'What six days of experiments taught us', s: 'Every run is logged in out/forces/runs.tsv; every idea and its verdict is in notes/experiments-log.md.', n: 'Thanks.'}
];

/* ---------- engine ---------- */
var cur = -1, world = $('world'), stage = $('stage'), raf = 0;
function scaleStage(){ var s = Math.min(innerWidth / 1920, innerHeight / 1080); stage.style.transform = 'translate(-50%,-50%) scale(' + s + ')'; /* centre by translate: grid centring pins an oversized box to the left edge */ }
addEventListener('resize', scaleStage); scaleStage();
function parseV(v){ var m = {}; v.split(',').forEach(function(p){ var a = p.split(':'), r = a[0].split('-'), lo = +r[0], hi = r.length > 1 ? (r[1] === '' ? 99 : +r[1]) : lo; for (var i = lo; i <= hi; i++) m[i] = a[1]; }); return m; }
var VIS = Array.prototype.map.call(document.querySelectorAll('[data-v]'), function(e){ return [e, parseV(e.getAttribute('data-v'))]; });
function animate(dur, f){ cancelAnimationFrame(raf); if (still){ f(1); return; } var t0 = performance.now(); (function step(t){ var u = Math.min(1, (t - t0) / dur); f(u); if (u < 1) raf = requestAnimationFrame(step); })(t0); }
var ease = function(u){ return u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2; };
function along(pts, u){ var f = u * (pts.length - 1), i = Math.min(pts.length - 2, Math.floor(f)), r = f - i; return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * r, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * r]; }
function place(g, p, s){ g.setAttribute('transform', 'translate(' + p[0].toFixed(2) + ',' + p[1].toFixed(2) + ') scale(' + (s || 1) + ')'); }
function setSub(layer, on){ Array.prototype.forEach.call($(layer).querySelectorAll('.sub-on'), function(e){ e.classList.toggle('on', on); }); }
var GO = {
 tour: function(){ setTimeout(function(){ animate(5200, function(u){ place(actor, along(P, ease(u)), .9); }); }, 900); },
 drop: function(){ place(actor, Q, .5); animate(4200, function(u){ var p = along(DR, Math.max(0, (u - .15) / .85)); place(actor, [p[0], p[1] - Math.max(0, 1 - u / .15) * 40], .5); }); },
 cloud: function(){ setSub('L-cloud', false); setTimeout(function(){ animate(2600, function(u){ var e = ease(u); cdots.forEach(function(c, i){ var t = cloudPts[i], m = along([Q, [(Q[0] + t[0]) / 2 + (i % 7 - 3) * 2, (Q[1] + t[1]) / 2], t], e); c.setAttribute('cx', m[0].toFixed(2)); c.setAttribute('cy', m[1].toFixed(2)); }); if (u === 1) setSub('L-cloud', true); }); }, still ? 0 : 900); },
 cloudEnd: function(){ cdots.forEach(function(c, i){ c.setAttribute('cx', cloudPts[i][0]); c.setAttribute('cy', cloudPts[i][1]); }); setSub('L-cloud', true); },
 split: function(){ setSub('L-split', false); setTimeout(function(){ animate(2400, function(u){ var e = ease(u); sdots.forEach(function(c, i){ var t = stuckPts[i]; c.setAttribute('cx', (Q[0] + (t[0] - Q[0]) * e).toFixed(2)); c.setAttribute('cy', (Q[1] + (t[1] - Q[1]) * e).toFixed(2)); }); if (u === 1) setSub('L-split', true); }); }, still ? 0 : 900); },
 fan: function(){ setSub('L-fan', false); setTimeout(function(){ setSub('L-fan', true); }, still ? 0 : 2600); }
};
function camTo(c){ var ax = c.ax || 1150, ay = c.ay || 450; world.style.transform = 'translate(' + (ax - c.x * c.z).toFixed(1) + 'px,' + (ay - c.y * c.z).toFixed(1) + 'px) scale(' + c.z.toFixed(4) + ')'; }
function show(n){ n = Math.max(0, Math.min(BEATS.length - 1, n)); if (n === cur) return; var b = BEATS[n]; cur = n;
  camTo(b.cam);
  VIS.forEach(function(v){ var s = v[1][n]; v[0].classList.toggle('on', s === 'on'); v[0].classList.toggle('dim', s === 'dim'); v[0].classList.toggle('faint', s === 'faint'); });
  var cap = document.querySelector('.caption'); cap.classList.add('fade');
  setTimeout(function(){ $('kicker').textContent = b.k; $('head').textContent = b.h; $('sub').textContent = b.s; $('cite').textContent = b.c || ''; $('notes').textContent = b.n || ''; cap.classList.remove('fade'); }, still ? 0 : 350);
  $('prog').style.width = (n / (BEATS.length - 1) * 100) + '%';
  if (b.go && GO[b.go]) GO[b.go](); else if (n === 9) GO.cloudEnd();
  history.replaceState(null, '', '#' + n); }
stage.addEventListener('click', function(){ show(cur + 1); });
addEventListener('keydown', function(e){ if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') show(cur + 1); else if (e.key === 'ArrowLeft' || e.key === 'PageUp') show(cur - 1); else if (e.key === 'Home') show(0); else if (e.key === 'End') show(BEATS.length - 1); else if (e.key === 'n') document.documentElement.classList.toggle('shownotes'); });
var start = parseInt((location.hash || '#0').slice(1), 10) || 0;
if (still) world.classList.add('snap'); show(start);
window.__beats = BEATS.length;
})();

'use strict';
// The page only shows the state that gui.py sends (/api/events) and sends button presses back.
const $ = (id) => document.getElementById(id);
const LANG = { ar: 'Arabic', en: 'English' };
const S = { tab: 'photos', photo: null, step: 0, all: false, hot: -1, server: null, frame: null, classes: null };

// text always goes in as text, never as HTML: it was read from pictures
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'cls') e.className = v; else if (k in e && k !== 'list') e[k] = v; else e.setAttribute(k, v);
  }
  e.append(...kids.filter((x) => x !== null && x !== undefined && x !== false));
  return e;
}
const fill = (id, ...kids) => $(id).replaceChildren(...kids.filter(Boolean));
const nice = (n) => { const s = n.replaceAll('_', ' '); return s[0].toUpperCase() + s.slice(1); };
const pct = (c) => Math.round(c * 100) + '%';
const setText = (id, t) => { if ($(id).textContent !== t) $(id).textContent = t; };

let noteTimer;
function note(text) {
  $('note').textContent = text; $('note').hidden = false;
  clearTimeout(noteTimer); noteTimer = setTimeout(() => { $('note').hidden = true; }, 6000);
}
async function post(path, body = {}) {
  try {
    const r = await fetch('/api/' + path, { method: 'POST', body: JSON.stringify(body) }), d = await r.json();
    if (!r.ok) throw new Error(d.error);
    return d;
  } catch (e) { note(e.message); return null; }
}

// ---------------------------------------------------------------- picture with boxes
function svg(tag, attrs, text) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}
/** Boxes over a w x h picture that is shown inside `stage`. Labels go where they hide the least. */
function boxes(stage, w, h, objects, texts, hot = -1) {
  const k = 1 / Math.min(stage.clientWidth / w, stage.clientHeight / h);
  const g = svg('svg', { viewBox: `0 0 ${w} ${h}`, 'aria-hidden': 'true' });
  const rect = ([a, b, c, d], more) => svg('rect', { x: a, y: b, width: Math.max(0, c - a), height: Math.max(0, d - b), rx: 4 * k, 'vector-effect': 'non-scaling-stroke', fill: 'none', ...more });
  for (const t of texts) g.append(rect(t, { stroke: '#ffc53d', 'stroke-width': 2.5, fill: '#ffc53d', 'fill-opacity': 0.14 }));
  const all = texts.concat(objects.map((o) => o.box));
  const placed = [];
  objects.forEach((o, j) => {
    const e = 2 * k, [a, b, c, d] = [Math.max(e, o.box[0]), Math.max(e, o.box[1]), Math.min(w - e, o.box[2]), Math.min(h - e, o.box[3])];
    g.append(rect([a, b, c, d], { stroke: '#0a1a2b', 'stroke-width': 7, 'stroke-opacity': 0.45 }),
      rect([a, b, c, d], { stroke: '#fff', 'stroke-width': 3, fill: '#fff', 'fill-opacity': hot === j ? 0.28 : 0 }));
    const label = `${nice(o.name)} ${pct(o.conf)}`, lh = 26 * k, lw = (label.length * 7.9 + 18) * k, gap = 6 * k;
    const inX = (x) => Math.max(0, Math.min(x, w - lw));
    const cost = ([x, y]) => (x < 0 || y < 0 || x + lw > w || y + lh > h ? 1e12 : 0) + all.concat(placed, placed).reduce((m, q) => q === o.box ? m
      : m + Math.max(0, Math.min(x + lw, q[2]) - Math.max(x, q[0])) * Math.max(0, Math.min(y + lh, q[3]) - Math.max(y, q[1])), 0);
    const [x, y] = [[inX(a), b - lh], [inX(c - lw), b - lh], [c + gap, b], [a - lw - gap, b], [inX(a), d], [a, b]]
      .reduce((m, q) => (cost(q) < cost(m) ? q : m));
    placed.push([x, y, x + lw, y + lh]);
    o.at = [x, y, lw, lh, label];
  });
  for (const { at: [x, y, lw, lh, label] } of objects) {
    g.append(svg('rect', { x, y, width: lw, height: lh, rx: 4 * k, fill: '#fff' }),
      svg('text', { x: x + 9 * k, y: y + 18 * k, 'font-size': 14 * k, 'font-family': 'Alexandria', 'font-weight': 600, fill: '#0b3a75' }, label));
  }
  return g;
}
function show(stage, src, alt, ...over) {
  let img = stage.querySelector('img');
  if (!img) { stage.replaceChildren(img = el('img')); }
  if (img.getAttribute('src') !== src) img.src = src;
  img.alt = alt;
  stage.querySelectorAll(':scope > :not(img)').forEach((e) => e.remove());
  stage.append(...over.filter(Boolean));
}
const empty = (stage, text, button) => stage.replaceChildren(el('div', { cls: 'empty' }, el('p', { textContent: text }), button));
const secs = (since) => Math.max(0, Math.round((Date.now() - since) / 1000));
const busy = (text, since) => el('div', { cls: 'busy', role: 'status', textContent: `${text} (${secs(since)} s)` });

// ---------------------------------------------------------------- right side
function plates(readings) {
  const ok = readings.filter((r) => r.status === 'ok'), size = ok.length > 2 ? 'small' : '';
  return ok.map((r) => el('div', { cls: `sign ${size || (ok.length > 1 || r.text.length > 40 ? r.text.length > 110 ? 'small' : 'mid' : '')}` }, el('div', { cls: 'face' },
    el('div', { cls: 't', dir: r.lang === 'ar' ? 'rtl' : 'ltr', lang: r.lang, textContent: r.text }),
    !size && el('div', { cls: 's', textContent: `${LANG[r.lang]} text ${r.object ? 'on a ' + r.object.replaceAll('_', ' ') : 'outside any object'}` }))));
}
const blank = (title, text, button) => el('div', { cls: 'blank' }, el('h2', { textContent: title }), el('p', { cls: 'soft', textContent: text }), button);
const words = (parts) => parts.flatMap(([lang, t], i) => [i ? ' ' : '', el(i || lang === 'ar' ? 'b' : 'span', { lang, dir: 'auto', style: i === 2 ? 'font-weight:400;unicode-bidi:isolate' : 'unicode-bidi:isolate', textContent: t })]);
function objectRows(objects, hover) {
  if (!objects.length) return [el('p', { cls: 'soft', textContent: 'None of the 47 classes were found.' })];
  return objects.map((o, j) => el('div', { cls: 'obj', onmouseenter: hover ? () => { S.hot = j; drawPhoto(); } : null, onmouseleave: hover ? () => { S.hot = -1; drawPhoto(); } : null },
    el('span', { textContent: nice(o.name) }), el('i', {}, el('b', { style: `width:${pct(o.conf)}` })), el('span', { textContent: pct(o.conf) })));
}

// ---------------------------------------------------------------- Photos
const photo = () => S.server.photos.find((p) => p.id === S.photo) || null;
const textBoxes = (r) => r.readings.flatMap((x) => x.boxes);
function drawPhoto() {
  const p = photo(), st = $('stage');
  if (!p) return empty(st, 'Add photos, or drop them here.', el('button', { cls: 'main', textContent: 'Add photos', onclick: () => $('files').click() }));
  const r = p.status === 'done' ? p.result : null;
  show(st, `/photo/${p.id}`, p.name, r && boxes(st, p.w, p.h, r.objects, textBoxes(r), S.hot),
    p.status === 'reading' && busy('Reading', p.since), p.status === 'waiting' && el('div', { cls: 'busy', textContent: 'Waiting for its turn' }));
}
let thumbKey = '';
function drawThumbs() {
  const ps = S.server.photos, key = JSON.stringify([S.photo, ps.map((p) => [p.id, p.status])]);
  if (key === thumbKey) return;
  thumbKey = key;
  const at = $('thumbs').scrollLeft;
  fill('thumbs', ...ps.map((p) => el('button', { cls: p.status === 'done' ? '' : 'wait', 'aria-label': p.name, title: p.name, 'aria-pressed': String(p.id === S.photo), onclick: () => { S.photo = p.id; S.hot = -1; render(); } },
    el('img', { src: `/photo/${p.id}?thumb=1`, alt: '' }), p.status !== 'done' && el('span', { textContent: { reading: 'Reading', waiting: 'Waiting', error: 'Failed' }[p.status] }))));
  $('thumbs').scrollLeft = at;
}
function renderPhotos() {
  const ps = S.server.photos;
  if (!photo()) S.photo = ps.length ? ps[0].id : null;
  const p = photo(), r = p && p.status === 'done' ? p.result : null;
  drawThumbs(); drawPhoto();
  $('remove').disabled = !p || p.status === 'reading';
  $('save').disabled = !ps.some((q) => q.status === 'done');
  setText('sayhead', 'What it says');
  $('say').hidden = false; $('say').disabled = !r;
  const again = (force) => () => post('photos/again', { id: p.id, force });
  if (p && p.status === 'error') {
    fill('plates', blank('Reading failed', p.result.error || 'The text reader stopped.', el('button', { cls: 'plain', textContent: 'Try again', onclick: again(false) })));
  } else if (!r) fill('plates');
  else if (r.status === 'blurry') {
    fill('plates', blank('Too blurry to read', `Sharpness is ${r.sharpness} and the limit is ${r.limit}. Hold the camera still, move closer, and take the photo again.`,
      el('button', { cls: 'plain', textContent: 'Read it anyway', onclick: again(true) })));
  } else if (r.status === 'low_confidence') {
    fill('plates', blank('Text found, but not sure', 'The reading did not reach the confidence limit, so it is not shown or spoken. Move closer and take the photo again.'));
  } else if (r.status === 'no_text') fill('plates', blank('No text found', 'If there is text in this photo, move closer and take it again.'));
  else fill('plates', ...plates(r.readings));
  const sp = S.server.voice.speaking, now = sp && p && sp.key === p.id ? sp.line : -1;
  setText('say', now >= 0 ? 'Stop' : 'Say it');
  if (r) fill('lines', ...r.lines.map((l, j) => el('p', { cls: j === now ? 'now' : '' }, ...words(l))));
  else fill('lines', el('p', { cls: 'soft', textContent: !p ? 'Nothing yet.' : p.status === 'error' ? 'Nothing, because the reading failed.' : 'The answer appears here when the photo is read.' }));
  fill('objects', ...(r ? objectRows(r.objects, true) : []));
  $('facts').hidden = !r;
  if (r) fill('facts', document.createTextNode(`Sharpness ${r.sharpness} (limit ${r.limit}${r.forced ? ', read anyway' : ''}). Read in ${r.seconds} s on ${r.when}. `),
    el('button', { textContent: 'Read again', onclick: again(r.forced) }));
}
async function addFiles(files) {
  let last = null;
  for (const f of files) {
    try {
      const r = await fetch('/api/photos', { method: 'POST', headers: { 'X-Name': encodeURIComponent(f.name) }, body: f }), d = await r.json();
      if (!r.ok) throw new Error(d.error);
      last = last || d.id;
    } catch (e) { note(e.message); }
  }
  if (last) { S.photo = last; go('photos'); }
}

// ---------------------------------------------------------------- Live camera
let looping = false;
async function frames() {
  if (looping) return;
  looping = true;
  let after = 0, url = null;
  try {
    while (S.tab === 'live' && S.server.live.on) {
      const r = await fetch('/api/frame?after=' + after);
      if (r.status !== 200) { await new Promise((ok) => setTimeout(ok, 100)); continue; }
      after = Number(r.headers.get('X-Frame'));
      const b = JSON.parse(r.headers.get('X-Boxes')), next = URL.createObjectURL(await r.blob()), pre = new Image();
      pre.src = next; await pre.decode();                       // picture and boxes change together
      if (S.tab !== 'live' || !S.server.live.on) { URL.revokeObjectURL(next); break; }
      S.frame = b;
      const st = $('stage'), since = S.server.live.since;
      show(st, next, 'Camera picture', boxes(st, b.w, b.h, b.objects, b.texts), since && busy('Reading, hold still', since));
      if (url) URL.revokeObjectURL(url);
      url = next;
      fill('objects', ...objectRows(b.objects, false));
    }
  } catch (e) { note('The camera picture stopped: ' + e.message); }
  looping = false;
  if (url) URL.revokeObjectURL(url);
  S.frame = null;
  if (S.tab === 'live') render();
}
function renderLive() {
  const l = S.server.live, v = S.server.voice, r = l.reading;
  if (l.on) frames();
  if (!l.on) {
    empty($('stage'), l.error || 'The camera is off.');
    fill('objects', el('p', { cls: 'soft', textContent: 'Start the camera to see objects.' }));
  } else if (!S.frame) empty($('stage'), 'Opening the camera');
  setText('camera', l.on ? 'Stop camera' : 'Start camera');
  $('readnow').disabled = !l.on || !!l.since;
  setText('auto', l.auto ? 'Auto-read on' : 'Auto-read off'); $('auto').setAttribute('aria-pressed', String(l.auto));
  $('cam').disabled = l.on;
  const ok = r && r.readings.some((x) => x.status === 'ok');
  if (!r) fill('plates');
  else if (ok) fill('plates', ...plates(r.readings));
  else if (r.status === 'error') fill('plates', blank('Reading failed', r.error || 'The text reader stopped. It starts again at the next reading.'));
  else fill('plates', blank(r.status === 'no_text' ? 'No text found' : 'Cannot read the text', r.status === 'blurry' ? 'The picture is too blurry. Hold the camera still.' : 'Move closer and hold the camera still.'));
  setText('sayhead', 'What it said');
  $('say').hidden = !ok; $('say').disabled = false;
  setText('say', v.speaking && v.speaking.key === 'live' ? 'Stop' : 'Say it');
  fill('lines', ...(v.log.length ? v.log.map(([t, parts]) => el('p', {}, el('time', { textContent: t }), ...words(parts)))
    : [el('p', { cls: 'soft', textContent: 'Sentences appear here while the camera runs.' })]));
  $('facts').hidden = !l.on && !r;
  setText('facts', [l.size && `Camera ${l.size[0]} × ${l.size[1]}.`, r && `Last reading at ${r.when}, ${r.seconds} s.`].filter(Boolean).join(' '));
}

// ---------------------------------------------------------------- How it works (the photo chosen on the Photos screen)
const STEPS = ['Take a photo or camera frame', 'Find the objects', 'Check the picture is sharp', 'Find and read the text', 'Match text to its object', 'Say it'];
const WHY = ['The picture is made smaller if it is very large. The detector then works on a 640-pixel copy.',
  'YOLO26n looks for 47 kinds of object. Each class has its own confidence limit.',
  'The variance of the Laplacian measures sharpness. A photo below the limit is refused.',
  'PaddleOCR reads the picture twice, once for Arabic and once for English.',
  'Each text goes to the smallest object that holds at least 70% of it.',
  'Only text that reaches the confidence limit is spoken. The rest is never read out.'];
function stepOutput(p, r, i) {
  const ok = r.readings.filter((x) => x.status === 'ok'), unsure = r.readings.length - ok.length;
  const about = unsure ? ` ${unsure === 1 ? 'One text is' : unsure + ' texts are'} not sure enough to show.` : '';
  if (i > 2 && r.status === 'blurry') return ['Stopped at step 3, because the photo is too blurry.'];
  return [
    [`Input picture: ${p.w} × ${p.h} pixels`],
    [r.objects.length ? 'Found: ' + r.objects.map((o) => `${o.name.replaceAll('_', ' ')} (${pct(o.conf)})`).join(', ') : 'No object found. Text can still be read.'],
    [`Sharpness ${r.sharpness}. The limit is ${r.limit}, so ${r.sharpness >= r.limit ? 'it continues.' : r.forced ? 'it would stop, but you chose to read it anyway.' : 'it stops here.'}`],
    ok.length ? ['Text: ', ...ok.flatMap((x, j) => [j ? ', ' : '', el('bdi', { textContent: x.text })]), about] : [unsure ? 'Text was found, but the reading is not sure enough.' : 'No text found.'],
    ok.length ? [ok.map((x) => (x.object ? `Text on: ${x.object.replaceAll('_', ' ')}` : 'Text outside every object')).join('. ')] : ['There is no accepted text to match.'],
    r.lines.flatMap((l, j) => [j ? '. ' : '', ...words(l)]),
  ][i];
}
function renderHow() {
  const p = photo() && photo().status === 'done' ? photo() : S.server.photos.find((q) => q.status === 'done');
  fill('steps', ...STEPS.map((t, i) => el('li', {}, el('button', { 'aria-pressed': String(i === S.step), cls: p && p.result.status === 'blurry' && i > 2 ? 'off' : '', onclick: () => { S.step = i; renderHow(); } },
    el('b', { textContent: i + 1 }), el('b', { textContent: t }), i === S.step && el('span', { textContent: WHY[i] })))));
  $('back').disabled = S.step === 0; $('next').disabled = S.step === STEPS.length - 1;
  if (!p) { empty($('howstage'), 'The steps appear when the first photo is read.'); return setText('howout', ''); }
  const r = p.result, i = S.step;
  show($('howstage'), `/photo/${p.id}`, p.name, boxes($('howstage'), p.w, p.h, i === 1 || i > 3 ? r.objects : [], i > 2 ? textBoxes(r) : []));
  fill('howout', ...stepOutput(p, r, i).map((x) => (typeof x === 'string' ? document.createTextNode(x) : x)));
}

// ---------------------------------------------------------------- Results
async function renderResults() {
  if (!S.classes) {
    try { S.classes = (await (await fetch('/api/results')).json()).classes; } catch { return note('The results file could not be opened.'); }
  }
  fill('bars', ...S.classes.slice(0, S.all ? undefined : 15).map(([name, v, ok]) => el('div', { cls: ok ? 'b ok' : 'b' },
    el('span', { textContent: name }), el('i', {}, el('b', { style: `width:${v * 100}%` })), el('span', { textContent: v.toFixed(3) }))));
  setText('allbars', S.all ? 'Show the best 15' : `Show all ${S.classes.length} measured classes`);
}

// ---------------------------------------------------------------- all screens
function render() {
  const s = S.server;
  if (!s) return;
  if (s.phase !== 'ready') {
    setText('loading', s.phase === 'error' ? `The program could not start. ${s.message}. Details are in gui.log in the desktop_app folder.` : s.message);
    $('loading').className = s.phase === 'error' ? '' : 'busy';
    return;
  }
  $('welcome').hidden = true; $('program').hidden = false;
  document.querySelectorAll('nav button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tab === S.tab)));
  const view = S.tab === 'live' || S.tab === 'photos';
  $('view').hidden = !view; $('how').hidden = S.tab !== 'how'; $('results').hidden = S.tab !== 'results';
  $('photobar').hidden = S.tab !== 'photos'; $('livebar').hidden = S.tab !== 'live';
  setText('voice', s.voice.on ? 'Voice on' : 'Voice off'); $('voice').setAttribute('aria-pressed', String(s.voice.on));
  if (S.tab === 'photos') renderPhotos(); else if (S.tab === 'live') renderLive(); else if (S.tab === 'how') renderHow(); else renderResults();
}
function go(tab) {
  if (S.tab === 'live' && tab !== 'live' && S.server.live.on) post('live/stop');   // the camera is only on while it is shown
  if (S.tab !== tab) $('stage').replaceChildren();
  S.tab = tab; S.hot = -1; render();
}
function look(v) {
  document.documentElement.dataset.look = v; setText('look', v === 'dark' ? 'Light view' : 'Dark view');
}
look('light');
$('look').onclick = () => look(document.documentElement.dataset.look === 'dark' ? 'light' : 'dark');
document.querySelectorAll('nav button').forEach((b) => { b.onclick = () => go(b.dataset.tab); });
$('voice').onclick = () => post('voice', { on: !S.server.voice.on });
$('add').onclick = () => $('files').click();
$('files').onchange = () => { addFiles([...$('files').files]); $('files').value = ''; };
$('remove').onclick = () => { const id = S.photo, i = S.server.photos.findIndex((p) => p.id === id), n = S.server.photos[i + 1] || S.server.photos[i - 1]; S.photo = n ? n.id : null; post('photos/remove', { id }); };
$('save').onclick = async () => { const d = await post('save'); if (d) note(`Saved ${d.count} ${d.count === 1 ? 'photo' : 'photos'} in ${d.folder}`); };
$('say').onclick = () => { const sp = S.server.voice.speaking, id = S.tab === 'live' ? 'live' : S.photo; post(sp && sp.key === id ? 'say/stop' : 'say', { id }); };
$('camera').onclick = () => post(S.server.live.on ? 'live/stop' : 'live/start', { cam: $('cam').value });
$('readnow').onclick = () => post('live/read');
$('auto').onclick = () => post('live/auto', { on: !S.server.live.auto });
$('back').onclick = () => { S.step--; renderHow(); };
$('next').onclick = () => { S.step++; renderHow(); };
$('allbars').onclick = () => { S.all = !S.all; renderResults(); };
addEventListener('keydown', (e) => {
  if (e.code === 'Space' && S.tab === 'live' && S.server.live.on && e.target.tagName !== 'SELECT') { e.preventDefault(); if (!S.server.live.since) post('live/read'); }
});
addEventListener('resize', () => { if (S.tab !== 'live') render(); });
let drags = 0;
addEventListener('dragenter', (e) => { if (S.server?.phase === 'ready' && e.dataTransfer.types.includes('Files')) { drags++; $('drop').hidden = false; } });
addEventListener('dragleave', () => { drags = Math.max(0, drags - 1); if (!drags) $('drop').hidden = true; });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); drags = 0; $('drop').hidden = true; if (S.server?.phase === 'ready') addFiles([...e.dataTransfer.files]); });
setInterval(() => { if (S.tab === 'photos' && S.server?.phase === 'ready' && photo()?.status === 'reading') drawPhoto(); }, 1000);

const events = new EventSource('/api/events');
events.onmessage = (e) => {
  const first = S.server?.phase !== 'ready';
  S.server = JSON.parse(e.data); render();
  if (first && S.server.phase === 'ready') {
    $('cam').value = String(S.server.live.cam);
    if (S.server.voice.error) note('The Windows voice did not start, so sentences are only shown.');
    else if (!S.server.voice.langs.includes('ar')) note('Windows has no Arabic voice installed, so Arabic text is shown but not spoken.');
  }
};
events.onerror = () => { if (S.server) note('The program was closed. Close this window and start it again.'); };

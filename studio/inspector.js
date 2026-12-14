'use strict';

const el = id => document.getElementById(id);
const pct = value => (value * 100).toFixed(1) + '%';
const number = n => String(n).padStart(2, '0');
function node(tag, text, cls) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

function facts(target, rows) {
  target.replaceChildren();
  for (const [label, value] of rows) {
    target.append(node('dt', label), node('dd', value));
  }
}

function button(label, action) {
  const item = node('button');
  item.type = 'button';
  item.setAttribute('aria-label', label);
  item.addEventListener('click', action);
  return item;
}

function bounds(item, [l, t, r, b], w, h) {
  Object.assign(item.style, {
    left: l / w * 100 + '%', top: t / h * 100 + '%',
    width: (r - l) / w * 100 + '%', height: (b - t) / h * 100 + '%',
  });
}

function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  el('theme').setAttribute('aria-pressed', String(dark));
  try { localStorage.setItem('atlas-theme', document.documentElement.dataset.theme); } catch {}
}
try { setTheme(localStorage.getItem('atlas-theme') === 'dark'); } catch {}
el('theme').onclick = () => setTheme(document.documentElement.dataset.theme !== 'dark');
function route() {
  const study = location.hash === '#study';
  el('study').hidden = !study;
  el('inspector').hidden = study;
  el(study ? 'inspectLink' : 'studyLink').removeAttribute('aria-current');
  el(study ? 'studyLink' : 'inspectLink').setAttribute('aria-current', 'page');
  document.title = 'Equine Atlas · ' + (study ? 'Model study' : 'Breed inspector');
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);
route();

let current;
let chosen = 0;
let uploadUrl;
let server;
const cutoff = () => el('cutoff').valueAsNumber / 100;
function decide() {
  const value = cutoff();
  el('percent').value = Math.round(value * 100) + '%';
  el('cutoff').style.setProperty('--value', el('percent').value);
  if (!current.horses.length) return;
  const review = current.horses[chosen].top3[0].score < value;
  el('verdict').textContent = review ? 'Review' : 'Accepted';
  el('verdict').classList.toggle('review', review);
}
el('cutoff').oninput = decide;

function select(index) {
  chosen = index;
  const total = current.horses.length;
  const horse = current.horses[index];
  el('selection').hidden = !horse;
  el('none').hidden = !!horse;
  el('which').textContent = total ? number(index + 1) + ' / ' + number(total) : '00';
  if (!horse) return;
  for (const group of [el('subjects'), el('boxes')]) {
    [...group.children].forEach((child, i) => child.setAttribute('aria-pressed', String(i === index)));
  }
  const row = el('subjects');
  const thumb = row.children[index];
  if (row.scrollWidth > row.clientWidth) {
    row.scrollLeft = thumb.offsetLeft - row.offsetLeft - (row.clientWidth - thumb.offsetWidth) / 2;
  }
  el('leader').textContent = horse.top3[0].breed;
  el('detection').textContent = pct(horse.detection_score);
  const [l, t, r, b] = horse.box_xyxy;
  el('size').textContent = (r - l) + ' × ' + (b - t) + ' px';
  el('ranks').replaceChildren();
  for (const {breed, score} of horse.top3) {
    const rank = node('div', null, 'rank');
    const line = node('div', null, 'line');
    line.append(node('span', breed), node('span', pct(score)));
    const track = node('div', null, 'track');
    const fill = node('div');
    fill.style.width = pct(score);
    track.append(fill);
    rank.append(line, track);
    el('ranks').append(rank);
  }
  decide();
}

function regions(url) {
  const {width, height, horses} = current;
  el('boxes').replaceChildren();
  el('subjects').replaceChildren();
  el('count').textContent = horses.length + (horses.length === 1 ? ' horse detected' : ' horses detected');
  const pins = [];
  horses.forEach((horse, i) => {
    const act = () => select(i);
    const label = 'Horse ' + (i + 1);
    const [l, t, r, b] = horse.box_xyxy;
    const box = button(label, act);
    box.className = 'box';
    bounds(box, horse.box_xyxy, width, height);
    // Prefer the midpoint, then move to a free part of the top edge in crowded scenes.
    const pin = [.5, .25, .75, .1, .9].find(fraction => {
      const x = (l + fraction * (r - l)) / width;
      return !pins.some(p => Math.abs(p.x - x) < .085 && Math.abs(p.y - t / height) < .1);
    }) ?? .5;
    pins.push({x: (l + pin * (r - l)) / width, y: t / height});
    box.style.setProperty('--pin', pin * 100 + '%');
    box.classList.toggle('inside', t / height < .16);
    box.append(node('span', number(i + 1)));
    el('boxes').append(box);

    const thumb = button(label, act);
    const image = node('img');
    image.alt = '';
    image.src = url;
    const side = Math.min(r - l, b - t);
    const x = (l + r - side) / 2, y = (t + b - side) / 2;
    bounds(image, [-x, -y, width - x, height - y], side, side);
    thumb.append(image, node('span', number(i + 1)));
    el('subjects').append(thumb);
  });
  select(0);
}

function show(report, url, sampleIndex) {
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = sampleIndex == null ? url : null;
  current = report;
  el('photo').src = url;
  el('photo').alt = uploadUrl ? 'Local photo for analysis' : descriptions[sampleIndex];
  el('stage').style.maxWidth = 'min(100%, ' + 580 * report.width / report.height + 'px)';
  el('filename').textContent = report.source;
  el('dims').textContent = report.width + ' × ' + report.height + ' px';
  el('source').textContent = uploadUrl ? 'Local · ' + report.pipeline_ms.toFixed(1) + ' ms' : 'Recorded sample';
  [...el('samples').children].forEach((item, i) => item.setAttribute('aria-pressed', String(i === sampleIndex)));
  const model = report.model;
  const profile = model.classifier_sha256 === atlas.model.classifier_sha256
    ? 'Grouped · 10 epochs' : model.split_sha256 ? 'Split-bound checkpoint' : 'Local checkpoint';
  facts(el('spec'), [
    ['Classifier', profile], ['Detector', model.detector], ['Runtime', model.runtime],
    ['Detector cutoff', pct(report.confidence)], ['Overlap cutoff', pct(report.iou)],
    ['Classifier SHA-256', model.classifier_sha256], ['Detector SHA-256', model.detector_sha256],
    ['Split SHA-256', model.split_sha256 || 'Not recorded'],
  ]);
  el('feedback').textContent = '';
  regions(url);
}

const descriptions = ['Herd in a mountain pasture', 'Single horse', 'Seven-photo composite'];
atlas.samples.forEach((sample, i) => {
  const url = 'photos/' + sample.source;
  const choice = button(descriptions[i], () => show({...sample, model: atlas.model}, url, i));
  const image = node('img');
  image.src = url;
  image.alt = '';
  choice.title = descriptions[i];
  choice.append(image);
  el('samples').append(choice);
});
el('samples').firstElementChild.click();

el('subjects').onkeydown = event => {
  if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  event.preventDefault();
  const n = current.horses.length;
  select((chosen + (event.key === 'ArrowRight' ? 1 : -1) + n) % n);
  el('subjects').children[chosen].focus();
};
el('overlays').onclick = () => {
  el('boxes').hidden = !el('boxes').hidden;
  el('overlays').setAttribute('aria-pressed', String(!el('boxes').hidden));
};
el('stage').onclick = event => {
  if (event.target.closest('button') || el('boxes').hidden) return;
  const rect = el('stage').getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width * current.width;
  const y = (event.clientY - rect.top) / rect.height * current.height;
  const matches = [];
  current.horses.forEach(({box_xyxy: [l, t, r, b]}, i) => {
    if (l <= x && x < r && t <= y && y < b) matches.push(i);
  });
  if (matches.length) select(matches[(matches.indexOf(chosen) + 1) % matches.length]);
};
el('save').onclick = () => {
  const abstain = cutoff();
  const horses = current.horses.map(h => ({
    ...h, breed: h.top3[0].score >= abstain ? h.top3[0].breed : null,
  }));
  const result = {...current, abstain, horses, recorded_sample: !uploadUrl};
  const link = node('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'}));
  link.download = 'breed-predictions.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};

// Only a local service with the expected limits may receive user images.
async function connect() {
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname)) return;
  try {
    const health = await fetch('/api/health', {redirect: 'error'}).then(r => r.json());
    if (health.status === 'ready' && health.limits?.media_types && health.model) {
      server = health;
      el('service').textContent = 'Local inference';
      el('service').classList.add('online');
      el('open').title = 'JPEG, PNG or WebP · Up to 10 MiB and 16 megapixels';
    }
  } catch { /* Static copies have no model service. */ }
}
connect();
el('open').onclick = () => server ? el('file').click() : el('help').showModal();
let busy = false;
async function upload(file) {
  if (!server) return el('help').showModal();
  if (busy || !file) return;
  busy = true;
  const controls = [el('open'), el('save'), ...el('samples').children];
  controls.forEach(control => { control.disabled = true; });
  const status = el('feedback');
  try {
    if (!server.limits.media_types.includes(file.type) || file.size > server.limits.max_bytes) {
      throw new Error('Choose a JPEG, PNG or WebP photo up to 10 MiB.');
    }
    status.textContent = 'Analyzing on this computer…';
    const response = await fetch('/api/analyze', {
      method: 'POST', body: file, redirect: 'error', signal: AbortSignal.timeout(60000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Could not process the photo.');
    const url = URL.createObjectURL(file);
    const check = new Image();
    check.src = url;
    try {
      await check.decode();
      if (check.naturalWidth !== result.width || check.naturalHeight !== result.height) {
        throw new Error('Browser and server image dimensions differ. Try a re-saved copy.');
      }
    } catch (error) {
      URL.revokeObjectURL(url);
      throw error;
    }
    show({...result, source: file.name}, url);
    status.textContent = 'Analysis complete. ' + el('count').textContent + '.';
  } catch (error) {
    status.textContent = error.message + ' Keeping the previous result.';
  } finally {
    busy = false;
    controls.forEach(control => { control.disabled = false; });
  }
}
el('file').onchange = event => {
  const file = event.target.files[0];
  event.target.value = '';
  upload(file);
};
el('frame').ondragover = event => {
  event.preventDefault();
  el('frame').classList.add('over');
};
el('frame').ondragleave = () => el('frame').classList.remove('over');
el('frame').ondrop = event => {
  event.preventDefault();
  el('frame').classList.remove('over');
  upload(event.dataTransfer.files[0]);
};

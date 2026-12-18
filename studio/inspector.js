'use strict';

const el = id => document.getElementById(id);
const pct = value => (value * 100).toFixed(1) + '%';
const points = value => (value >= 0 ? '+' : '−') + Math.abs(value * 100).toFixed(1) + ' points';
const number = n => String(n).padStart(2, '0');
const roman = i => ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'][i] || String(i + 1);
const stillness = window.matchMedia('(prefers-reduced-motion: reduce)');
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

// One polite region, updated after input settles, so sliders and quick selections do not flood screen readers.
let announceTimer;
function announce(text, delay = 700) {
  clearTimeout(announceTimer);
  announceTimer = setTimeout(() => { el('announce').textContent = text; }, delay);
}

// The early theme.js already set data-theme from the stored choice or the system setting.
function setTheme(dark, remember) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  el('theme').setAttribute('aria-pressed', String(dark));
  el('theme').title = dark ? 'Read by daylight (light theme)' : 'Read by lamplight (dark theme)';
  if (remember) {
    try { localStorage.setItem('atlas-theme', document.documentElement.dataset.theme); } catch {}
  }
}
setTheme(document.documentElement.dataset.theme === 'dark', false);
document.addEventListener('atlas-theme', () => setTheme(document.documentElement.dataset.theme === 'dark', false));
el('theme').onclick = () => setTheme(document.documentElement.dataset.theme !== 'dark', true);

// #study shows the study; #inspector and the bare address (also after Back) show the Inspector.
// Other fragments, such as the skip link's #main, keep the current view.
let view;
function route() {
  const hash = location.hash;
  const toInspector = hash === '' || hash === '#' || hash === '#inspector';
  const next = hash === '#study' ? 'study' : toInspector || !view ? 'inspector' : view;
  if (next === view) return;
  const study = next === 'study';
  el('study').hidden = !study;
  el('inspector').hidden = study;
  el(study ? 'inspectLink' : 'studyLink').removeAttribute('aria-current');
  el(study ? 'studyLink' : 'inspectLink').setAttribute('aria-current', 'page');
  document.title = 'Equine Atlas · ' + (study ? 'Model study' : 'Breed inspector');
  if (view) window.scrollTo(0, 0);
  view = next;
}
window.addEventListener('hashchange', route);
route();
document.querySelector('.skip').addEventListener('click', event => {
  event.preventDefault();
  el('main').focus();
  el('main').scrollIntoView();
});
setTimeout(() => document.body.classList.remove('opening'), stillness.matches ? 0 : 1600);

let current;
let chosen = 0;
let uploadUrl;
let server;
let home = 'subjects';
let zoomed = false;
const cutoff = () => el('cutoff').valueAsNumber / 100;
const below = horse => horse.top3[0].score < cutoff();

function decide() {
  const value = cutoff();
  el('percent').value = pct(value);
  el('cutoff').setAttribute('aria-valuetext', pct(value));
  el('cutoff').style.setProperty('--value', value * 100 + '%');
  el('ranks').style.setProperty('--cut', value * 100 + '%');
  el('marginLabel').textContent = 'Margin to the ' + pct(value) + ' cutoff';
  const horses = current ? current.horses : [];
  if (!horses.length) {
    el('tally').textContent = '';
    return;
  }
  const flags = horses.map(below);
  const flagged = flags.filter(Boolean).length;
  for (const group of [el('subjects'), el('boxes')]) {
    [...group.children].forEach((child, i) => {
      child.classList.toggle('below', flags[i]);
      child.setAttribute('aria-label', 'Horse ' + (i + 1) + (flags[i] ? ', below the cutoff' : ''));
    });
  }
  [...el('tags').children].forEach((tag, i) => tag.classList.toggle('below', flags[i]));
  el('tally').classList.toggle('flagged', flagged > 0);
  el('tally').textContent = flagged
    ? flagged + ' of ' + horses.length + ' below the ' + pct(value) + ' cutoff · marked for review'
    : (horses.length === 1 ? 'At or above the ' : 'All ' + horses.length + ' at or above the ') + pct(value) + ' cutoff';
  const score = horses[chosen].top3[0].score;
  const review = score < value;
  el('verdict').textContent = review ? 'Review' : 'Accepted';
  el('verdict').classList.toggle('review', review);
  el('margin').textContent = points(score - value);
  el('margin').className = review ? 'short' : 'clear';
  return flagged;
}
el('cutoff').oninput = () => {
  const flagged = decide();
  if (!current || !current.horses.length) return;
  announce('Crop review cutoff ' + pct(cutoff()) + '. Figure ' + (chosen + 1) + ': ' +
    el('verdict').textContent + '. ' + flagged + ' of ' + current.horses.length + ' for review.');
};

function rove() {
  for (const group of [el('subjects'), el('boxes')]) {
    [...group.children].forEach((child, i) => { child.tabIndex = group.id === home && i === chosen ? 0 : -1; });
  }
}

function centerFigure() {
  if (!zoomed || !current.horses[chosen]) return;
  const frame = el('frame');
  const stage = el('stage');
  const [l, , r] = current.horses[chosen].box_xyxy;
  // offsetLeft measures from the frame (the stage's offset parent), so the frame padding and stage margin count.
  const x = stage.offsetLeft + (l + r) / 2 / current.width * stage.offsetWidth;
  frame.scrollTo({left: x - frame.clientWidth / 2, behavior: stillness.matches ? 'auto' : 'smooth'});
}

function select(index, focus) {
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
  [...el('tags').children].forEach((tag, i) => tag.classList.toggle('chosen', i === index));
  rove();
  const row = el('subjects');
  const thumb = row.children[index];
  if (row.scrollWidth > row.clientWidth) {
    row.scrollLeft = thumb.offsetLeft - row.offsetLeft - (row.clientWidth - thumb.offsetWidth) / 2;
  }
  const [first, second] = horse.top3;
  el('figNo').textContent = 'Fig. ' + number(index + 1);
  el('leader').textContent = first.breed;
  el('leadScore').textContent = pct(first.score);
  el('runnerUp').textContent = second ? 'Lead over ' + second.breed : 'Lead over runner-up';
  el('lead').textContent = second ? points(first.score - second.score) : '—';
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
  const panel = el('selection');
  if (!stillness.matches) {
    panel.classList.remove('swap');
    void panel.offsetWidth;
    panel.classList.add('swap');
  }
  centerFigure();
  if (focus) el(focus).children[index].focus({preventScroll: zoomed && focus === 'boxes'});
}

function regions(url) {
  const {width, height, horses} = current;
  el('boxes').replaceChildren();
  el('tags').replaceChildren();
  el('subjects').replaceChildren();
  el('count').textContent = horses.length + (horses.length === 1 ? ' horse detected' : ' horses detected');
  const pins = [];
  // Smaller boxes sit above larger ones so every figure on a crowded plate can be pointed at.
  const order = horses.map((h, i) => i).sort((a, c) => {
    const area = ([l, t, r, b]) => (r - l) * (b - t);
    return area(horses[c].box_xyxy) - area(horses[a].box_xyxy);
  });
  horses.forEach((horse, i) => {
    const label = 'Horse ' + (i + 1);
    const [l, t, r, b] = horse.box_xyxy;
    const box = button(label, () => { home = 'boxes'; select(i); });
    box.className = 'box';
    bounds(box, horse.box_xyxy, width, height);
    // Prefer the midpoint, then move to a free part of the top edge in crowded scenes.
    const pin = [.5, .25, .75, .1, .9].find(fraction => {
      const x = (l + fraction * (r - l)) / width;
      return !pins.some(p => Math.abs(p.x - x) < .085 && Math.abs(p.y - t / height) < .1);
    }) ?? .5;
    pins.push({x: (l + pin * (r - l)) / width, y: t / height});
    box.style.setProperty('--i', i);
    box.style.zIndex = order.indexOf(i) + 1;
    el('boxes').append(box);
    // Figure numbers live in their own layer so no frame can cover them; the buttons carry the names.
    const tag = node('span', number(i + 1), 'tag');
    tag.append(node('i', '↓'));
    tag.classList.toggle('inside', t / height < .16);
    tag.style.left = (l + pin * (r - l)) / width * 100 + '%';
    tag.style.top = t / height * 100 + '%';
    tag.style.setProperty('--i', i);
    tag.addEventListener('click', event => {
      event.stopPropagation();
      home = 'boxes';
      select(i);
    });
    for (const target of [box, tag]) {
      target.addEventListener('pointerenter', () => { box.classList.add('hover'); tag.classList.add('hover'); });
      target.addEventListener('pointerleave', () => { box.classList.remove('hover'); tag.classList.remove('hover'); });
    }
    el('tags').append(tag);

    const thumb = button(label, () => { home = 'subjects'; select(i); });
    const image = node('img');
    image.alt = '';
    image.src = url;
    const side = Math.min(r - l, b - t);
    const x = (l + r - side) / 2, y = (t + b - side) / 2;
    bounds(image, [-x, -y, width - x, height - y], side, side);
    const mark = node('span', number(i + 1));
    mark.append(node('i', '↓'));
    mark.lastChild.setAttribute('aria-hidden', 'true');
    thumb.append(image, mark);
    el('subjects').append(thumb);
  });
  select(0);
}

function onArrows(event) {
  const steps = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1};
  const n = current.horses.length;
  if (!n) return;
  let next;
  if (event.key in steps) next = (chosen + steps[event.key] + n) % n;
  else if (event.key === 'Home') next = 0;
  else if (event.key === 'End') next = n - 1;
  else return;
  event.preventDefault();
  home = event.currentTarget.id;
  select(next, home);
}
el('subjects').onkeydown = onArrows;
el('boxes').onkeydown = onArrows;

// Very wide photos become a thin strip on a phone: offer an enlarged plate that pans inside its frame.
// Only the single-column layout offers it; on wider screens the whole plate stays in view.
const narrow = window.matchMedia('(max-width: 860px)');
function fit() {
  if (!current) return;
  const {width, height} = current;
  const frame = el('frame');
  const style = getComputedStyle(frame);
  const room = frame.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  const shown = Math.min(room, 580 * width / height) * height / width;
  const useful = narrow.matches && shown < 150 && height > shown * 1.25;
  if (!useful) zoomed = false;
  el('zoom').hidden = !useful;
  el('zoom').setAttribute('aria-pressed', String(zoomed));
  frame.classList.toggle('zoomed', zoomed);
  el('panHint').hidden = !zoomed;
  // While enlarged the frame scrolls, so it takes a tab stop of its own and pans with the arrow keys.
  if (zoomed) {
    frame.tabIndex = 0;
    frame.setAttribute('role', 'region');
    frame.setAttribute('aria-label', 'Enlarged plate');
    frame.setAttribute('aria-describedby', 'panHint');
  } else {
    for (const name of ['tabindex', 'role', 'aria-label', 'aria-describedby']) frame.removeAttribute(name);
  }
  const stage = el('stage');
  if (zoomed) {
    const tall = Math.min(240, height);
    stage.style.maxWidth = 'none';
    stage.style.width = tall * width / height + 'px';
  } else {
    stage.style.width = '';
    stage.style.maxWidth = 'min(100%, ' + 580 * width / height + 'px)';
    frame.scrollLeft = 0;
  }
}
el('zoom').onclick = () => {
  zoomed = !zoomed;
  fit();
  centerFigure();
};
let fitTimer;
window.addEventListener('resize', () => {
  clearTimeout(fitTimer);
  fitTimer = setTimeout(fit, 120);
});

function notify(state, text) {
  const status = el('feedback');
  status.dataset.state = state === 'busy' || state === 'ok' ? state : '';
  status.textContent = status.dataset.state ? text : '';
  el('failure').textContent = state === 'error' ? text : '';
  el('frame').classList.toggle('busy', state === 'busy');
  el('frame').setAttribute('aria-busy', String(state === 'busy'));
}

function show(report, url, sampleIndex) {
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = sampleIndex == null ? url : null;
  current = report;
  el('photo').src = url;
  el('photo').alt = uploadUrl ? 'Local photo for analysis' : descriptions[sampleIndex];
  el('plateNo').textContent = uploadUrl ? 'Local plate' : 'Plate ' + roman(sampleIndex);
  el('plateName').textContent = uploadUrl ? 'Your photo' : descriptions[sampleIndex];
  el('plateMark').textContent = uploadUrl ? 'Local' : 'Pl. ' + roman(sampleIndex);
  fit();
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
  notify('');
  home = 'subjects';
  regions(url);
}

const descriptions = ['Herd in a mountain pasture', 'Single horse', 'Seven-photo composite'];
atlas.samples.forEach((sample, i) => {
  const url = 'photos/' + sample.source;
  const choice = button(descriptions[i], () => show({...sample, model: atlas.model}, url, i));
  // The visible caption names the plate, so it also serves as the accessible name.
  choice.removeAttribute('aria-label');
  const image = node('img');
  image.src = url;
  image.alt = '';
  const text = node('span', null, 'plate-text');
  const count = sample.horses.length;
  text.append(node('span', 'Plate ' + roman(i), 'plate-no'), node('span', descriptions[i], 'plate-desc'),
    node('span', count + (count === 1 ? ' horse' : ' horses'), 'plate-count'));
  choice.append(image, text);
  el('samples').append(choice);
});
el('samples').firstElementChild.click();

el('overlays').onclick = () => {
  el('boxes').hidden = !el('boxes').hidden;
  el('tags').hidden = el('boxes').hidden;
  el('overlays').setAttribute('aria-pressed', String(!el('boxes').hidden));
  if (el('boxes').hidden) {
    home = 'subjects';
    rove();
  }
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
      el('service').title = 'Photos are analyzed by the service on this computer';
      el('open').classList.replace('quiet', 'solid');
      el('openNote').textContent = 'JPEG, PNG or WebP';
      el('open').title = 'JPEG, PNG or WebP · Up to 10 MiB and 16 megapixels';
      el('modeKicker').textContent = 'Plates · local inference';
      el('lede').textContent = 'Open a photo or drop one on the plate. Uploads stay on this computer and are processed in memory. The recorded plates are still available.';
      el('platesTitle').textContent = 'Recorded plates';
    }
  } catch { /* Static copies have no model service. */ }
}
connect();
el('open').onclick = () => server ? el('file').click() : el('help').showModal();
for (const copy of document.querySelectorAll('#help .copy')) {
  copy.onclick = async () => {
    const code = el(copy.dataset.copy);
    let done = false;
    try {
      await navigator.clipboard.writeText(code.textContent);
      done = true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
    }
    copy.textContent = done ? 'Copied' : 'Selected';
    el('copied').textContent = done ? 'Command copied.' : 'Command selected. Press Control or Command and C to copy.';
    setTimeout(() => { copy.textContent = 'Copy'; }, 2400);
  };
}
let busy = false;
async function upload(file) {
  if (!server) return el('help').showModal();
  if (busy || !file) return;
  busy = true;
  const controls = [el('open'), el('save'), ...el('samples').children];
  controls.forEach(control => { control.disabled = true; });
  try {
    if (!server.limits.media_types.includes(file.type) || file.size > server.limits.max_bytes) {
      throw new Error('Choose a JPEG, PNG or WebP photo up to 10 MiB.');
    }
    notify('busy', 'Analyzing on this computer…');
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
    notify('ok', 'Analysis complete. ' + el('count').textContent + '.');
  } catch (error) {
    notify('error', error.message + ' Keeping the previous result.');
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

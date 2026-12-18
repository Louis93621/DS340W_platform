'use strict';

function displayStudy(version) {
  const {summary, calibration, crops} = atlas[version];
  for (const control of el('models').children) {
    control.setAttribute('aria-pressed', String(control.id === version));
    control.onclick = () => displayStudy(control.id);
  }
  for (const target of ['matrix', 'metrics', 'key']) el(target).replaceChildren();
  const records = calibration.test.predictions;
  const classes = summary.classes;
  const short = ['AT', 'AP', 'AR', 'FR', 'OT', 'PE', 'VH'];
  const policy = el('policyRange');
  let filter = 'all';
  let selectedCell;
  const features = [
    ['Whole-image top 1', pct(summary.top1), 'The image label is the first choice'],
    ['Whole-image top 3', pct(summary.top3), 'The image label is among the top three'],
    ['Macro F1', summary.macro_f1.toFixed(3), 'F1 averaged over the seven breeds'],
    ['Top crop matches', crops.pipeline_correct + ' / ' + crops.n, 'The horse crop with the highest detection score agrees with the image label'],
  ];
  for (const [label, value, note] of features) {
    const metric = node('div');
    metric.append(node('span', label, 'metric-label'), node('b', value), node('span', note, 'metric-note'));
    el('metrics').append(metric);
  }
  el('fit').textContent = 'Temperature ' + calibration.temperature.toFixed(3) +
    ' and the original cutoff were fitted on ' + calibration.validation.n +
    ' validation photos. Explore coverage on the held-out whole images below.';
  el('cropNote').textContent = 'The horse crop with the highest detection score changed ' + crops.changed +
    ' predictions, correcting ' + crops.corrected + ' and introducing ' + crops.regressed + ' new errors' +
    '. In ' + crops.ambiguous + ' photos the detector found multiple candidates for a single image label.';

  function showRecord(row) {
    const crop = row.crop;
    el('detailTitle').textContent = row.image;
    el('original').src = 'photos/' + row.image;
    el('original').alt = 'Test photo labeled ' + row.expected;
    el('crop').hidden = !crop.box_xyxy;
    el('cropKey').hidden = !crop.box_xyxy;
    if (crop.box_xyxy) bounds(el('crop'), crop.box_xyxy, crop.width, crop.height);
    facts(el('facts'), [
      ['Image label', row.expected],
      ['Whole image', row.predicted],
      ['Raw → calibrated', pct(crop.whole_score) + ' → ' + pct(row.confidence)],
      ['Current policy', row.confidence >= policy.valueAsNumber ? 'Accepted' : 'Review'],
      ['Detected horses', crop.n_detections],
      ['Top crop', crop.crop_breed || 'No detection'],
      ['Crop score · raw', crop.crop_score == null ? '—' : pct(crop.crop_score)],
      ['Detector score', crop.detection_score == null ? '—' : pct(crop.detection_score)],
    ]);
    el('detail').showModal();
  }
  function empty() {
    const notes = {
      all: 'This run holds no test photos.',
      mistakes: 'No incorrect whole-image predictions in this run.',
      changed: 'The crop with the highest detection score changed no predictions in this run.',
      review: 'No photo falls below the ' + pct(policy.valueAsNumber) + ' whole-image cutoff. All are accepted.',
      cell: 'No photos in this cell.',
    };
    return node('p', notes[filter], 'empty');
  }
  function list() {
    const choices = {
      all: () => true, mistakes: row => !row.correct, changed: row => row.crop.changed,
      review: row => row.confidence < policy.valueAsNumber,
      cell: row => row.expected === selectedCell[0] && row.predicted === selectedCell[1],
    };
    const matching = records.filter(choices[filter]);
    for (const option of document.querySelectorAll('.records-head button')) {
      option.setAttribute('aria-pressed', String(option.id === filter));
      option.onclick = () => { filter = option.id; list(); };
    }
    for (const cell of el('matrix').querySelectorAll('button')) {
      cell.setAttribute('aria-pressed', String(filter === 'cell' && cell === selectedCell[2]));
    }
    const name = filter === 'cell' ? selectedCell[0] + ' → ' + selectedCell[1] : 'Test photos';
    el('recordCount').textContent = name + ' (' + matching.length + ')';
    const gallery = el('records');
    gallery.replaceChildren();
    for (const row of matching) {
      const item = button(row.image + ' labeled ' + row.expected + ', predicted ' + row.predicted, () => showRecord(row));
      const image = node('img');
      image.alt = '';
      image.loading = 'lazy';
      image.src = 'photos/' + row.image;
      const result = row.correct
        ? node('span', 'Correct', 'outcome right')
        : node('span', 'Wrong: ' + row.predicted, 'outcome wrong');
      item.append(image, node('b', row.expected), result, node('span', pct(row.confidence) + ' calibrated', 'score'));
      gallery.append(item);
    }
    if (!matching.length) gallery.append(empty());
  }

  const corner = el('matrix').createTHead();
  const axis = corner.insertRow();
  axis.className = 'axis';
  const down = node('th', 'Label ↓', 'down');
  down.rowSpan = 2;
  down.scope = 'col';
  axis.append(down);
  const across = node('th', 'Predicted →');
  across.colSpan = classes.length;
  across.scope = 'colgroup';
  axis.append(across);
  const headings = corner.insertRow();
  classes.forEach((name, i) => {
    const header = node('th', short[i]);
    header.scope = 'col';
    header.title = name;
    headings.append(header);
    el('key').append(node('span', short[i] + ' · ' + name));
  });
  const body = el('matrix').createTBody();
  summary.confusion_matrix.forEach((values, i) => {
    const row = body.insertRow();
    const label = node('th', short[i]);
    label.scope = 'row';
    label.title = classes[i];
    row.append(label);
    values.forEach((count, j) => {
      const cell = row.insertCell();
      cell.className = i === j ? 'diagonal' : count ? 'confused' : 'zero';
      if (!count) {
        cell.textContent = '0';
        return;
      }
      const name = classes[i] + ' predicted as ' + classes[j] + ' (' + count + ')';
      const select = button(name, () => {
        filter = 'cell';
        selectedCell = [classes[i], classes[j], select];
        list();
        el('recordCount').scrollIntoView({block: 'center', behavior: stillness.matches ? 'auto' : 'smooth'});
        el('recordCount').tabIndex = -1;
        el('recordCount').focus({preventScroll: true});
      });
      select.title = name;
      select.textContent = count;
      if (i === j) select.className = 'hit';
      cell.append(select);
    });
  });

  function updateRisk(speak) {
    const value = policy.valueAsNumber;
    const kept = records.filter(row => row.confidence >= value);
    const errors = kept.filter(row => !row.correct).length;
    const deferred = records.length - kept.length;
    policy.style.setProperty('--value', value * 100 + '%');
    policy.setAttribute('aria-valuetext', pct(value));
    el('limit').value = pct(value);
    const risk = el('risk');
    risk.replaceChildren();
    for (const [count, label, cls] of [[kept.length, 'accepted', 'ok'], [errors, 'incorrect', 'bad'], [deferred, 'for review', 'held']]) {
      const figure = node('span', null, cls);
      figure.append(node('b', String(count)), ' ' + label);
      risk.append(figure);
    }
    el('rate').textContent = 'Coverage ' + pct(kept.length / records.length) +
      ' · Error rate ' + (kept.length ? pct(errors / kept.length) : '—');
    if (filter === 'review') list();
    if (speak) {
      announce('Whole-image review cutoff ' + pct(value) + ': ' + kept.length + ' accepted, ' + errors +
        ' incorrect, ' + deferred + ' for review.');
    }
  }
  el('resetPolicy').onclick = () => {
    policy.value = calibration.threshold;
    updateRisk(true);
  };
  policy.oninput = () => updateRisk(true);
  policy.value = calibration.threshold;
  updateRisk(false);
  list();
}
displayStudy('latest');

// On the narrowest screens the matrix keeps 44 px cells and scrolls; say so only when it does.
new ResizeObserver(() => {
  const box = el('matrixScroll');
  el('matrixHint').hidden = box.scrollWidth <= box.clientWidth + 1;
}).observe(el('matrixScroll'));

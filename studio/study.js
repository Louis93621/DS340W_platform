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
    ['Whole-image top 1', pct(summary.top1)], ['Whole-image top 3', pct(summary.top3)],
    ['Macro F1', summary.macro_f1.toFixed(3)], ['Top crop matches', crops.pipeline_correct + ' / ' + crops.n],
  ];
  for (const [label, value] of features) {
    const metric = node('div');
    metric.append(label, node('b', value));
    el('metrics').append(metric);
  }
  el('fit').textContent = 'Temperature ' + calibration.temperature.toFixed(3) +
    ' and the original cutoff were fitted on ' + calibration.validation.n +
    ' validation photos. Explore coverage on the held-out whole images below.';
  el('cropNote').textContent = 'The highest-scoring horse crop changed ' + crops.changed +
    ' predictions, correcting ' + crops.corrected + ' and introducing ' + crops.regressed + ' new errors' +
    '. In ' + crops.ambiguous + ' photos the detector found multiple candidates for a single image label.';

  function showRecord(row) {
    const crop = row.crop;
    el('detailTitle').textContent = row.image;
    el('original').src = 'photos/' + row.image;
    el('original').alt = 'Test photo labeled ' + row.expected;
    el('crop').hidden = !crop.box_xyxy;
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
      item.append(image, node('b', row.expected), node('span',
        row.correct ? 'Correct · ' + pct(row.confidence) : '→ ' + row.predicted, row.correct ? 'mono' : 'error'));
      gallery.append(item);
    }
    if (!matching.length) gallery.append(node('p', 'No matches at this cutoff.'));
  }

  const headings = el('matrix').createTHead().insertRow();
  headings.append(node('th', '↓ / →'));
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
      if (!count) {
        cell.textContent = '0';
        return;
      }
      const name = classes[i] + ' predicted as ' + classes[j] + ' (' + count + ')';
      const select = button(name, () => {
        filter = 'cell';
        selectedCell = [classes[i], classes[j], select];
        list();
        el('recordCount').scrollIntoView({block: 'center'});
        el('recordCount').tabIndex = -1;
        el('recordCount').focus({preventScroll: true});
      });
      select.title = name;
      select.textContent = count;
      if (i === j) select.className = 'hit';
      cell.append(select);
    });
  });

  function updateRisk() {
    const value = policy.valueAsNumber;
    const kept = records.filter(row => row.confidence >= value);
    const errors = kept.filter(row => !row.correct).length;
    policy.style.setProperty('--value', pct(value));
    el('limit').value = (value * 100).toFixed(2) + '%';
    el('risk').textContent = kept.length + ' accepted · ' + errors + ' incorrect · ' +
      (records.length - kept.length) + ' for review';
    el('rate').textContent = 'Coverage ' + pct(kept.length / records.length) +
      ' · Error rate ' + (kept.length ? pct(errors / kept.length) : '—');
    if (filter === 'review') list();
  }
  el('resetPolicy').onclick = () => {
    policy.value = calibration.threshold;
    updateRisk();
  };
  policy.oninput = updateRisk;
  el('resetPolicy').click();
  list();
}
displayStudy('latest');

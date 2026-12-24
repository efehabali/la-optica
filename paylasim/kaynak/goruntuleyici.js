const element = id => document.getElementById(id);
let documentData = null;
let selectedRun = null;
let requestNumber = 0;
let playing = false;
let lastFrame = 0;
let playbackTime = 0;
let currentIndex = 0;
const camera = {eye: {x: 1.2, y: 1.5, z: 1.0}};

function finite(value) {
    return typeof value === 'number' && Number.isFinite(value);
}

function normalize(payload) {
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
        throw Error('Dosyanın JSON kayıt nesnesi içermesi gerekiyor.');
    }
    if (payload.schema_version !== 1) {
        throw Error('Desteklenmeyen veya eksik schema_version: bu görüntüleyici sürüm 1 nokta kaydı bekler.');
    }
    const units = payload.context && payload.context.units;
    if (!units || units.position !== 'mm' || units.time !== 'ps' || units.wavelength !== 'nm') {
        throw Error('Desteklenmeyen veya eksik birimler: position=mm, time=ps, wavelength=nm bekleniyor.');
    }
    const runs = Array.isArray(payload.runs) ? payload.runs : [payload];
    if (!runs.length) throw Error('Dosyada nokta kaydı bulunamadı.');
    for (const run of runs) {
        if (!Array.isArray(run.rows) || !run.rows.length) {
            throw Error('Beklenen kayıt biçimi rows dizisi içinde p, t_ps ve olay bilgilerini içerir.');
        }
        run.rows.forEach((row, index) => {
            if (!Array.isArray(row.p) || row.p.length !== 3 || !row.p.every(finite)) {
                throw Error(`${index + 1}. kaydın x, y, z konumları geçerli sayı olmalı.`);
            }
        });
    }
    const context = {...payload, ...(payload.context || {})};
    let mesh = context.mesh;
    if (mesh) {
        for (const key of ['surface1', 'surface2']) {
            const surface = mesh[key];
            if (!surface) throw Error('Mercek yüzeyi eksik.');
            for (const axis of ['X', 'Y', 'Z']) {
                const matrix = surface[axis];
                if (!Array.isArray(matrix) || !matrix.length || !Array.isArray(matrix[0]) || !matrix[0].length ||
                    !matrix.every(row => Array.isArray(row) && row.length === matrix[0].length && row.every(finite))) {
                    throw Error('Mercek yüzeyinin koordinat matrisi geçersiz.');
                }
            }
            if (surface.X.length !== surface.Y.length || surface.X.length !== surface.Z.length ||
                surface.X[0].length !== surface.Y[0].length || surface.X[0].length !== surface.Z[0].length) {
                throw Error('Mercek koordinat matrislerinin boyutları uyuşmuyor.');
            }
        }
    }
    return {runs, context, mesh};
}

function number(value) {
    return finite(value) ? Number(value.toPrecision(9)).toString() : '—';
}

function pause() {
    playing = false;
    element('play').textContent = 'Oynat';
    lastFrame = 0;
}

async function loadFile(file) {
    const ticket = ++requestNumber;
    pause();
    element('error').textContent = '';
    try {
        const text = await file.text();
        const parsed = normalize(JSON.parse(text.replace(/^\uFEFF/, '')));
        if (ticket !== requestNumber) return;
        documentData = parsed;
        element('run').replaceChildren();
        parsed.runs.forEach((run, index) => {
            const option = document.createElement('option');
            option.value = index;
            option.textContent = finite(run.vacuum_step_mm) ? `${run.vacuum_step_mm} mm vakum adımı` : `Kayıt ${index + 1}`;
            element('run').append(option);
        });
        element('filename').textContent = file.name;
        element('run-field').hidden = parsed.runs.length === 1;
        element('empty').hidden = true;
        element('viewer').hidden = false;
        element('lens').disabled = !parsed.mesh;
        element('lens').checked = Boolean(parsed.mesh);
        await selectRun();
    } catch (error) {
        if (ticket === requestNumber) element('error').textContent = `Dosya açılamadı. ${error.message}`;
    }
}

function makeTraces() {
    const rows = selectedRun.rows;
    const traces = [];
    if (documentData.mesh) {
        for (const name of ['surface1', 'surface2']) {
            const mesh = documentData.mesh[name];
            traces.push({type: 'surface', x: mesh.Z, y: mesh.X, z: mesh.Y,
                visible: element('lens').checked, opacity: .28, showscale: false,
                colorscale: [[0, '#73a8c7'], [1, '#73a8c7']], hoverinfo: 'skip', name: 'Mercek'});
        }
    }
    traces.push({type: 'scatter3d', name: 'Kayıtlı yol',
        x: rows.map(row => row.p[2]), y: rows.map(row => row.p[0]), z: rows.map(row => row.p[1]),
        mode: element('mode').value, line: {color: '#196d78', width: 5},
        marker: {color: '#196d78', size: Number(element('size').value)},
        customdata: rows.map((row, index) => [index + 1, row.p[0], row.p[1], row.p[2], number(row.t_ps)]),
        hovertemplate: 'Kayıt %{customdata[0]}<br>x = %{customdata[1]:.6g} mm<br>y = %{customdata[2]:.6g} mm<br>z = %{customdata[3]:.6g} mm<br>t = %{customdata[4]} ps<extra></extra>'});
    const selected = rows[currentIndex];
    traces.push({type: 'scatter3d', name: 'Seçili kayıt',
        x: [selected.p[2]], y: [selected.p[0]], z: [selected.p[1]], mode: 'markers',
        marker: {size: 7, color: '#c66a1b'}, hoverinfo: 'skip'});
    return traces;
}

function updateSelected() {
    const rows = selectedRun.rows;
    const row = rows[currentIndex];
    element('timeline').value = currentIndex;
    element('selected').textContent = `Kayıt ${currentIndex + 1} / ${rows.length} · x = ${number(row.p[0])} mm · y = ${number(row.p[1])} mm · z = ${number(row.p[2])} mm · t = ${number(row.t_ps)} ps · n = ${number(row.n)}`;
    const selectedTrace = documentData.mesh ? 3 : 1;
    Plotly.restyle('plot', {x: [[row.p[2]]], y: [[row.p[0]]], z: [[row.p[1]]]}, [selectedTrace]);
}

function showDetails() {
    const context = documentData.context;
    const rows = selectedRun.rows;
    element('details').replaceChildren();
    const values = [`${rows.length} konum`, `Δt = ${number(selectedRun.dt_ps)} ps`];
    if (context.material) values.push(String(context.material));
    if (finite(context.wavelength_nm)) values.push(`${context.wavelength_nm} nm`);
    for (const value of values) {
        const span = document.createElement('span');
        span.textContent = value;
        element('details').append(span);
    }
    element('events').replaceChildren();
    rows.forEach((record, index) => {
        if (index !== 0 && index !== rows.length - 1 && (!record.event || record.event === 'adım')) return;
        const row = document.createElement('tr');
        for (const value of [index + 1, record.event || '—', number(record.t_ps), ...record.p.map(number), number(record.n)]) {
            const cell = document.createElement('td');
            cell.textContent = value;
            row.append(cell);
        }
        element('events').append(row);
    });
    const properties = context.lens_properties;
    const lines = [];
    for (const [label, key] of [['Motor', 'engine'], ['Malzeme', 'material'], ['Ortam', 'medium'], ['Lens türü', 'lens_type']]) {
        if (context[key] != null) lines.push(`${label} = ${context[key]}`);
    }
    if (properties) {
        const labels = {focal_length_mm: 'Girilen hedef odak uzaklığı (mm)', diopter: 'Girilen hedef optik güç (D)'};
        for (const [key, value] of Object.entries(properties)) lines.push(`${labels[key] || key} = ${value}`);
    }
    if (!documentData.mesh) lines.push('Dosyada mercek yüzey geometrisi bulunmuyor.');
    element('lens-details').textContent = lines.join('\n');
}

async function selectRun() {
    pause();
    selectedRun = documentData.runs[Number(element('run').value)];
    currentIndex = 0;
    const rows = selectedRun.rows;
    element('timeline').max = rows.length - 1;
    const timed = rows.length > 1 && rows.every((row, index) => finite(row.t_ps) && (index === 0 || row.t_ps > rows[index - 1].t_ps));
    element('play').disabled = !timed;
    playbackTime = timed ? rows[0].t_ps : 0;
    const layout = {margin: {l: 0, r: 0, t: 0, b: 0}, paper_bgcolor: '#f5f7f9',
        font: {color: '#294754'}, showlegend: false,
        scene: {aspectmode: 'data', camera,
            xaxis: {title: {text: 'z · optik eksen (mm)'}},
            yaxis: {title: {text: 'x (mm)'}}, zaxis: {title: {text: 'y (mm)'}}}};
    await Plotly.react('plot', makeTraces(), layout, {responsive: true, displaylogo: false});
    showDetails();
    updateSelected();
}

element('choose').onclick = () => element('file').click();
element('file').onchange = () => {
    if (element('file').files[0]) loadFile(element('file').files[0]);
    element('file').value = '';
};
document.addEventListener('dragover', event => {event.preventDefault(); element('drop').classList.add('dragging');});
document.addEventListener('dragleave', event => {if (!event.relatedTarget) element('drop').classList.remove('dragging');});
document.addEventListener('drop', event => {
    event.preventDefault();
    element('drop').classList.remove('dragging');
    if (event.dataTransfer.files[0]) loadFile(event.dataTransfer.files[0]);
});
element('run').onchange = selectRun;
element('mode').onchange = () => Plotly.restyle('plot', {mode: element('mode').value}, [documentData.mesh ? 2 : 0]);
element('size').oninput = () => Plotly.restyle('plot', {'marker.size': Number(element('size').value)}, [documentData.mesh ? 2 : 0]);
element('lens').onchange = () => Plotly.restyle('plot', {visible: element('lens').checked}, [0, 1]);
element('fit').onclick = () => Plotly.relayout('plot', {
    'scene.xaxis.autorange': true, 'scene.yaxis.autorange': true, 'scene.zaxis.autorange': true, 'scene.camera': camera
});
element('timeline').oninput = () => {
    pause();
    currentIndex = Number(element('timeline').value);
    playbackTime = selectedRun.rows[currentIndex].t_ps;
    updateSelected();
};
element('play').onclick = () => {
    if (currentIndex === selectedRun.rows.length - 1) {
        currentIndex = 0;
        playbackTime = selectedRun.rows[0].t_ps;
    }
    playing = !playing;
    lastFrame = 0;
    element('play').textContent = playing ? 'Duraklat' : 'Oynat';
};

function animate(now) {
    if (playing && selectedRun) {
        if (!lastFrame) lastFrame = now;
        const rows = selectedRun.rows;
        playbackTime += Math.min(now - lastFrame, 100) / 10000 * (rows.at(-1).t_ps - rows[0].t_ps);
        lastFrame = now;
        while (currentIndex < rows.length - 1 && rows[currentIndex + 1].t_ps <= playbackTime) currentIndex++;
        updateSelected();
        if (currentIndex === rows.length - 1) pause();
    }
    requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
window.viewerReady = true;

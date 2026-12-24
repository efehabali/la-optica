let run = DATA.runs[0];
let index = 0;
let playing = false;
let lastFrame = 0;
const element = id => document.getElementById(id);

function sphere(point, radius) {
    const coordinates = {x: [], y: [], z: []};
    for (let latitude = 0; latitude <= 12; latitude++) {
        const angle = Math.PI * latitude / 12;
        const row = {x: [], y: [], z: []};
        for (let longitude = 0; longitude <= 20; longitude++) {
            const azimuth = 2 * Math.PI * longitude / 20;
            row.x.push(point[2] + radius * Math.cos(angle));
            row.y.push(point[0] + radius * Math.sin(angle) * Math.cos(azimuth));
            row.z.push(point[1] + radius * Math.sin(angle) * Math.sin(azimuth));
        }
        for (const axis of ['x', 'y', 'z']) coordinates[axis].push(row[axis]);
    }
    return coordinates;
}

const firstPoint = run.rows[0].p;
const screenPosition = DATA.screen_mm;
const halfDiameter = DATA.diameter_mm / 2;
const lensTraces = ['surface1', 'surface2'].map(key => ({
    type: 'surface', x: DATA.mesh[key].Z, y: DATA.mesh[key].X, z: DATA.mesh[key].Y,
    opacity: .28, colorscale: [[0, '#8cc7e4'], [1, '#8cc7e4']],
    showscale: false, hoverinfo: 'skip', name: 'Mercek'
}));
const traces = [
    ...lensTraces,
    {type: 'scatter3d', x: [firstPoint[2], screenPosition], y: [0, 0], z: [0, 0],
     mode: 'lines', line: {color: '#6b7d8e', width: 2, dash: 'dash'}, hoverinfo: 'skip'},
    {type: 'scatter3d', x: [], y: [], z: [], mode: 'markers',
     marker: {size: 4, color: '#f1cc70'}, line: {width: 5, color: '#f1cc70'}, name: 'Paketin izi'},
    {type: 'surface', ...sphere(firstPoint, .45),
     colorscale: [[0, '#ffd56a'], [1, '#ffd56a']], showscale: false, hoverinfo: 'skip'},
    {type: 'surface', x: [[screenPosition, screenPosition], [screenPosition, screenPosition]],
     y: [[-halfDiameter, halfDiameter], [-halfDiameter, halfDiameter]],
     z: [[-halfDiameter, -halfDiameter], [halfDiameter, halfDiameter]],
     colorscale: [[0, '#73bbad'], [1, '#73bbad']], opacity: .12, showscale: false, hoverinfo: 'skip'}
];
const layout = {
    paper_bgcolor: '#101923', font: {color: '#c7d7e6'},
    margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: false, uirevision: 'packet-view',
    scene: {
        xaxis: {title: {text: 'z · optik eksen (mm)'}, range: [firstPoint[2] - 2, screenPosition + 2], gridcolor: '#25394b'},
        yaxis: {title: {text: 'x (mm)'}, range: [-halfDiameter * 1.15, halfDiameter * 1.15], gridcolor: '#25394b'},
        zaxis: {title: {text: 'y (mm)'}, range: [-halfDiameter * 1.15, halfDiameter * 1.15], gridcolor: '#25394b'},
        aspectmode: 'data', camera: {eye: {x: 1.2, y: 1.5, z: 1.0}}, bgcolor: '#101923'
    }
};

function update() {
    const rows = run.rows.slice(0, index + 1);
    const packet = rows.at(-1);
    const shape = sphere(packet.p, Number(element('radius').value));
    Plotly.restyle('scene', {
        x: [rows.map(row => row.p[2])], y: [rows.map(row => row.p[0])], z: [rows.map(row => row.p[1])],
        mode: element('density').value === '3' ? 'lines' : 'markers'
    }, [3]);
    Plotly.restyle('scene', {x: [shape.x], y: [shape.y], z: [shape.z]}, [4]);
    element('timeline').value = index;
    element('readout').textContent = `t = ${packet.t_ps.toFixed(3)} ps | z = ${packet.p[2].toFixed(3)} mm | hız = ${(DATA.c_mm_ps / packet.n).toFixed(4)} mm/ps | kayıt ${index + 1} / ${run.rows.length}`;
    element('status').textContent = index === run.rows.length - 1 ? 'Paket ekrana ulaştı.' :
        packet.event === 'adım' ? 'Paket ilerliyor.' : packet.event;
}

function pause() {
    playing = false;
    element('play').textContent = 'Devam et';
}

function selectRun() {
    pause();
    run = DATA.runs[Number(element('density').value)];
    index = 0;
    element('timeline').max = run.rows.length - 1;
    element('events').replaceChildren();
    for (const record of run.rows.filter(row => row.event !== 'adım')) {
        const row = document.createElement('tr');
        const cells = [record.event, record.t_ps.toFixed(4), ...record.p.map(v => v.toFixed(5)), record.n.toFixed(6)];
        for (const value of cells) {
            const cell = document.createElement('td');
            cell.textContent = value;
            row.append(cell);
        }
        element('events').append(row);
    }
    update();
}

element('play').onclick = () => {
    if (index === run.rows.length - 1) index = 0;
    playing = !playing;
    element('play').textContent = playing ? 'Duraklat' : 'Devam et';
};
element('step').onclick = () => {pause(); index = Math.min(index + 1, run.rows.length - 1); update();};
element('reset').onclick = () => {pause(); index = 0; update();};
element('density').onchange = selectRun;
element('radius').oninput = update;
element('timeline').oninput = () => {pause(); index = Number(element('timeline').value); update();};
element('save').onclick = () => {
    const context = {
        engine: DATA.engine, app_version: DATA.app_version, wavelength_nm: DATA.wavelength_nm,
        material: DATA.material, medium: DATA.medium, lens_type: DATA.lens_type,
        lens_n: DATA.lens_n, medium_n: DATA.air_n, screen_mm: DATA.screen_mm,
        mesh: DATA.mesh, lens_properties: DATA.lens_properties || null,
        units: {position: 'mm', time: 'ps', wavelength: 'nm'}
    };
    const blob = new Blob([JSON.stringify({...run, schema_version: 1,
        engine: DATA.engine, app_version: DATA.app_version, wavelength_nm: DATA.wavelength_nm, context}, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'foton-nokta-kaydi.json';
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
element('model-note').textContent = `${DATA.material} · ${DATA.wavelength_nm} nm · ${DATA.lens_type} · ${DATA.medium} · tek paket · hız c/n. Kürenin boyutu görünümü ayarlar. Animasyon yavaşlatılmıştır. Fareyle sahneyi döndürebilirsin.`;

function frame(now) {
    if (playing && now - lastFrame > 45) {
        lastFrame = now;
        const advance = Math.max(1, Math.round(.8 / run.dt_ps));
        index = Math.min(index + advance, run.rows.length - 1);
        update();
        if (index === run.rows.length - 1) pause();
    }
    requestAnimationFrame(frame);
}

Plotly.newPlot('scene', traces, layout, {responsive: true, displaylogo: false}).then(() => {
    selectRun();
    requestAnimationFrame(frame);
    window.experimentReady = true;
});

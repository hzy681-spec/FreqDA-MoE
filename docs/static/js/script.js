document.addEventListener('DOMContentLoaded', () => {
    initProgressBar();
    initScrollSpy();
    initLightbox();
    initBibtexCopy();
    initTabs();
    initOverviewCharts();
    initCarousel();
});

/* 1. Reading Progress Bar */
function initProgressBar() {
    const bar = document.getElementById('progress-bar');
    if (!bar) return;
    const update = () => {
        const scrollTop = document.documentElement.scrollTop || document.body.scrollTop;
        const height = document.documentElement.scrollHeight - document.documentElement.clientHeight;
        bar.style.width = height > 0 ? `${(scrollTop / height) * 100}%` : '0%';
    };
    window.addEventListener('scroll', update, { passive: true });
    update();
}

/* 2. Floating Nav ScrollSpy */
function initScrollSpy() {
    const links = Array.from(document.querySelectorAll('.floating-nav a'));
    const sections = links
        .map(a => document.querySelector(a.getAttribute('href')))
        .filter(Boolean);
    if (!sections.length) return;

    const update = () => {
        const pos = window.scrollY + 180;
        let current = sections[0].id;
        for (const sec of sections) {
            if (sec.offsetTop <= pos) current = sec.id;
        }
        links.forEach(a => {
            a.classList.toggle('active', a.getAttribute('href') === `#${current}`);
        });
    };
    window.addEventListener('scroll', update, { passive: true });
    update();
}

/* 3. Click-to-Zoom Lightbox */
function initLightbox() {
    const modal = document.createElement('div');
    modal.id = 'lightbox-modal';
    modal.innerHTML = `
        <button id="lightbox-close" aria-label="Close zoom">&times;</button>
        <img id="lightbox-img" alt="">
        <div id="lightbox-caption"></div>
    `;
    document.body.appendChild(modal);

    const imgEl = document.getElementById('lightbox-img');
    const capEl = document.getElementById('lightbox-caption');
    const closeBtn = document.getElementById('lightbox-close');

    const close = () => modal.classList.remove('open');

    document.querySelectorAll('.zoom-trigger img').forEach(img => {
        img.addEventListener('click', e => {
            e.stopPropagation();
            imgEl.src = img.src;
            imgEl.alt = img.alt || '';
            capEl.textContent = img.dataset.caption || img.alt || '';
            modal.classList.add('open');
        });
    });

    closeBtn.addEventListener('click', close);
    modal.addEventListener('click', e => {
        if (e.target === modal) close();
    });
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && modal.classList.contains('open')) close();
    });
}

/* 4. BibTeX Copy */
function initBibtexCopy() {
    const btn = document.getElementById('copy-bibtex');
    const code = document.getElementById('bibtex-content');
    if (!btn || !code) return;
    btn.addEventListener('click', () => {
        const text = code.textContent.trim();
        const done = () => {
            btn.textContent = 'Copied!';
            btn.classList.add('copied');
            setTimeout(() => {
                btn.textContent = 'Copy';
                btn.classList.remove('copied');
            }, 2000);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
        } else {
            fallbackCopy(text, done);
        }
    });
}

function fallbackCopy(text, cb) {
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
    cb();
}

/* 5. Generic Scoped Tab & Sub-Tab Groups */
function initTabs() {
    document.querySelectorAll('[data-tab-group]').forEach(group => {
        const buttons = group.querySelectorAll(':scope > .tab-buttons .tab-btn');
        const panels = group.querySelectorAll(':scope > .tab-panel');
        buttons.forEach(btn => {
            btn.addEventListener('click', () => {
                const target = btn.dataset.tab;
                buttons.forEach(b => b.classList.toggle('active', b === btn));
                panels.forEach(p => p.classList.toggle('active', p.id === target));
            });
        });
    });

    document.querySelectorAll('[data-subtab-group]').forEach(group => {
        const buttons = group.querySelectorAll(':scope > .sub-tab-buttons .sub-tab-btn');
        const panels = group.querySelectorAll(':scope > .sub-tab-panel');
        buttons.forEach(btn => {
            btn.addEventListener('click', () => {
                const target = btn.dataset.subtab;
                buttons.forEach(b => b.classList.toggle('active', b === btn));
                panels.forEach(p => p.classList.toggle('active', p.id === target));
            });
        });
    });
}

/* 6. Interactive Overview Charts (Co2S-Style Per-Axis Radar + Efficiency Scatter) */
function initOverviewCharts() {
    const bodyEl = document.getElementById('overview-chart-body');
    const stage = document.getElementById('overview-chart-stage');
    const legendEl = document.getElementById('overview-chart-legend');
    const footnoteEl = document.getElementById('overview-chart-footnote');
    const titleEl = document.getElementById('overview-chart-title');
    const subEl = document.getElementById('overview-chart-sub');
    const tooltip = document.getElementById('chart-tooltip');
    const switchBtns = document.querySelectorAll('[data-chart-mode]');
    if (!stage || !legendEl || !bodyEl) return;

    // All 10 methods (exact mIoU % from TMM/main_v2.tex Tables I-V)
    // Order: [WHDLD 5%, WHDLD 10%, LoveDA 5%, LoveDA 10%, Potsdam 5%, Potsdam 10%, MER 1/8, MER 1/4, GID-15 1/8, GID-15 1/4]
    const allMethods = [
        {
            name: 'FreqDA-MoE (Ours)',
            ours: true,
            color: '#4f46e5',
            fill: 'rgba(79, 70, 229, 0.22)',
            strokeWidth: 3.6,
            values: [61.57, 63.14, 59.59, 62.42, 75.41, 80.69, 58.63, 61.19, 76.83, 79.98]
        },
        {
            name: 'Co2S (TGRS\'26)',
            color: '#0d9488',
            fill: 'rgba(13, 148, 136, 0.08)',
            strokeWidth: 1.9,
            values: [61.22, 62.02, 58.65, 61.16, 75.03, 78.36, 56.81, 59.09, 75.37, 77.69]
        },
        {
            name: 'U-MCL (TMM\'25)',
            color: '#f59e0b',
            fill: 'rgba(245, 158, 11, 0.07)',
            strokeWidth: 1.8,
            values: [58.20, 60.17, 56.47, 59.29, 74.69, 78.84, 54.87, 58.84, 74.50, 77.46]
        },
        {
            name: 'MUCA (TGRS\'25)',
            color: '#dc2626',
            fill: 'rgba(220, 38, 38, 0.06)',
            strokeWidth: 1.8,
            values: [58.99, 60.54, 55.71, 59.42, 70.81, 75.91, 48.22, 50.01, 68.01, 74.86]
        },
        {
            name: 'DWL (ISPRS\'24)',
            color: '#0284c7',
            fill: 'rgba(2, 132, 199, 0.07)',
            strokeWidth: 1.8,
            values: [58.25, 59.79, 57.57, 57.99, 75.10, 79.82, 53.25, 55.19, 72.70, 76.79]
        },
        {
            name: 'UniMatch (CVPR\'23)',
            color: '#ec4899',
            fill: 'rgba(236, 72, 153, 0.07)',
            strokeWidth: 1.8,
            values: [57.90, 59.43, 56.30, 59.52, 74.88, 79.28, 56.38, 57.87, 70.91, 73.12]
        },
        {
            name: 'WSCL (TGRS\'23)',
            color: '#10b981',
            fill: 'rgba(16, 185, 129, 0.06)',
            strokeWidth: 1.7,
            values: [54.70, 56.57, 55.06, 58.17, 74.01, 78.29, 53.99, 56.63, 69.52, 75.00]
        },
        {
            name: 'U2PL (CVPR\'22)',
            color: '#ea580c',
            fill: 'rgba(234, 88, 12, 0.06)',
            strokeWidth: 1.7,
            values: [57.16, 60.44, 56.56, 58.03, 73.83, 78.14, 50.37, 55.52, 64.51, 72.97]
        },
        {
            name: 'FixMatch (NeurIPS\'20)',
            color: '#eab308',
            fill: 'rgba(234, 179, 8, 0.06)',
            strokeWidth: 1.7,
            values: [56.19, 58.71, 55.07, 59.41, 74.61, 79.13, 54.52, 57.10, 61.46, 70.46]
        },
        {
            name: 'Suponly',
            color: '#06b6d4',
            fill: 'rgba(6, 182, 212, 0.07)',
            strokeWidth: 1.7,
            values: [54.39, 56.50, 50.38, 54.03, 67.83, 73.69, 49.20, 50.71, 60.78, 67.65]
        }
    ];

    const radarConfigs = {
        'radar-high': {
            title: 'Overall Results Comparison — 5-Dataset Pentagon (10% / 1/4 Labeled)',
            sub: 'FreqDA-MoE forms a complete outer envelope across all five remote-sensing benchmarks. Hover points or legend items to inspect.',
            axes: [
                { name: 'WHDLD',   sub: '10% · 52–64%',     idx: 1, min: 52, max: 64   },
                { name: 'MER',     sub: '1/4 · 46–62.5%',   idx: 7, min: 46, max: 62.5 },
                { name: 'GID-15',  sub: '1/4 · 64–81%',     idx: 9, min: 64, max: 81   },
                { name: 'Potsdam', sub: '10% · 70–81.5%',   idx: 5, min: 70, max: 81.5 },
                { name: 'LoveDA',  sub: '10% · 50–63.5%',   idx: 3, min: 50, max: 63.5 }
            ],
            footnote: 'Per-axis scaled mIoU (%) with explicit [min–max] bounds shown under each benchmark label (high-label protocols: 10% on WHDLD/LoveDA/Potsdam, 1/4 on MER/GID-15).'
        },
        'radar-low': {
            title: 'Overall Results Comparison — 5-Dataset Pentagon (5% / 1/8 Labeled)',
            sub: 'Consistent full-envelope lead even under the scarcest annotation regime. Hover points or legend items to inspect.',
            axes: [
                { name: 'WHDLD',   sub: '5% · 50–62.5%',    idx: 0, min: 50, max: 62.5 },
                { name: 'MER',     sub: '1/8 · 44–60%',     idx: 6, min: 44, max: 60   },
                { name: 'GID-15',  sub: '1/8 · 56–78.5%',   idx: 8, min: 56, max: 78.5 },
                { name: 'Potsdam', sub: '5% · 64–76.5%',    idx: 4, min: 64, max: 76.5 },
                { name: 'LoveDA',  sub: '5% · 47–60.5%',    idx: 2, min: 47, max: 60.5 }
            ],
            footnote: 'Per-axis scaled mIoU (%) with explicit [min–max] bounds shown under each benchmark label (low-label protocols: 5% on WHDLD/LoveDA/Potsdam, 1/8 on MER/GID-15).'
        },
        'radar-all': {
            title: 'Overall Results Comparison — All 10 Benchmark Protocols',
            sub: 'Complete 10-protocol per-axis scaled envelope across all five datasets and both labeled ratios.',
            axes: [
                { name: 'WHDLD 10%',   sub: '52–64%',   idx: 1, min: 52, max: 64   },
                { name: 'WHDLD 5%',    sub: '50–62.5%', idx: 0, min: 50, max: 62.5 },
                { name: 'MER 1/4',     sub: '46–62.5%', idx: 7, min: 46, max: 62.5 },
                { name: 'MER 1/8',     sub: '44–60%',   idx: 6, min: 44, max: 60   },
                { name: 'GID-15 1/4',  sub: '64–81%',   idx: 9, min: 64, max: 81   },
                { name: 'GID-15 1/8',  sub: '56–78.5%', idx: 8, min: 56, max: 78.5 },
                { name: 'Potsdam 10%', sub: '70–81.5%', idx: 5, min: 70, max: 81.5 },
                { name: 'Potsdam 5%',  sub: '64–76.5%', idx: 4, min: 64, max: 76.5 },
                { name: 'LoveDA 10%',  sub: '50–63.5%', idx: 3, min: 50, max: 63.5 },
                { name: 'LoveDA 5%',   sub: '47–60.5%', idx: 2, min: 47, max: 60.5 }
            ],
            footnote: 'Each of the 10 protocol axes is independently scaled to its benchmark [min–max] mIoU (%) range shown beneath each axis label.'
        }
    };

    // Exact 10-protocol mean mIoU vs. Trainable Params (M) & FLOPs (G) from Tables I-V & VIII
    const effPoints = [
        { name: 'FreqDA-MoE (Ours)', params: 4.44, avgMiou: 67.95, flops: 206.95, color: '#1d4ed8', ours: true },
        { name: 'Co2S', params: 30.57, avgMiou: 66.54, flops: 246.07, color: '#0f766e' },
        { name: 'U-MCL', params: 59.46, avgMiou: 65.33, flops: 191.27, color: '#d97706' },
        { name: 'DWL', params: 43.92, avgMiou: 64.64, flops: 345.88, color: '#7c3aed' },
        { name: 'UniMatch', params: 59.46, avgMiou: 64.56, flops: 191.27, color: '#db2777' },
        { name: 'WSCL', params: 42.94, avgMiou: 63.19, flops: 358.12, color: '#65a30d' },
        { name: 'U2PL', params: 64.46, avgMiou: 62.75, flops: 650.83, color: '#ea580c' },
        { name: 'FixMatch', params: 59.46, avgMiou: 62.67, flops: 191.27, color: '#0284c7' },
        { name: 'MUCA', params: 27.35, avgMiou: 62.25, flops: 113.50, color: '#64748b' }
    ];

    const hidden = new Set();
    let mode = 'radar-high';

    function showTip(evt, html) {
        const rect = stage.getBoundingClientRect();
        tooltip.innerHTML = html;
        tooltip.style.opacity = '1';
        let left = evt.clientX - rect.left + 14;
        let top = evt.clientY - rect.top - 16;
        if (left + 235 > rect.width) left = evt.clientX - rect.left - 225;
        if (top < 6) top = 6;
        tooltip.style.left = `${left}px`;
        tooltip.style.top = `${top}px`;
    }

    function hideTip() {
        tooltip.style.opacity = '0';
    }

    function renderRadar(cfgKey) {
        const cfg = radarConfigs[cfgKey];
        const axes = cfg.axes;
        const N = axes.length;
        const isPentagon = N === 5;

        bodyEl.className = 'chart-body radar-layout';
        if (titleEl) titleEl.textContent = cfg.title;
        if (subEl) subEl.textContent = cfg.sub;
        if (footnoteEl) footnoteEl.textContent = cfg.footnote;

        const W = 580, H = 445, cx = 290, cy = isPentagon ? 236 : 224, R = isPentagon ? 168 : 160;
        const levels = 5;

        const ptNorm = (axisIdx, normVal) => {
            const angle = -Math.PI / 2 + (2 * Math.PI * axisIdx) / N;
            const r = Math.max(0.04, Math.min(1.0, normVal)) * R;
            return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
        };

        // Precompute second-best per axis for rich hover deltas
        const secondBest = axes.map(ax => {
            const rivals = allMethods.slice(1).map(m => ({ name: m.name.split(' ')[0], v: m.values[ax.idx] }));
            rivals.sort((a, b) => b.v - a.v);
            return rivals[0];
        });

        let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:580px;height:auto;overflow:visible;">`;

        // Alternating concentric polygon rings (outer to inner so fills layer cleanly)
        for (let lv = levels; lv >= 1; lv--) {
            const frac = lv / levels;
            const pts = axes.map((_, i) => ptNorm(i, frac).map(n => n.toFixed(1)).join(',')).join(' ');
            const ringFill = lv % 2 === 1 ? '#f5f7fb' : '#ffffff';
            svg += `<polygon points="${pts}" fill="${ringFill}" stroke="#dbe2ec" stroke-width="1"/>`;
        }

        // Spokes & Axis labels
        axes.forEach((ax, i) => {
            const [ex, ey] = ptNorm(i, 1.0);
            svg += `<line x1="${cx}" y1="${cy}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" stroke="#cbd5e1" stroke-width="1"/>`;

            const angle = -Math.PI / 2 + (2 * Math.PI * i) / N;
            const cosA = Math.cos(angle), sinA = Math.sin(angle);
            const labelDist = isPentagon ? R + 28 : R + 24;
            let lx = cx + labelDist * cosA;
            let ly = cy + labelDist * sinA;
            if (i === 0) ly -= 10;
            if (isPentagon && (i === 2 || i === 3)) ly += 8;
            if (!isPentagon && i === 5) ly += 10;

            const anchor = Math.abs(cosA) < 0.15 ? 'middle' : (cosA > 0 ? 'start' : 'end');
            const nameSize = isPentagon ? 13.5 : 11.2;
            const subSize = isPentagon ? 10.2 : 9.2;
            svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="${nameSize}" font-weight="800" fill="#1e293b">${ax.name}</text>`;
            svg += `<text x="${lx.toFixed(1)}" y="${(ly + 14).toFixed(1)}" text-anchor="${anchor}" font-size="${subSize}" font-weight="500" fill="#64748b" font-family="JetBrains Mono, monospace">${ax.sub}</text>`;
        });

        // Draw series back-to-front so FreqDA-MoE (Ours) crowns the outer envelope
        [...allMethods].reverse().forEach((s, revIdx) => {
            if (hidden.has(s.name)) return;
            const coords = axes.map((ax, i) => {
                const v = s.values[ax.idx];
                const norm = (v - ax.min) / (ax.max - ax.min);
                return ptNorm(i, norm);
            });
            const poly = coords.map(c => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(' ');
            const safeId = s.name.replace(/[^a-zA-Z0-9]/g, '_');

            svg += `<g class="radar-series-group" data-series-id="${safeId}">`;
            if (s.ours) {
                svg += `<polygon points="${poly}" fill="none" stroke="rgba(79, 70, 229, 0.20)" stroke-width="8" stroke-linejoin="round"/>`;
            }
            svg += `<polygon points="${poly}" fill="${s.fill}" stroke="${s.color}" stroke-width="${s.strokeWidth}" stroke-linejoin="round"/>`;

            coords.forEach(([x, y], i) => {
                const ax = axes[i];
                const val = s.values[ax.idx];
                const oursVal = allMethods[0].values[ax.idx];
                const sb = secondBest[i];
                const deltaStr = s.ours
                    ? `<span style="color:#6ee7b7">+${(val - sb.v).toFixed(2)} vs. ${sb.name}</span>`
                    : `<span style="color:#fca5a5">${(val - oursVal).toFixed(2)} vs. FreqDA-MoE</span>`;
                const rad = s.ours ? 5.2 : 3.4;
                svg += `<circle class="radar-pt" data-series="${s.name}" data-axis="${ax.name} (${ax.sub.split(' · ')[0]})" data-val="${val.toFixed(2)}" data-delta="${deltaStr.replace(/"/g, '&quot;')}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${rad}" fill="${s.color}" stroke="#ffffff" stroke-width="${s.ours ? 1.8 : 1.2}" style="cursor:pointer;"/>`;
            });
            svg += `</g>`;
        });

        svg += `</svg>`;
        stage.innerHTML = svg;

        stage.querySelectorAll('.radar-pt').forEach(c => {
            const buildHtml = () => `<strong style="color:#93c5fd">${c.dataset.series}</strong><br>${c.dataset.axis}: <b>${c.dataset.val}% mIoU</b><br>${c.dataset.delta}`;
            c.addEventListener('mouseenter', e => showTip(e, buildHtml()));
            c.addEventListener('mousemove', e => showTip(e, buildHtml()));
            c.addEventListener('mouseleave', hideTip);
        });

        // Right-hand vertical Co2S-style legend with hover spotlight + click toggle
        legendEl.innerHTML = allMethods.map(s => {
            const safeId = s.name.replace(/[^a-zA-Z0-9]/g, '_');
            const cls = [
                'legend-item',
                s.ours ? 'ours-legend' : '',
                hidden.has(s.name) ? 'muted' : ''
            ].filter(Boolean).join(' ');
            return `
                <span class="${cls}" data-toggle="${s.name}" data-target-id="${safeId}">
                    <span class="legend-swatch" style="background:${s.color}"></span>
                    <span>${s.name}</span>
                </span>
            `;
        }).join('');

        const groups = stage.querySelectorAll('.radar-series-group');
        legendEl.querySelectorAll('.legend-item').forEach(item => {
            item.addEventListener('mouseenter', () => {
                if (hidden.has(item.dataset.toggle)) return;
                const tid = item.dataset.targetId;
                groups.forEach(g => {
                    const match = g.dataset.seriesId === tid;
                    g.classList.toggle('dimmed', !match);
                    g.classList.toggle('focused', match);
                });
            });
            item.addEventListener('mouseleave', () => {
                groups.forEach(g => g.classList.remove('dimmed', 'focused'));
            });
            item.addEventListener('click', () => {
                const name = item.dataset.toggle;
                if (hidden.has(name)) hidden.delete(name);
                else if (allMethods.length - hidden.size > 1) hidden.add(name);
                renderRadar(cfgKey);
            });
        });
    }

    function renderEfficiency() {
        bodyEl.className = 'chart-body scatter-layout';
        if (titleEl) titleEl.textContent = 'Accuracy vs. Trainable Parameters (Pareto Efficiency)';
        if (subEl) subEl.textContent = '10-protocol mean mIoU (%) against trainable parameters (M). Bubble area is proportional to inference FLOPs (G) at 512×512.';
        if (footnoteEl) footnoteEl.textContent = '';

        const W = 740, H = 410;
        const ml = 68, mr = 32, mt = 28, mb = 56;
        const pw = W - ml - mr, ph = H - mt - mb;
        const xMin = 0, xMax = 70;
        const yMin = 60.5, yMax = 69.0;

        const sx = v => ml + ((v - xMin) / (xMax - xMin)) * pw;
        const sy = v => mt + ((yMax - v) / (yMax - yMin)) * ph;

        let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:740px;height:auto;">`;

        // Sweet-spot shading (top-left: high mIoU, low trainable params)
        svg += `<rect x="${ml}" y="${mt}" width="${(sx(20) - ml).toFixed(1)}" height="${(sy(66.5) - mt).toFixed(1)}" fill="rgba(29, 78, 216, 0.05)" rx="8"/>`;
        svg += `<text x="${ml + 10}" y="${mt + 18}" font-size="10.5" font-weight="700" fill="#1d4ed8">Pareto Sweet Spot (High Accuracy · Low Params)</text>`;

        // Gridlines
        [61, 63, 65, 67, 69].forEach(yv => {
            const y = sy(yv);
            svg += `<line x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
            svg += `<text x="${ml - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b" font-family="JetBrains Mono, monospace">${yv.toFixed(0)}%</text>`;
        });
        [0, 10, 20, 30, 40, 50, 60, 70].forEach(xv => {
            const x = sx(xv);
            svg += `<line x1="${x.toFixed(1)}" y1="${mt}" x2="${x.toFixed(1)}" y2="${H - mb}" stroke="#f1f5f9" stroke-width="1"/>`;
            svg += `<text x="${x.toFixed(1)}" y="${H - mb + 18}" text-anchor="middle" font-size="11" fill="#64748b" font-family="JetBrains Mono, monospace">${xv}M</text>`;
        });

        // Axes
        svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${H - mb}" stroke="#94a3b8" stroke-width="1.3"/>`;
        svg += `<line x1="${ml}" y1="${H - mb}" x2="${W - mr}" y2="${H - mb}" stroke="#94a3b8" stroke-width="1.3"/>`;
        svg += `<text x="${ml + pw / 2}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">Trainable Parameters (M) — Lower is Better ↓</text>`;
        svg += `<text x="18" y="${mt + ph / 2}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155" transform="rotate(-90 18 ${mt + ph / 2})">10-Protocol Mean mIoU (%) — Higher is Better ↑</text>`;

        // Points
        effPoints.forEach(p => {
            const cx = sx(p.params), cy = sy(p.avgMiou);
            const r = Math.max(7, Math.min(20, Math.sqrt(p.flops) * 0.72));
            if (p.ours) {
                svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r + 6).toFixed(1)}" fill="rgba(29, 78, 216, 0.14)"/>`;
            }
            svg += `<circle class="eff-pt" data-name="${p.name}" data-params="${p.params}" data-miou="${p.avgMiou}" data-flops="${p.flops}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${p.color}" fill-opacity="${p.ours ? 0.92 : 0.78}" stroke="#ffffff" stroke-width="2" style="cursor:pointer;"/>`;

            let dx = r + 7, dy = 4, anchor = 'start';
            if (p.name === 'U2PL') { dx = -r - 6; anchor = 'end'; }
            if (p.name === 'FixMatch') { dx = 0; dy = r + 14; anchor = 'middle'; }
            if (p.name === 'UniMatch') { dx = -r - 6; dy = 2; anchor = 'end'; }
            if (p.name === 'U-MCL') { dx = 0; dy = -r - 7; anchor = 'middle'; }
            svg += `<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" font-size="${p.ours ? 12 : 11}" font-weight="${p.ours ? 800 : 600}" fill="${p.ours ? '#1d4ed8' : '#334155'}">${p.name}</text>`;
        });

        svg += `</svg>`;
        stage.innerHTML = svg;

        stage.querySelectorAll('.eff-pt').forEach(c => {
            c.addEventListener('mouseenter', e => {
                showTip(e, `<strong style="color:#93c5fd">${c.dataset.name}</strong><br>Mean mIoU (10 splits): <b>${c.dataset.miou}%</b><br>Trainable Params: <b>${c.dataset.params}M</b><br>Inference FLOPs: <b>${c.dataset.flops}G</b>`);
            });
            c.addEventListener('mousemove', e => {
                showTip(e, `<strong style="color:#93c5fd">${c.dataset.name}</strong><br>Mean mIoU (10 splits): <b>${c.dataset.miou}%</b><br>Trainable Params: <b>${c.dataset.params}M</b><br>Inference FLOPs: <b>${c.dataset.flops}G</b>`);
            });
            c.addEventListener('mouseleave', hideTip);
        });

        legendEl.innerHTML = `<span style="font-size:0.82rem;color:#64748b;">Bubble area is proportional to inference FLOPs (G) at 512×512 resolution. Hover any marker for exact numbers.</span>`;
    }

    switchBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            mode = btn.dataset.chartMode;
            switchBtns.forEach(b => b.classList.toggle('active', b === btn));
            hideTip();
            if (mode === 'efficiency') renderEfficiency();
            else renderRadar(mode);
        });
    });

    renderRadar('radar-high');
}

/* 7. Qualitative Carousel */
function initCarousel() {
    const track = document.getElementById('vis-carousel-track');
    if (!track) return;
    const slides = track.querySelectorAll('.carousel-slide');
    const dots = document.querySelectorAll('#vis-carousel-dots .dot');
    const pills = document.querySelectorAll('#vis-dataset-pills .tab-btn');
    const prevBtn = document.getElementById('vis-prev');
    const nextBtn = document.getElementById('vis-next');

    let index = 0;

    function go(n) {
        index = (n + slides.length) % slides.length;
        track.style.transform = `translateX(-${index * 100}%)`;
        dots.forEach((d, i) => d.classList.toggle('active', i === index));
        pills.forEach((p, i) => p.classList.toggle('active', i === index));
    }

    if (prevBtn) prevBtn.addEventListener('click', () => go(index - 1));
    if (nextBtn) nextBtn.addEventListener('click', () => go(index + 1));
    dots.forEach((d, i) => d.addEventListener('click', () => go(i)));
    pills.forEach((p, i) => p.addEventListener('click', () => go(i)));

    go(0);
}

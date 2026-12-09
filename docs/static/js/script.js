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

/* 6. Interactive Overview Charts (Pure SVG — Radar + Efficiency Scatter) */
function initOverviewCharts() {
    const stage = document.getElementById('overview-chart-stage');
    const legendEl = document.getElementById('overview-chart-legend');
    const tooltip = document.getElementById('chart-tooltip');
    const switchBtns = document.querySelectorAll('[data-chart-mode]');
    if (!stage || !legendEl) return;

    const protocols = [
        'WHDLD 5%', 'WHDLD 10%',
        'LoveDA 5%', 'LoveDA 10%',
        'Potsdam 5%', 'Potsdam 10%',
        'MER 1/8', 'MER 1/4',
        'GID-15 1/8', 'GID-15 1/4'
    ];

    // Exact mIoU (%) values from TMM/main_v2.tex Tables I-V
    const radarSeries = [
        {
            name: 'FreqDA-MoE (Ours)',
            color: '#1d4ed8',
            fill: 'rgba(29, 78, 216, 0.16)',
            strokeWidth: 3,
            dash: '',
            values: [61.57, 63.14, 59.59, 62.42, 75.41, 80.69, 58.63, 61.19, 76.83, 79.98]
        },
        {
            name: 'Co2S (TGRS\'26)',
            color: '#0f766e',
            fill: 'rgba(15, 118, 110, 0.08)',
            strokeWidth: 2.2,
            dash: '6,4',
            values: [61.22, 62.02, 58.65, 61.16, 75.03, 78.36, 56.81, 59.09, 75.37, 77.69]
        },
        {
            name: 'U-MCL (TMM\'25)',
            color: '#d97706',
            fill: 'rgba(217, 119, 6, 0.05)',
            strokeWidth: 1.9,
            dash: '3,3',
            values: [58.20, 60.17, 56.47, 59.29, 74.69, 78.84, 54.87, 58.84, 74.50, 77.46]
        },
        {
            name: 'DWL (ISPRS\'24)',
            color: '#7c3aed',
            fill: 'rgba(124, 58, 237, 0.04)',
            strokeWidth: 1.8,
            dash: '5,3',
            values: [58.25, 59.79, 57.57, 57.99, 75.10, 79.82, 53.25, 55.19, 72.70, 76.79]
        },
        {
            name: 'UniMatch (CVPR\'23)',
            color: '#db2777',
            fill: 'rgba(219, 39, 119, 0.03)',
            strokeWidth: 1.6,
            dash: '2,3',
            values: [57.90, 59.43, 56.30, 59.52, 74.88, 79.28, 56.38, 57.87, 70.91, 73.12]
        },
        {
            name: 'Suponly',
            color: '#94a3b8',
            fill: 'rgba(148, 163, 184, 0.06)',
            strokeWidth: 1.6,
            dash: '4,4',
            values: [54.39, 56.50, 50.38, 54.03, 67.83, 73.69, 49.20, 50.71, 60.78, 67.65]
        }
    ];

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
    let mode = 'radar';

    function showTip(evt, html) {
        const rect = stage.getBoundingClientRect();
        tooltip.innerHTML = html;
        tooltip.style.opacity = '1';
        let left = evt.clientX - rect.left + 14;
        let top = evt.clientY - rect.top - 16;
        if (left + 220 > rect.width) left = evt.clientX - rect.left - 210;
        if (top < 6) top = 6;
        tooltip.style.left = `${left}px`;
        tooltip.style.top = `${top}px`;
    }

    function hideTip() {
        tooltip.style.opacity = '0';
    }

    function renderRadar() {
        const W = 720, H = 430, cx = 360, cy = 218, R = 162;
        const minV = 45, maxV = 83;
        const rings = [50, 60, 70, 80];
        const N = protocols.length;

        const pt = (idx, val) => {
            const angle = -Math.PI / 2 + (2 * Math.PI * idx) / N;
            const r = ((val - minV) / (maxV - minV)) * R;
            return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
        };

        let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:720px;height:auto;overflow:visible;">`;

        // Rings
        rings.forEach(rv => {
            const pts = protocols.map((_, i) => pt(i, rv).map(n => n.toFixed(1)).join(',')).join(' ');
            svg += `<polygon points="${pts}" fill="none" stroke="#e2e8f0" stroke-width="1"/>`;
            const [lx, ly] = pt(0, rv);
            svg += `<text x="${lx + 6}" y="${ly + 4}" font-size="10.5" fill="#94a3b8" font-family="JetBrains Mono, monospace">${rv}%</text>`;
        });

        // Axes & labels
        protocols.forEach((label, i) => {
            const [ax, ay] = pt(i, maxV);
            svg += `<line x1="${cx}" y1="${cy}" x2="${ax.toFixed(1)}" y2="${ay.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
            const angle = -Math.PI / 2 + (2 * Math.PI * i) / N;
            const lx = cx + (R + 24) * Math.cos(angle);
            const ly = cy + (R + 20) * Math.sin(angle);
            const anchor = Math.abs(Math.cos(angle)) < 0.15 ? 'middle' : (Math.cos(angle) > 0 ? 'start' : 'end');
            svg += `<text x="${lx.toFixed(1)}" y="${(ly + 4).toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="600" fill="#334155">${label}</text>`;
        });

        // Draw series back-to-front so FreqDA-MoE is on top
        [...radarSeries].reverse().forEach(s => {
            if (hidden.has(s.name)) return;
            const coords = s.values.map((v, i) => pt(i, v));
            const poly = coords.map(c => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(' ');
            svg += `<polygon points="${poly}" fill="${s.fill}" stroke="${s.color}" stroke-width="${s.strokeWidth}" stroke-dasharray="${s.dash}"/>`;
            coords.forEach(([x, y], i) => {
                const rad = s.name.startsWith('FreqDA') ? 4.6 : 3.2;
                svg += `<circle class="radar-pt" data-series="${s.name}" data-proto="${protocols[i]}" data-val="${s.values[i].toFixed(2)}" data-color="${s.color}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${rad}" fill="${s.color}" stroke="#fff" stroke-width="1.4" style="cursor:pointer;"/>`;
            });
        });

        svg += `</svg>`;
        stage.innerHTML = svg;

        stage.querySelectorAll('.radar-pt').forEach(c => {
            c.addEventListener('mouseenter', e => {
                showTip(e, `<strong style="color:#93c5fd">${c.dataset.series}</strong><br>${c.dataset.proto}: <b>${c.dataset.val}% mIoU</b>`);
            });
            c.addEventListener('mousemove', e => {
                showTip(e, `<strong style="color:#93c5fd">${c.dataset.series}</strong><br>${c.dataset.proto}: <b>${c.dataset.val}% mIoU</b>`);
            });
            c.addEventListener('mouseleave', hideTip);
        });

        // Legend with toggle
        legendEl.innerHTML = radarSeries.map(s => `
            <span class="legend-item ${hidden.has(s.name) ? 'muted' : ''}" data-toggle="${s.name}">
                <span class="legend-swatch" style="background:${s.color}"></span>
                <span>${s.name}</span>
            </span>
        `).join('');
        legendEl.querySelectorAll('.legend-item').forEach(item => {
            item.addEventListener('click', () => {
                const name = item.dataset.toggle;
                if (hidden.has(name)) hidden.delete(name);
                else if (radarSeries.length - hidden.size > 1) hidden.add(name);
                renderRadar();
            });
        });
    }

    function renderEfficiency() {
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

            // Careful non-overlapping labels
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
            if (mode === 'radar') renderRadar();
            else renderEfficiency();
        });
    });

    renderRadar();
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

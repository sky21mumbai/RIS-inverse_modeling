/**
 * RIS AI Inverse Design Platform - Web App Logic.
 * Handles interactive Chart.js spectrum plotting, API requests, and 8x4 RIS pixel grid rendering.
 */

let chart = null;
const freqGrid = Array.from({ length: 201 }, (_, i) => (4.0 + i * 0.08).toFixed(2));
let targetReal = new Array(201).fill(-1.0);
let targetImag = new Array(201).fill(0.0);

document.addEventListener("DOMContentLoaded", () => {
  initChart();
  loadPreset('dual_dip');
});

function initChart() {
  const ctx = document.getElementById('spectrumChart').getContext('2d');
  chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: freqGrid,
      datasets: [
        {
          label: 'Target Real(S11)',
          data: targetReal,
          borderColor: '#38bdf8',
          borderWidth: 2,
          pointRadius: 0,
        },
        {
          label: 'Target Imag(S11)',
          data: targetImag,
          borderColor: '#818cf8',
          borderWidth: 2,
          pointRadius: 0,
        },
        {
          label: 'Predicted Real(S11)',
          data: [],
          borderColor: '#f43f5e',
          borderWidth: 2,
          borderDash: [5, 5],
          pointRadius: 0,
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          title: { display: true, text: 'Frequency (GHz)', color: '#94a3b8' },
          ticks: { color: '#94a3b8', maxTicksLimit: 10 }
        },
        y: {
          title: { display: true, text: 'S11 Coefficient', color: '#94a3b8' },
          ticks: { color: '#94a3b8' },
          min: -1.2,
          max: 1.2
        }
      },
      plugins: {
        legend: { labels: { color: '#f8fafc' } }
      }
    }
  });
}

function loadPreset(type) {
  const freqs = freqGrid.map(Number);
  if (type === 'single_dip') {
    targetReal = freqs.map(f => -1.0 + 0.9 / (1.0 + Math.pow(15.0 * (f/8.5 - 8.5/f), 2)));
    targetImag = freqs.map(f => -0.9 * 15.0 * (f/8.5 - 8.5/f) / (1.0 + Math.pow(15.0 * (f/8.5 - 8.5/f), 2)));
  } else if (type === 'dual_dip') {
    targetReal = freqs.map(f => -1.0 + 0.8 / (1.0 + Math.pow(15.0 * (f/8.5 - 8.5/f), 2)) + 0.6 / (1.0 + Math.pow(20.0 * (f/14.5 - 14.5/f), 2)));
    targetImag = freqs.map(f => -0.8 * 15.0 * (f/8.5 - 8.5/f) / (1.0 + Math.pow(15.0 * (f/8.5 - 8.5/f), 2)));
  } else if (type === 'wide_band') {
    targetReal = freqs.map(f => -1.0 + 0.95 / (1.0 + Math.pow(5.0 * (f/10.0 - 10.0/f), 2)));
    targetImag = freqs.map(f => -0.95 * 5.0 * (f/10.0 - 10.0/f) / (1.0 + Math.pow(5.0 * (f/10.0 - 10.0/f), 2)));
  }

  chart.data.datasets[0].data = targetReal;
  chart.data.datasets[1].data = targetImag;
  chart.update();
}

async function runInverseDesign() {
  const statusText = document.getElementById('statusText');
  statusText.innerText = "⏳ Generating candidate binary topologies...";

  const fullS11 = [...targetReal, ...targetImag];
  const erVal = parseFloat(document.getElementById('substrateErSelect').value);
  const hVal = parseFloat(document.getElementById('substrateHeightInput').value);
  const fabEnforce = document.getElementById('fabConstraintsToggle').checked;

  try {
    const resp = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target_s11: fullS11,
        num_candidates: 100,
        substrate_er: erVal,
        substrate_h: hVal,
        enforce_fab_constraints: fabEnforce,
      })
    });

    const data = await resp.json();
    if (data.status === 'success') {
      renderGrids(data.top_candidates);
      renderMetricsTable(data.top_candidates);
      chart.data.datasets[2].data = data.top_candidates[0].predicted_s11.slice(0, 201);
      chart.update();
      statusText.innerText = `✓ Generated ${data.top_candidates.length} top designs (Top-1 MSE: ${data.top_candidates[0].s11_mse.toFixed(6)})`;
    } else {
      statusText.innerText = "❌ Generation failed.";
    }
  } catch (err) {
    statusText.innerText = "⚠️ Demo server offline. Displaying local preview.";
    renderFallbackGrids();
  }
}

function renderGrids(candidates) {
  const container = document.getElementById('gridsContainer');
  container.innerHTML = '';

  candidates.slice(0, 4).forEach((cand, idx) => {
    const wrapper = document.createElement('div');
    wrapper.className = 'ris-grid-wrapper';

    const title = document.createElement('span');
    title.style.fontSize = '0.8rem';
    title.style.color = '#cbd5e1';
    title.innerText = `Rank #${idx + 1} (MSE: ${cand.s11_mse.toFixed(4)})`;

    const grid = document.createElement('div');
    grid.className = 'ris-grid';

    cand.topology.forEach(val => {
      const p = document.createElement('div');
      p.className = `pixel ${val === 1 ? 'on' : 'off'}`;
      grid.appendChild(p);
    });

    wrapper.appendChild(title);
    wrapper.appendChild(grid);
    container.appendChild(wrapper);
  });
}

function renderMetricsTable(candidates) {
  const tbody = document.getElementById('metricsTableBody');
  tbody.innerHTML = '';

  candidates.forEach((cand, idx) => {
    const tr = document.createElement('tr');
    const onesCount = cand.topology.filter(x => x === 1).length;
    tr.innerHTML = `
      <td>#${idx + 1}</td>
      <td style="color: #38bdf8; font-weight: 600;">${cand.s11_mse.toFixed(6)}</td>
      <td>${onesCount} / 32</td>
      <td>${(Math.exp(-cand.s11_mse / 0.05) * 100).toFixed(1)}%</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderFallbackGrids() {
  const dummyTopologies = [
    [1,0,1,0,0,1,0,1,1,1,0,0,0,0,1,1,1,0,1,0,0,1,0,1,1,1,0,0,0,0,1,1],
    [0,1,0,1,1,0,1,0,0,0,1,1,1,1,0,0,0,1,0,1,1,0,1,0,0,0,1,1,1,1,0,0],
  ];
  const candidates = dummyTopologies.map((top, i) => ({
    topology: top,
    s11_mse: 0.0012 + i * 0.0005,
    predicted_s11: targetReal
  }));
  renderGrids(candidates);
  renderMetricsTable(candidates);
}

/* ================================================================
   AgriSmart AI - Frontend JavaScript
   ================================================================ */

const API_BASE = '';   // same origin (Flask)
let currentUser = null;

// ── Auth ──────────────────────────────────────────────────────
function checkAuth() {
  const userStr = localStorage.getItem('agrismart_user');
  if (userStr) {
    currentUser = JSON.parse(userStr);
    document.getElementById('authSection').classList.add('hidden');
    document.getElementById('mainNav').classList.remove('hidden');
    document.getElementById('homeSection').classList.remove('hidden');
    loadProfile();
  } else {
    document.getElementById('authSection').classList.remove('hidden');
    document.getElementById('mainNav').classList.add('hidden');
    document.getElementById('homeSection').classList.add('hidden');
    document.getElementById('historySection').classList.add('hidden');
    document.getElementById('aboutSection').classList.add('hidden');
    document.getElementById('profileSection').classList.add('hidden');
  }
}

function toggleAuth(e) {
  if (e) e.preventDefault();
  document.getElementById('loginForm').classList.toggle('hidden');
  document.getElementById('registerForm').classList.toggle('hidden');
}

async function handleLogin() {
  const u = document.getElementById('loginUser').value;
  const p = document.getElementById('loginPass').value;
  if(!u || !p) return alert("Enter credentials");
  
  try {
    const res = await fetch(`${API_BASE}/api/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({username: u, password: p})
    });
    const data = await res.json();
    if(data.success) {
      localStorage.setItem('agrismart_user', JSON.stringify(data.user));
      checkAuth();
    } else {
      alert(data.error || "Login failed");
    }
  } catch(e) {
    alert("Error logging in");
  }
}

async function handleRegister() {
  const u = document.getElementById('regUser').value;
  const p = document.getElementById('regPass').value;
  if(!u || !p) return alert("Enter credentials");
  
  try {
    const res = await fetch(`${API_BASE}/api/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({username: u, password: p})
    });
    const data = await res.json();
    if(data.success) {
      alert("Registered successfully! Please login.");
      toggleAuth();
    } else {
      alert(data.error || "Registration failed");
    }
  } catch(e) {
    alert("Error registering");
  }
}

function logout() {
  localStorage.removeItem('agrismart_user');
  currentUser = null;
  checkAuth();
}

async function loadProfile() {
  if(!currentUser) return;
  try {
    const res = await fetch(`${API_BASE}/api/profile/${currentUser.username}`);
    const data = await res.json();
    if(data.success) {
      const u = data.user;
      document.getElementById('profUsernameDisplay').textContent = u.username;
      document.getElementById('profJoinedDisplay').textContent = u.joined_date;
      document.getElementById('profLocation').value = u.location;
      document.getElementById('profArea').value = u.farm_area;
      document.getElementById('profSoil').value = u.primary_soil;
    }
  } catch(e) { console.error(e); }
}

async function saveProfile() {
  if(!currentUser) return;
  const loc = document.getElementById('profLocation').value;
  const area = parseFloat(document.getElementById('profArea').value);
  const soil = document.getElementById('profSoil').value;
  
  const btn = document.querySelector('#profileSection .predict-btn');
  const prevText = btn.textContent;
  btn.textContent = 'Saving...';
  
  try {
    const res = await fetch(`${API_BASE}/api/profile/${currentUser.username}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({location: loc, farm_area: area, primary_soil: soil})
    });
    const data = await res.json();
    if(data.success) {
      alert("Profile updated successfully!");
    } else {
      alert("Failed to update profile");
    }
  } catch(e) {
    alert("Error saving profile");
  } finally {
    btn.textContent = prevText;
  }
}

// ── Slider ↔ Number sync ──────────────────────────────────────
function syncInput(sliderId, numId) {
  document.getElementById(numId).value = document.getElementById(sliderId).value;
}
function syncSlider(numId, sliderId) {
  document.getElementById(sliderId).value = document.getElementById(numId).value;
}

// ── Presets ───────────────────────────────────────────────────
const PRESETS = {
  rice:   { soil: 'Clay',       ph: 6.2,  rainfall: 200, temperature: 28, humidity: 80, land: 5 },
  cotton: { soil: 'Black Soil', ph: 7.0,  rainfall: 75,  temperature: 30, humidity: 55, land: 8 },
  coffee: { soil: 'Loam',       ph: 5.8,  rainfall: 180, temperature: 22, humidity: 75, land: 3 },
  banana: { soil: 'Clay',       ph: 6.0,  rainfall: 160, temperature: 32, humidity: 85, land: 2 },
};

function loadPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  document.getElementById('soilType').value = p.soil;
  setSliderNum('phSlider',       'ph',          p.ph);
  setSliderNum('rainfallSlider', 'rainfall',    p.rainfall);
  setSliderNum('tempSlider',     'temperature', p.temperature);
  setSliderNum('humidSlider',    'humidity',    p.humidity);
  setSliderNum('landSlider',     'landArea',    p.land);
}

function setSliderNum(sliderId, numId, val) {
  document.getElementById(sliderId).value = val;
  document.getElementById(numId).value    = val;
}

// ── Load model results on page start ─────────────────────────
async function loadModelResults() {
  try {
    const res  = await fetch(`${API_BASE}/results`);
    const data = await res.json();
    renderModelCards(data);
    renderWinnerBox(data);
  } catch (e) {
    console.error('Could not load model results:', e);
  }
}

function renderModelCards(data) {
  const container = document.getElementById('modelCards');
  const ar = data.all_results;
  const best = data.best_model;

  const modelDefs = [
    {
      key: 'Decision Tree', icon: '🌳', color: '#6366f1',
      type: 'Classification',
      accuracy: ar['Decision Tree']?.accuracy,
      extra: `Depth controlled, Gini impurity`,
    },
    {
      key: 'SVM', icon: '🤖', color: '#22d3ee',
      type: 'Classification',
      accuracy: ar['SVM']?.accuracy,
      extra: `Kernel: RBF, C=15, gamma=scale`,
    },
    {
      key: 'K-Means', icon: '🔵', color: '#f59e0b',
      type: 'Clustering (Feature Enhancement)',
      accuracy: null,
      extra: `${ar['K-Means']?.clusters} clusters formed`,
      special: ar['K-Means']?.note,
    },
    {
      key: 'LWR', icon: '📈', color: '#10b981',
      type: 'Regression (Yield Prediction)',
      accuracy: ar['LWR']?.r2 != null ? (Math.max(0, ar['LWR'].r2) * 100).toFixed(2) : null,
      extra: `R²=${ar['LWR']?.r2}  RMSE=${ar['LWR']?.rmse}`,
      metrics: [
        { label: 'MAE',  val: ar['LWR']?.mae  },
        { label: 'MSE',  val: ar['LWR']?.mse  },
        { label: 'RMSE', val: ar['LWR']?.rmse },
        { label: 'R²',   val: ar['LWR']?.r2   },
      ],
    },
  ];

  container.innerHTML = modelDefs.map(m => {
    const isWinner = (m.key === best) ||
                     (best === 'LWR' && m.key === 'LWR') ||
                     (best === 'SVM (RBF)' && m.key === 'SVM');
    const accDisplay = m.accuracy != null
      ? `<div class="mc-accuracy">${m.accuracy}%</div>
         <div class="mc-accuracy-label">${m.key === 'LWR' ? 'R² as Accuracy' : 'Accuracy'}</div>`
      : `<div class="mc-accuracy" style="font-size:1rem;color:var(--text-muted)">Unsupervised</div>
         <div class="mc-accuracy-label">Feature Enhancement</div>`;

    const metrics = m.metrics
      ? `<div class="mc-metrics">${m.metrics.map(x => `<span class="mc-metric">${x.label}: ${x.val}</span>`).join('')}</div>`
      : '';

    return `
      <div class="mc-card ${isWinner ? 'winner' : ''}">
        ${isWinner ? '<span class="mc-tag">🏆 BEST</span>' : ''}
        <div class="mc-icon">${m.icon}</div>
        <div class="mc-name" style="color:${m.color}">${m.key}</div>
        <div class="mc-type">${m.type}</div>
        ${accDisplay}
        ${metrics}
        <div style="font-size:0.72rem;color:var(--text-muted);margin-top:8px">${m.extra}</div>
      </div>`;
  }).join('');
}

function renderWinnerBox(data) {
  const box = document.getElementById('winnerBox');
  box.innerHTML = `
    <div style="font-size:2.5rem;margin-bottom:8px">🏆</div>
    <h3>The Best Model is <span style="color:var(--amber)">${data.best_model}</span></h3>
    <div class="winner-acc">${data.best_accuracy}%</div>
    <div class="winner-sub">
      ${data.best_model === 'LWR'
        ? 'R² Score (regression accuracy on yield prediction)'
        : 'Classification accuracy on held-out test set'}
    </div>`;
}

// ── Form Submission ───────────────────────────────────────────
document.getElementById('predictForm').addEventListener('submit', async function (e) {
  e.preventDefault();

  const soil = document.getElementById('soilType').value;
  if (!soil) { alert('Please select a soil type.'); return; }

  const payload = {
    soil_type:   soil,
    ph:          parseFloat(document.getElementById('ph').value),
    rainfall:    parseFloat(document.getElementById('rainfall').value),
    temperature: parseFloat(document.getElementById('temperature').value),
    humidity:    parseFloat(document.getElementById('humidity').value),
    land_area:   parseFloat(document.getElementById('landArea').value),
  };

  // Loading state
  const btn    = document.getElementById('predictBtn');
  const loader = document.getElementById('btnLoader');
  const btnTxt = btn.querySelector('.btn-text');
  btn.disabled = true;
  loader.classList.remove('hidden');
  btnTxt.textContent = 'Analysing...';

  try {
    const res  = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok || data.error) {
      alert(`Prediction error: ${data.error || 'Unknown error'}`);
      return;
    }
    renderResults(data, payload);

    // Scroll to results
    document.getElementById('resultsPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });

  } catch (err) {
    alert(`Network error: ${err.message}`);
  } finally {
    btn.disabled = false;
    loader.classList.add('hidden');
    btnTxt.textContent = 'Predict Crop & Yield';
  }
});

// ── Render prediction results ─────────────────────────────────
function renderResults(data, inputs) {
  const panel = document.getElementById('resultsPanel');
  panel.classList.remove('hidden');

  // ─ Top 3 crop cards ─
  const ranks = ['🥇', '🥈', '🥉'];
  const rankClass = ['rank-1', 'rank-2', 'rank-3'];
  document.getElementById('cropCards').innerHTML = data.top3_crops.map((c, i) => `
    <div class="crop-card ${rankClass[i]}">
      <div class="crop-icon">${c.icon || '🌱'}</div>
      <div class="crop-name">${c.crop}</div>
      <div class="crop-conf" style="color:${c.color || '#10b981'}">${c.confidence.toFixed(1)}%</div>
      <div class="crop-rank">${ranks[i]} Confidence</div>
      ${c.tip ? `<div class="crop-tip">${c.tip}</div>` : ''}
    </div>`).join('');

  // ─ Yield & Profit ─
  const profit = data.est_profit?.toLocaleString('en-IN') ?? 'N/A';
  document.getElementById('yieldGrid').innerHTML = `
    <div class="yield-card">
      <div class="yield-val" style="color:var(--emerald)">${data.yield_lwr}</div>
      <div class="yield-unit">tonnes / hectare</div>
      <div class="yield-label">LWR Yield Prediction</div>
    </div>
    <div class="yield-card">
      <div class="yield-val" style="color:var(--cyan)">${data.total_yield}</div>
      <div class="yield-unit">tonnes total</div>
      <div class="yield-label">For ${data.land_area} ha</div>
    </div>
    <div class="yield-card">
      <div class="yield-val" style="color:var(--amber); font-size:1.5rem">₹${profit}</div>
      <div class="yield-unit">estimated</div>
      <div class="yield-label">Profit (market price)</div>
    </div>
    <div class="yield-card">
      <div class="yield-val" style="color:var(--violet)">${data.yield_lr}</div>
      <div class="yield-unit">tonnes / hectare</div>
      <div class="yield-label">Linear Reg (baseline)</div>
    </div>`;

  // ─ Summary ─
  document.getElementById('summaryGrid').innerHTML = [
    { key: 'Soil Type',    val: inputs.soil_type },
    { key: 'pH Value',     val: inputs.ph },
    { key: 'Rainfall',     val: `${inputs.rainfall} mm` },
    { key: 'Temperature',  val: `${inputs.temperature} °C` },
    { key: 'Humidity',     val: `${inputs.humidity} %` },
    { key: 'Land Area',    val: `${inputs.land_area} ha` },
    { key: 'K-Means Cluster', val: `Cluster ${data.cluster}` },
  ].map(x => `
    <div class="summary-item">
      <div class="summary-key">${x.key}</div>
      <div class="summary-val">${x.val}</div>
    </div>`).join('');

  // ─ Model info ─
  document.getElementById('modelInfoBox').innerHTML = `
    <span style="font-size:1.4rem">🤖</span>
    <div>
      <strong>Prediction by:</strong> ${data.best_model}
      &nbsp;|&nbsp; <strong>Accuracy:</strong> ${data.best_accuracy}%
      &nbsp;|&nbsp; <strong>K-Means cluster:</strong> ${data.cluster} (feature enhancement applied)
    </div>`;
}

// ── Init ─────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  checkAuth();
  loadModelResults();
});

// ── Navigation Tabs ───────────────────────────────────────────
function switchTab(e, sectionId) {
  e.preventDefault();
  
  // Update nav links
  document.querySelectorAll('.nav-link').forEach(link => link.classList.remove('active'));
  e.target.classList.add('active');

  // Update sections
  document.querySelectorAll('.page-section').forEach(sec => sec.classList.add('hidden'));
  document.getElementById(sectionId + 'Section').classList.remove('hidden');

  if (sectionId === 'history') {
    loadHistory();
  }
}

// ── Load History ──────────────────────────────────────────────
async function loadHistory() {
  const tbody = document.getElementById('historyBody');
  tbody.innerHTML = '<tr><td colspan="8" style="text-align:center">Loading...</td></tr>';
  
  try {
    const res = await fetch(`${API_BASE}/api/history`);
    const data = await res.json();
    
    if (data.error) {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; color:var(--rose);">${data.error}</td></tr>`;
      return;
    }
    
    if (!data || data.length === 0) {
      tbody.innerHTML = '<tr><td colspan="8" style="text-align:center">No prediction history yet.</td></tr>';
      return;
    }
    
    tbody.innerHTML = data.map(r => `
      <tr>
        <td>${r.timestamp}</td>
        <td>${r.soil_type}</td>
        <td>${r.ph}</td>
        <td>${r.rainfall}</td>
        <td>${r.temperature}</td>
        <td><strong style="color:var(--emerald)">${r.best_crop}</strong></td>
        <td>${r.yield_lwr}</td>
        <td>₹${r.est_profit.toLocaleString('en-IN')}</td>
      </tr>
    `).join('');
  } catch (err) {
    console.error(err);
    tbody.innerHTML = '<tr><td colspan="8" style="text-align:center; color:var(--rose);">Error loading history.</td></tr>';
  }
}


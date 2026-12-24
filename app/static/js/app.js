// ==============================================================================
// SOV-FEDAML Dashboard Client Application
// ==============================================================================

let chartF1PrAuc = null;
let chartFnr = null;
let activeSimulationId = null;
let pollInterval = null;

document.addEventListener("DOMContentLoaded", async () => {
    await window.clerkReady;
    initCharts();
    fetchStats();
    fetchBankTaxonomy();
    fetchSimulations();
    setupEventListeners();

    // Auto-refresh stats periodically
    setInterval(fetchStats, 10000);
});

// Initialize Chart.js instances
function initCharts() {
    const ctxF1 = document.getElementById("chart-f1-prauc").getContext("2d");
    const ctxFnr = document.getElementById("chart-fnr").getContext("2d");

    chartF1PrAuc = new Chart(ctxF1, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "SOV-FEDAML F1",
                    data: [],
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56, 189, 248, 0.15)",
                    borderWidth: 2.5,
                    tension: 0.2,
                    fill: false
                },
                {
                    label: "PR-AUC (Avg Prec)",
                    data: [],
                    borderColor: "#4ade80",
                    borderWidth: 2,
                    borderDash: [5, 5],
                    tension: 0.2,
                    fill: false
                },
                {
                    label: "Isolated Baseline F1",
                    data: [],
                    borderColor: "#f87171",
                    borderWidth: 1.8,
                    borderDash: [3, 3],
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#94a3b8", font: { size: 10 } } }
            },
            scales: {
                x: {
                    grid: { color: "#1e293b" },
                    ticks: { color: "#94a3b8", font: { size: 10 } }
                },
                y: {
                    min: 0,
                    max: 1.0,
                    grid: { color: "#1e293b" },
                    ticks: { color: "#94a3b8", font: { size: 10 } }
                }
            }
        }
    });

    chartFnr = new Chart(ctxFnr, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "SOV-FEDAML FNR (Miss Rate)",
                    data: [],
                    borderColor: "#ef4444",
                    backgroundColor: "rgba(239, 68, 68, 0.15)",
                    borderWidth: 2.5,
                    tension: 0.2,
                    fill: true
                },
                {
                    label: "Isolated Baseline FNR",
                    data: [],
                    borderColor: "#94a3b8",
                    borderWidth: 1.8,
                    borderDash: [3, 3],
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#94a3b8", font: { size: 10 } } }
            },
            scales: {
                x: {
                    grid: { color: "#1e293b" },
                    ticks: { color: "#94a3b8", font: { size: 10 } }
                },
                y: {
                    min: 0,
                    max: 1.0,
                    grid: { color: "#1e293b" },
                    ticks: { color: "#94a3b8", font: { size: 10 } }
                }
            }
        }
    });
}

// Fetch aggregate statistics from PostgreSQL
async function fetchStats() {
    try {
        const res = await fetch("/api/v1/stats");
        if (res.ok) {
            const data = await res.json();
            document.getElementById("stat-total-sims").innerText = data.total_simulations;
            document.getElementById("stat-completed-sims").innerText = `${data.completed_simulations} completed`;
            document.getElementById("stat-total-tx").innerText = data.total_transactions_scored;
            document.getElementById("stat-flagged-tx").innerText = `${data.flagged_illicit_alerts} flagged`;
        }
    } catch (err) {
        console.error("Failed to fetch stats", err);
    }
}

// Fetch bank silo taxonomy
async function fetchBankTaxonomy() {
    try {
        const res = await fetch("/api/v1/banks/taxonomy");
        if (res.ok) {
            const banks = await res.json();
            const container = document.getElementById("bank-taxonomy-container");
            container.innerHTML = banks.map(b => `
                <div class="p-3 bg-slate-900/80 rounded-xl border border-slate-800 space-y-1">
                    <div class="flex items-center justify-between">
                        <span class="font-bold text-cyan-400">${b.silo}: ${b.name}</span>
                        <span class="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">${b.baseline_fraud_rate}</span>
                    </div>
                    <p class="text-[11px] text-slate-400">${b.operational_profile}</p>
                    <div class="text-[10px] text-amber-400/90 font-mono">Typology: ${b.aml_typology}</div>
                </div>
            `).join("");
        }
    } catch (err) {
        console.error("Failed to fetch bank taxonomy", err);
    }
}

// Setup Event Listeners
function setupEventListeners() {
    // Form submission
    const form = document.getElementById("simulation-form");
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        await startSimulation();
    });

    // Refresh button
    document.getElementById("btn-refresh").addEventListener("click", () => {
        if (activeSimulationId) {
            loadSimulationDetails(activeSimulationId);
        }
        fetchSimulations();
    });

    // Transaction risk score button
    document.getElementById("btn-score-tx").addEventListener("click", async () => {
        await evaluateTransactionRisk();
    });

    document.getElementById("btn-view-plot").addEventListener("click", downloadPrivateArtifact);
    document.getElementById("btn-view-json").addEventListener("click", downloadPrivateArtifact);
}

async function downloadPrivateArtifact(event) {
    event.preventDefault();
    const url = event.currentTarget.href;
    if (!url || url.endsWith("#")) return;
    try {
        const response = await window.apiFetch(url);
        if (!response.ok) throw new Error("Artifact download failed");
        const objectUrl = URL.createObjectURL(await response.blob());
        window.open(objectUrl, "_blank", "noopener");
        setTimeout(() => URL.revokeObjectURL(objectUrl), 60_000);
    } catch (error) {
        console.error(error);
        alert("Could not load this simulation artifact.");
    }
}

// Start simulation run
async function startSimulation() {
    const name = document.getElementById("sim-name").value;
    const rounds = parseInt(document.getElementById("sim-rounds").value, 10);
    const alpha = parseFloat(document.getElementById("sim-alpha").value);
    const dp_mode = document.getElementById("sim-dp-mode").value;
    const noise_multiplier = parseFloat(document.getElementById("sim-noise").value);
    const seedsStr = document.getElementById("sim-seeds").value;
    const seeds = seedsStr.split(" ").map(s => parseInt(s.trim(), 10)).filter(s => !isNaN(s));

    const payload = {
        name,
        rounds,
        alpha,
        dp_mode,
        noise_multiplier,
        seeds: seeds.length > 0 ? seeds : [42],
        epochs: 2,
        lr: 0.005,
        max_grad_norm: 1.0,
        target_delta: 1e-5,
        num_nodes: 5000,
        num_banks: 5
    };

    const submitBtn = document.getElementById("btn-submit-sim");
    submitBtn.disabled = true;
    submitBtn.innerHTML = `
        <svg class="animate-spin -ml-1 mr-2 h-4 w-4 text-white" fill="none" viewBox="0 0 24 24">
            <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
            <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
        </svg>
        <span>Starting Run...</span>
    `;

    try {
        const res = await window.apiFetch("/api/v1/simulations", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        if (res.ok) {
            const data = await res.json();
            activeSimulationId = data.id;
            updateStatusIndicator("RUNNING");
            startPolling(data.id);
            fetchSimulations();
        } else {
            alert("Failed to start simulation");
        }
    } catch (err) {
        console.error("Error starting simulation", err);
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = `<i data-lucide="play" class="w-4 h-4"></i><span>Start Federated Training</span>`;
        lucide.createIcons();
    }
}

// Poll simulation status
function startPolling(simId) {
    if (pollInterval) clearInterval(pollInterval);

    pollInterval = setInterval(async () => {
        const sim = await loadSimulationDetails(simId);
        if (sim && (sim.status === "COMPLETED" || sim.status === "FAILED")) {
            clearInterval(pollInterval);
            fetchSimulations();
            fetchStats();
        }
    }, 2000);
}

// Load and plot simulation details
async function loadSimulationDetails(simId) {
    try {
        const res = await window.apiFetch(`/api/v1/simulations/${simId}`);
        if (!res.ok) return null;

        const sim = await res.json();
        activeSimulationId = sim.id;
        document.getElementById("current-sim-title").innerText = `${sim.name} (${sim.dp_mode.toUpperCase()})`;
        updateStatusIndicator(sim.status);

        // Update plot & JSON buttons
        document.getElementById("btn-view-plot").href = `/api/v1/simulations/${sim.id}/plot`;
        document.getElementById("btn-view-json").href = `/api/v1/simulations/${sim.id}/json`;

        // Update Charts
        if (sim.aggregated_history) {
            const hist = sim.aggregated_history;
            const rounds = hist.rounds || [];
            const labels = rounds.map(r => `R${r}`);

            // Chart 1: F1 and PR-AUC
            chartF1PrAuc.data.labels = labels;
            chartF1PrAuc.data.datasets[0].data = hist.f1_mean || [];
            chartF1PrAuc.data.datasets[1].data = hist.pr_auc_mean || [];
            
            const baseF1 = hist.baseline_f1_mean || 0;
            chartF1PrAuc.data.datasets[2].data = Array(labels.length).fill(baseF1);
            chartF1PrAuc.update();

            // Chart 2: FNR
            chartFnr.data.labels = labels;
            chartFnr.data.datasets[0].data = hist.fnr_mean || [];
            const baseFnr = hist.baseline_fnr_mean || 0;
            chartFnr.data.datasets[1].data = Array(labels.length).fill(baseFnr);
            chartFnr.update();

        } else if (sim.rounds_data && sim.rounds_data.length > 0) {
            const labels = sim.rounds_data.map(r => `R${r.round_number}`);
            chartF1PrAuc.data.labels = labels;
            chartF1PrAuc.data.datasets[0].data = sim.rounds_data.map(r => r.f1);
            chartF1PrAuc.data.datasets[1].data = sim.rounds_data.map(r => r.pr_auc);
            chartF1PrAuc.update();

            chartFnr.data.labels = labels;
            chartFnr.data.datasets[0].data = sim.rounds_data.map(r => r.fnr);
            chartFnr.update();
        }

        return sim;
    } catch (err) {
        console.error("Error loading simulation details", err);
        return null;
    }
}

function updateStatusIndicator(status) {
    const badge = document.getElementById("sim-status-indicator");
    badge.innerText = status;
    if (status === "RUNNING") {
        badge.className = "text-xs px-2.5 py-1 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800 animate-pulse";
    } else if (status === "COMPLETED") {
        badge.className = "text-xs px-2.5 py-1 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800";
    } else if (status === "FAILED") {
        badge.className = "text-xs px-2.5 py-1 rounded-full bg-red-950 text-red-400 border border-red-800";
    } else {
        badge.className = "text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-300";
    }
}

// Fetch historical simulations from PostgreSQL table
async function fetchSimulations() {
    try {
        const res = await window.apiFetch("/api/v1/simulations");
        if (res.ok) {
            const sims = await res.json();
            const tbody = document.getElementById("simulations-table-body");
            if (sims.length === 0) {
                tbody.innerHTML = `<tr><td colspan="8" class="py-4 text-center text-slate-500">No simulations found in database. Start a new run!</td></tr>`;
                return;
            }

            tbody.innerHTML = sims.map(s => {
                const f1 = s.final_metrics?.f1?.sov_fedaml ? s.final_metrics.f1.sov_fedaml.toFixed(3) : "--";
                const fnr = s.final_metrics?.fnr?.sov_fedaml ? s.final_metrics.fnr.sov_fedaml.toFixed(3) : "--";
                const created = new Date(s.created_at).toLocaleTimeString();
                const statusColor = s.status === "COMPLETED" ? "text-emerald-400" : (s.status === "RUNNING" ? "text-cyan-400 animate-pulse" : "text-slate-400");

                return `
                    <tr class="hover:bg-slate-800/50 cursor-pointer transition" onclick="loadSimulationDetails('${s.id}')">
                        <td class="py-2.5 px-3 font-semibold text-white">${s.name}</td>
                        <td class="py-2.5 px-3 uppercase font-mono text-[11px] text-purple-400">${s.dp_mode}</td>
                        <td class="py-2.5 px-3">${s.rounds}</td>
                        <td class="py-2.5 px-3 font-bold ${statusColor}">${s.status}</td>
                        <td class="py-2.5 px-3 text-cyan-400 font-semibold">${f1}</td>
                        <td class="py-2.5 px-3 text-red-400 font-semibold">${fnr}</td>
                        <td class="py-2.5 px-3 text-slate-400">${created}</td>
                        <td class="py-2.5 px-3 text-right space-x-1">
                            <button onclick="event.stopPropagation(); loadSimulationDetails('${s.id}')" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300">View</button>
                        </td>
                    </tr>
                `;
            }).join("");

            // If no active simulation, load first one
            if (!activeSimulationId && sims.length > 0) {
                loadSimulationDetails(sims[0].id);
            }
        }
    } catch (err) {
        console.error("Failed to fetch simulations", err);
    }
}

// Real-Time AML Transaction Risk Inference
async function evaluateTransactionRisk() {
    const preset = document.getElementById("inf-preset").value;
    const amount = parseFloat(document.getElementById("inf-amount").value) || 25000;
    const channel = document.getElementById("inf-channel").value;

    const payload = {
        amount,
        channel,
        jurisdiction: "Cross-Border Wire",
        typology_preset: preset,
        simulation_id: activeSimulationId
    };

    try {
        const res = await window.apiFetch("/api/v1/inference/score", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        if (res.ok) {
            const data = await res.json();
            const pct = (data.risk_score * 100).toFixed(2);
            document.getElementById("risk-prob-value").innerText = `${pct}%`;
            document.getElementById("risk-confidence").innerText = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

            const badge = document.getElementById("risk-badge");
            if (data.is_flagged) {
                badge.innerText = "ILLICIT / SUSPICIOUS ALERT";
                badge.className = "px-2.5 py-0.5 rounded text-xs font-bold bg-red-950 text-red-400 border border-red-800 animate-pulse";
            } else {
                badge.innerText = "LOW RISK / CLEARED";
                badge.className = "px-2.5 py-0.5 rounded text-xs font-bold bg-emerald-950 text-emerald-400 border border-emerald-800";
            }

            document.getElementById("alert-reason-text").innerText = data.alert_reason;
            document.getElementById("typology-indicators-text").innerHTML = `
                <span>Structuring Index: <b>${data.typology_indicators.layering_structuring_index}</b></span> | 
                <span>Velocity Index: <b>${data.typology_indicators.smurfing_velocity_index}</b></span> |
                <span>Anomaly Magnitude: <b>${data.typology_indicators.embedding_anomaly_magnitude}</b></span>
            `;

            fetchStats();
        }
    } catch (err) {
        console.error("Error evaluating risk", err);
    }
}

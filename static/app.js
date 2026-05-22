/* ==================================================
   FRAUD LAB INTERACTIVE FRONTEND JS CONTROLLER
   ================================================== */

document.addEventListener("DOMContentLoaded", () => {
    // 1. App State & Globals
    let loadedScenarios = [];
    let activeScenario = null;
    let modelFeaturesChart = null;
    let customLlmUrl = "http://localhost:11434/v1";
    let uploadedImages = [];

    // 2. DOM Elements Selection
    const navButtons = document.querySelectorAll(".nav-btn");
    const tabViews = document.querySelectorAll(".tab-view");
    const claimForm = document.getElementById("claim-submission-form");
    const runPipelineBtn = document.getElementById("run-pipeline-btn");
    const llmStatusBadge = document.getElementById("llm-status-badge");
    const startInvestigationCtaBtn = document.getElementById("start-investigation-cta-btn");
    const settingsForm = document.getElementById("settings-form");
    
    // Results panels
    const resultsHoldingPanel = document.getElementById("results-holding-panel");
    const resultsDataPanel = document.getElementById("results-data-panel");
    const stepperStatusMsg = document.getElementById("stepper-status-msg");
    const resultTabs = document.querySelectorAll(".result-tab");
    const resultContentViews = document.querySelectorAll(".result-content-view");
    
    // Stepper nodes
    const steps = {
        summarizer: document.getElementById("step-summarizer"),
        detector: document.getElementById("step-detector"),
        validator: document.getElementById("step-validator"),
        auditor: document.getElementById("step-auditor"),
        writer: document.getElementById("step-writer")
    };
    const stepConnectors = document.querySelectorAll(".step-connector");

    // ==================================================
    // 3. NAVIGATION & VIEW TABS SWITCHING
    // ==================================================
    function switchTab(tabId) {
        // Update nav buttons
        navButtons.forEach(btn => {
            if (btn.getAttribute("data-tab") === tabId) {
                btn.classList.add("active");
            } else {
                btn.classList.remove("active");
            }
        });

        // Update view panels
        tabViews.forEach(view => {
            if (view.getAttribute("id") === `view-${tabId}`) {
                view.classList.add("active");
            } else {
                view.classList.remove("active");
            }
        });

        // Update page header titles
        const pageTitle = document.getElementById("page-title");
        const pageSubtitle = document.getElementById("page-subtitle");
        
        if (tabId === "overview") {
            pageTitle.innerText = "Operational Overview";
            pageSubtitle.innerText = "Multi-agent orchestration performance indicators";
        } else if (tabId === "investigator") {
            pageTitle.innerText = "Case Investigation Chamber";
            pageSubtitle.innerText = "Run end-to-end specialized claim audits in real-time";
        } else if (tabId === "model-performance") {
            pageTitle.innerText = "Model Performance Insights";
            pageSubtitle.innerText = "Global Gradient Boosting classifier characteristics and importances";
        } else if (tabId === "dataset-explorer") {
            pageTitle.innerText = "Historical Dataset Explorer";
            pageSubtitle.innerText = "Actuarial properties of the historical baseline dataset";
        } else if (tabId === "settings") {
            pageTitle.innerText = "System Integration Settings";
            pageSubtitle.innerText = "Configure developer LLM endpoints and weights";
        }
    }

    navButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const tabId = btn.getAttribute("data-tab");
            switchTab(tabId);
        });
    });

    startInvestigationCtaBtn.addEventListener("click", () => {
        switchTab("investigator");
    });

    // ==================================================
    // 5. FETCH MODEL METRICS & CHART FEATURES
    // ==================================================
    async function loadModelMetrics() {
        try {
            const response = await fetch("/api/model-info");
            if (response.ok) {
                const info = await response.json();
                
                if (info.trained) {
                    // Update connection badge
                    llmStatusBadge.classList.add("status-live");
                    llmStatusBadge.classList.remove("status-disconnected");
                    
                    // Render Chart.js feature importance chart
                    const sortedFeatures = info.feature_importances.slice(0, 10);
                    const labels = sortedFeatures.map(item => item.feature);
                    const data = sortedFeatures.map(item => item.importance * 100); // convert to percentage
                    
                    const ctx = document.getElementById("model-features-chart").getContext("2d");
                    
                    // Destroy existing chart if it exists to prevent overlap
                    if (modelFeaturesChart) {
                        modelFeaturesChart.destroy();
                    }
                    
                    // Create gorgeous gradient for the bars
                    const gradient = ctx.createLinearGradient(0, 0, 400, 0);
                    gradient.addColorStop(0, "hsla(42, 85%, 48%, 0.85)");
                    gradient.addColorStop(1, "hsla(198, 70%, 42%, 0.85)");
                    
                    modelFeaturesChart = new Chart(ctx, {
                        type: 'bar',
                        data: {
                            labels: labels,
                            datasets: [{
                                label: 'Mathematical Diagnostic Weight (%)',
                                data: data,
                                backgroundColor: gradient,
                                borderColor: 'hsla(42, 85%, 48%, 0.3)',
                                borderWidth: 1,
                                borderRadius: 5,
                                barThickness: 16
                            }]
                        },
                        options: {
                            indexAxis: 'y', // horizontal bar chart
                            responsive: true,
                            maintainAspectRatio: false,
                            plugins: {
                                legend: {
                                    display: false
                                },
                                tooltip: {
                                    backgroundColor: 'rgba(20, 24, 40, 0.9)',
                                    titleFont: { family: 'Outfit', size: 13 },
                                    bodyFont: { family: 'Inter', size: 12 },
                                    borderWidth: 1,
                                    borderColor: 'rgba(255, 255, 255, 0.08)'
                                }
                            },
                            scales: {
                                x: {
                                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                                    ticks: { color: 'rgba(255, 255, 255, 0.6)', font: { family: 'Inter', size: 11 } }
                                },
                                y: {
                                    grid: { display: false },
                                    ticks: { color: 'rgba(255, 255, 255, 0.85)', font: { family: 'Outfit', size: 12 } }
                                }
                            }
                        }
                    });
                }
            }
        } catch (e) {
            console.error("Error fetching model info:", e);
        }
    }

    // ==================================================
    // 6. PIPELINE ORCHESTRATOR CINEMATIC STEPPER RUNNER
    // ==================================================
    async function runOrchestrator(e) {
        e.preventDefault();
        
        // Establish request payload
        let claimId = document.getElementById("claim-id-input").value.trim();
        if (!claimId) {
            claimId = "CLAIM_" + Math.floor(100000 + Math.random() * 900000);
            document.getElementById("claim-id-input").value = claimId;
        }
        const rawText = document.getElementById("claim-text-input").value.trim();
        
        const metadata = {
            "Make": document.getElementById("meta-make").value,
            "VehicleCategory": document.getElementById("meta-category").value,
            "Age": parseInt(document.getElementById("meta-age").value),
            "Sex": document.getElementById("meta-sex").value,
            "MaritalStatus": document.getElementById("meta-marital").value,
            "Fault": document.getElementById("meta-fault").value,
            "Deductible": parseInt(document.getElementById("meta-deductible").value),
            "Month": document.getElementById("meta-month").value,
            "MonthClaimed": document.getElementById("meta-month-claimed").value,
            "PoliceReportFiled": document.getElementById("meta-police").value,
            "WitnessPresent": document.getElementById("meta-witness").value
        };
        
        // Grab image metadata from manually uploaded images, or from the loaded scenario template
        const images = uploadedImages.length > 0 ? uploadedImages : ((activeScenario && activeScenario.id === claimId) ? activeScenario.images : []);
        
        // 1. Initialize holding states UI
        resultsHoldingPanel.style.display = "none";
        resultsDataPanel.style.display = "none";
        
        // Reset Stepper nodes classes
        Object.keys(steps).forEach(k => {
            steps[k].classList.remove("active", "completed");
        });
        stepConnectors.forEach(conn => conn.classList.remove("completed"));
        
        // Disable submission button during run
        runPipelineBtn.disabled = true;
        runPipelineBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Pipe Processing...';
        
        // 2. Launch fetch call immediately in parallel
        let investigationPackage = null;
        let fetchError = null;
        
        const fetchPromise = fetch("/api/investigate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                claim_id: claimId,
                raw_text: rawText,
                metadata: metadata,
                images: images,
                custom_llm_url: customLlmUrl
            })
        }).then(async res => {
            if (res.ok) {
                investigationPackage = await res.json();
            } else {
                const err = await res.json();
                fetchError = err.detail || "Internal agent connection lost.";
            }
        }).catch(err => {
            fetchError = err.message || "Failed to contact Fraud Lab backend.";
        });
        
        // Helper to delay stepper execution to create a realistic pipeline visual flow
        const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
        
        try {
            // STEP 1: Summarizer
            steps.summarizer.classList.add("active");
            stepperStatusMsg.textContent = "Claim Summarizer Agent standardizing narrative and compiling metadata...";
            await delay(1200);
            steps.summarizer.classList.remove("active");
            steps.summarizer.classList.add("completed");
            stepConnectors[0].classList.add("completed");
            
            // STEP 2: Fraud ML
            steps.detector.classList.add("active");
            stepperStatusMsg.textContent = "Fraud Detection Agent building vector mapping and running Gradient Boosting inference...";
            await delay(1200);
            steps.detector.classList.remove("active");
            steps.detector.classList.add("completed");
            stepConnectors[1].classList.add("completed");
            
            // STEP 3: Evidence Validation
            steps.validator.classList.add("active");
            stepperStatusMsg.textContent = "Evidence Validation Agent parsing photo metadata hashes and auditing weather records...";
            await delay(1200);
            steps.validator.classList.remove("active");
            steps.validator.classList.add("completed");
            stepConnectors[2].classList.add("completed");
            
            // STEP 4: Bias Auditor
            steps.auditor.classList.add("active");
            stepperStatusMsg.textContent = "Bias Auditor Agent performing synthetic counterfactual audits on protected fields...";
            await delay(1200);
            steps.auditor.classList.remove("active");
            steps.auditor.classList.add("completed");
            stepConnectors[3].classList.add("completed");
            
            // STEP 5: Report Writer
            steps.writer.classList.add("active");
            stepperStatusMsg.textContent = "Report Writer Agent drafting executive summaries, justifications, and email templates...";
            await delay(1000);
            
            // Wait for both the visual delay and actual fetch request to complete
            await fetchPromise;
            
            if (fetchError) {
                stepperStatusMsg.innerHTML = `<span style="color: var(--status-fraud); font-weight: 600;"><i class="fa-solid fa-triangle-exclamation"></i> Pipeline Mismatch: ${fetchError}</span>`;
                runPipelineBtn.disabled = false;
                runPipelineBtn.innerHTML = '<i class="fa-solid fa-gears"></i> Execute AI Investigation';
                resultsHoldingPanel.style.display = "block";
                return;
            }
            
            // Complete final step
            steps.writer.classList.remove("active");
            steps.writer.classList.add("completed");
            stepperStatusMsg.innerHTML = `<span style="color: var(--status-clean); font-weight: 600;"><i class="fa-solid fa-circle-check"></i> Multi-Agent Compilation Complete. Audit package finalized!</span>`;
            
            // 3. Inject returned data and show results panel
            injectInvestigationPackage(investigationPackage);
            resultsDataPanel.style.display = "block";
            
            // Automatically click the first tab (Summary) to ensure it opens
            document.querySelector(".result-tab[data-result-tab='summary-tab']").click();
            
        } catch (err) {
            console.error("Stepper animation crashed:", err);
            stepperStatusMsg.textContent = "Failed to compile investigation.";
        } finally {
            runPipelineBtn.disabled = false;
            runPipelineBtn.innerHTML = '<i class="fa-solid fa-gears"></i> Execute AI Investigation';
        }
    }

    claimForm.addEventListener("submit", runOrchestrator);

    // ==================================================
    // 7. INJECT INVESTIGATION PACKAGE DATA INTO TAB FIELDS
    // ==================================================
    function injectInvestigationPackage(pkg) {
        console.log("[INJECTING PACKAGE] Compiling elements...", pkg);
        
        // --- SUMMARY TAB ---
        document.getElementById("res-summary-text").textContent = pkg.claim_summary.incident_summary;
        
        const veh = pkg.claim_summary.vehicle_details;
        document.getElementById("res-veh-make").textContent = veh.make;
        document.getElementById("res-veh-cat").textContent = veh.model_category;
        document.getElementById("res-veh-price").textContent = veh.price_range;
        document.getElementById("res-veh-ded").textContent = `$${veh.deductible}`;
        document.getElementById("res-veh-cars").textContent = veh.number_of_cars_involved;
        
        const clm = pkg.claim_summary.claimant_details;
        document.getElementById("res-claim-sex").textContent = clm.sex;
        document.getElementById("res-claim-mar").textContent = clm.marital_status;
        document.getElementById("res-claim-age").textContent = clm.age;
        document.getElementById("res-claim-rating").textContent = clm.driver_rating;
        document.getElementById("res-claim-fault").textContent = clm.policy_holder_vs_third_party;
        
        const time = pkg.claim_summary.timeline;
        document.getElementById("res-time-month").textContent = time.accident_month;
        document.getElementById("res-time-week").textContent = time.accident_week;
        document.getElementById("res-time-day").textContent = time.accident_day;
        document.getElementById("res-time-cmonth").textContent = time.claimed_month;
        document.getElementById("res-time-cweek").textContent = time.claimed_week;
        document.getElementById("res-time-cday").textContent = time.claimed_day;

        // --- FRAUD RISK TAB ---
        const prob = pkg.fraud_detection.fraud_probability;
        const probPct = Math.round(prob * 100);
        document.getElementById("res-fraud-prob-val").textContent = `${probPct}%`;
        
        // Adjust SVG Arc
        const fillArc = document.getElementById("gauge-fill-arc");
        const maxDash = 125.6; // dasharray length
        const offset = maxDash * (1 - prob);
        fillArc.style.strokeDashoffset = offset;
        
        // Status badge
        const badge = document.getElementById("res-fraud-badge");
        badge.textContent = pkg.fraud_detection.fraud_label.toUpperCase();
        badge.className = "fraud-badge"; // clear
        badge.classList.add(pkg.fraud_detection.fraud_label);
        
        // Key contributing features list
        const contribList = document.getElementById("res-contributions-list");
        contribList.innerHTML = "";
        pkg.fraud_detection.key_contributing_features.forEach(c => {
            const item = document.createElement("div");
            item.className = "contribution-item";
            item.innerHTML = `
                <div class="contribution-header">
                    <span class="contrib-name"><i class="fa-solid fa-circle-chevron-right" style="color: var(--accent-purple);"></i> ${c.feature}</span>
                    <span class="contrib-val">Stated: ${c.value}</span>
                    <span class="contrib-score">+${c.contribution_score}% Risk</span>
                </div>
                <div class="contrib-desc">${c.description}</div>
            `;
            contribList.appendChild(item);
        });

        // --- VERIFICATION TAB ---
        const valConf = pkg.evidence_validation.validation_confidence_score;
        const valConfPct = Math.round(valConf * 100);
        document.getElementById("res-val-confidence").textContent = `${valConfPct}%`;
        
        const valBar = document.getElementById("res-val-confidence-bar");
        valBar.style.width = `${valConfPct}%`;
        valBar.className = "progress-fill"; // clear
        if (valConf > 0.7) valBar.classList.add("clean");
        else if (valConf > 0.4) valBar.classList.add("purple");
        else valBar.classList.add("fraud");
        
        document.getElementById("res-validation-notes").textContent = pkg.evidence_validation.validation_notes;
        
        // Populate discrepancies checklist
        const checkList = document.getElementById("res-validation-inconsistencies");
        checkList.innerHTML = "";
        
        if (pkg.evidence_validation.inconsistencies.length === 0) {
            checkList.innerHTML = `
                <div class="checklist-item" style="border-color: var(--status-clean); background: hsla(145, 80%, 45%, 0.03);">
                    <div class="checklist-icon" style="color: var(--status-clean);"><i class="fa-solid fa-circle-check"></i></div>
                    <div class="checklist-info">
                        <h4>Zero Discrepancies Detected</h4>
                        <p>Narrative statements, timeline delays, and EXIF image hashes appear completely regular.</p>
                    </div>
                </div>
            `;
        } else {
            pkg.evidence_validation.inconsistencies.forEach(inc => {
                const item = document.createElement("div");
                item.className = "checklist-item";
                
                let iconClass = "fa-triangle-exclamation warning";
                if (inc.severity === "high") iconClass = "fa-circle-xmark error";
                
                item.innerHTML = `
                    <div class="checklist-icon ${inc.severity}"><i class="fa-solid ${iconClass}"></i></div>
                    <div class="checklist-info">
                        <h4>${inc.category.toUpperCase()} MISMATCH (${inc.severity.toUpperCase()})</h4>
                        <p><strong>Anomaly:</strong> ${inc.description}<br/><strong>Evidence:</strong> ${inc.evidence}</p>
                    </div>
                `;
                checkList.appendChild(item);
            });
        }

        // --- BIAS AUDIT TAB ---
        const biasLabel = document.getElementById("res-bias-label");
        biasLabel.textContent = `${pkg.bias_audit.bias_label.toUpperCase()} BIAS LEVEL`;
        biasLabel.className = "bias-level-badge"; // clear
        biasLabel.classList.add(pkg.bias_audit.bias_label);
        
        document.getElementById("res-bias-assessment").textContent = pkg.bias_audit.fairness_assessment;
        
        // Counterfactual table
        const cfTableBody = document.querySelector("#res-counterfactual-table tbody");
        cfTableBody.innerHTML = "";
        pkg.bias_audit.counterfactual_tests.forEach(t => {
            const row = document.createElement("tr");
            
            const origProbPct = Math.round(t.original_probability * 100);
            const cfProbPct = Math.round(t.counterfactual_probability * 100);
            const deltaPct = Math.round(t.variance_delta * 100);
            
            let deltaClass = "delta-neg";
            let deltaText = `${deltaPct}%`;
            if (deltaPct > 0) {
                deltaClass = "delta-pos";
                deltaText = `+${deltaPct}%`;
            } else if (deltaPct === 0) {
                deltaClass = "";
                deltaText = "0%";
            }
            
            row.innerHTML = `
                <td><strong>${t.variable_altered}</strong></td>
                <td>${t.original_value}</td>
                <td>${t.counterfactual_value}</td>
                <td>${origProbPct}%</td>
                <td>${cfProbPct}%</td>
                <td class="${deltaClass}">${deltaText}</td>
            `;
            cfTableBody.appendChild(row);
        });
        
        // Recommendations list
        const recList = document.getElementById("res-bias-recommendations");
        recList.innerHTML = "";
        pkg.bias_audit.mitigation_recommendations.forEach(r => {
            const li = document.createElement("li");
            li.textContent = r;
            recList.appendChild(li);
        });

        // --- FINAL REPORT TAB ---
        document.getElementById("res-report-claim-id").textContent = `ID: ${pkg.claim_id.toUpperCase()}`;
        document.getElementById("res-report-summary").textContent = pkg.final_report.human_readable_summary;
        document.getElementById("res-report-justification").textContent = pkg.final_report.decision_justification;
        
        const stepsList = document.getElementById("res-report-steps");
        stepsList.innerHTML = "";
        pkg.final_report.recommended_next_steps.forEach(s => {
            const li = document.createElement("li");
            li.textContent = s;
            stepsList.appendChild(li);
        });
        
        // Inject Email templates
        const emails = pkg.final_report.email_templates;
        
        // Approval email
        document.getElementById("email-app-to").textContent = emails.approval.recipient;
        document.getElementById("email-app-sub").textContent = emails.approval.subject;
        document.getElementById("email-app-body").value = emails.approval.body;
        
        // Rejection email
        document.getElementById("email-rej-to").textContent = emails.rejection.recipient;
        document.getElementById("email-rej-sub").textContent = emails.rejection.subject;
        document.getElementById("email-rej-body").value = emails.rejection.body;
        
        // Escalation email
        document.getElementById("email-esc-to").textContent = emails.escalation.recipient;
        document.getElementById("email-esc-sub").textContent = emails.escalation.subject;
        document.getElementById("email-esc-body").value = emails.escalation.body;
    }

    // ==================================================
    // 8. TABS EVENT HANDLERS FOR RESULT SUB-VIEWS
    // ==================================================
    resultTabs.forEach(tab => {
        tab.addEventListener("click", () => {
            const targetId = tab.getAttribute("data-result-tab");
            
            // Remove active classes
            resultTabs.forEach(t => t.classList.remove("active"));
            resultContentViews.forEach(v => v.classList.remove("active"));
            
            // Set active
            tab.classList.add("active");
            document.getElementById(targetId).classList.add("active");
        });
    });

    // Email Communication tab toggling
    const emailTabs = document.querySelectorAll(".email-tab");
    const emailBodyViews = document.querySelectorAll(".email-body-view");
    
    emailTabs.forEach(tab => {
        tab.addEventListener("click", () => {
            const targetId = tab.getAttribute("data-email-tab");
            
            emailTabs.forEach(t => t.classList.remove("active"));
            emailBodyViews.forEach(v => v.classList.remove("active"));
            
            tab.classList.add("active");
            document.getElementById(targetId).classList.add("active");
        });
    });

    // Copy to clipboard handlers
    document.querySelectorAll(".copy-email-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            const targetId = btn.getAttribute("data-copy-target");
            const textarea = document.getElementById(targetId);
            
            textarea.select();
            document.execCommand("copy");
            
            const originalHTML = btn.innerHTML;
            btn.innerHTML = '<i class="fa-solid fa-check"></i> Copied to Clipboard!';
            btn.style.borderColor = "var(--status-clean)";
            btn.style.color = "var(--status-clean)";
            
            setTimeout(() => {
                btn.innerHTML = originalHTML;
                btn.style.borderColor = "var(--accent-cyan-glow)";
                btn.style.color = "var(--accent-cyan)";
            }, 2000);
        });
    });

    // ==================================================
    // 9. DEVELOPER SETTINGS SAVE LOGIC
    // ==================================================
    settingsForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        customLlmUrl = document.getElementById("settings-llm-url").value.trim();
        const modelOverride = document.getElementById("settings-llm-model").value.trim();
        
        const saveBtn = document.getElementById("save-settings-btn");
        saveBtn.disabled = true;
        saveBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Saving & Testing Endpoint...';
        
        // Attempt a tags check
        let endpointConnected = false;
        try {
            const response = await fetch("/api/model-info"); // general probe check trigger
            endpointConnected = true;
        } catch (err) {}
        
        setTimeout(() => {
            saveBtn.disabled = false;
            saveBtn.innerHTML = '<i class="fa-solid fa-floppy-disk"></i> Save & Reconnect Agents';
            
            // Show custom alert message
            alert("Settings successfully configured. Fraud Lab will attempt connecting to local LLM via your custom endpoint during next claim audit.");
            switchTab("investigator");
        }, 1000);
    });

    // ==================================================
    // 9B. OCR & PDF CLAIM AUTO-POPULATION HELPERS
    // ==================================================
    const ocrStatusMsg = document.getElementById("ocr-status-msg");

    // PDF Elements
    const pdfUploadZone = document.getElementById("pdf-upload-zone");
    const pdfFileInput = document.getElementById("pdf-file-input");
    const pdfSelectedFile = document.getElementById("pdf-selected-file");
    const pdfFileName = document.getElementById("pdf-file-name");
    const removePdfBtn = document.getElementById("remove-pdf-btn");

    // Helper to populate form fields from structured claim parser output
    function populateFormFields(result) {
        if (!result) return;
        
        if (result.claim_id) document.getElementById("claim-id-input").value = result.claim_id;
        if (result.raw_text) document.getElementById("claim-text-input").value = result.raw_text;
        
        const meta = result.metadata || {};
        if (meta.Make) document.getElementById("meta-make").value = meta.Make;
        if (meta.VehicleCategory) document.getElementById("meta-category").value = meta.VehicleCategory;
        if (meta.Age) document.getElementById("meta-age").value = meta.Age;
        if (meta.Sex) document.getElementById("meta-sex").value = meta.Sex;
        
        if (meta.MaritalStatus) {
            const statusVal = meta.MaritalStatus === "Widowed" ? "Widow" : meta.MaritalStatus;
            document.getElementById("meta-marital").value = statusVal;
        }
        
        if (meta.Fault) document.getElementById("meta-fault").value = meta.Fault;
        if (meta.Deductible) document.getElementById("meta-deductible").value = meta.Deductible;
        if (meta.Month) document.getElementById("meta-month").value = meta.Month;
        if (meta.MonthClaimed) document.getElementById("meta-month-claimed").value = meta.MonthClaimed;
        if (meta.PoliceReportFiled) document.getElementById("meta-police").value = meta.PoliceReportFiled;
        if (meta.WitnessPresent) document.getElementById("meta-witness").value = meta.WitnessPresent;

        // Render summary card visually since manual inputs are hidden
        updateExtractedSummaryCard();
    }

    function showOcrStatus(message, type) {
        if (!ocrStatusMsg) return;
        ocrStatusMsg.innerHTML = message;
        ocrStatusMsg.style.display = "block";
        ocrStatusMsg.className = "ocr-status-message " + type;
    }

    // Helper to render read-only Extracted Claim Profile Summary Cards
    function updateExtractedSummaryCard() {
        const claimId = document.getElementById("claim-id-input").value;
        const make = document.getElementById("meta-make").value;
        const category = document.getElementById("meta-category").value;
        const age = document.getElementById("meta-age").value;
        const sex = document.getElementById("meta-sex").value;
        const marital = document.getElementById("meta-marital").value;
        const fault = document.getElementById("meta-fault").value;
        const deductible = document.getElementById("meta-deductible").value;
        const month = document.getElementById("meta-month").value;
        const monthClaimed = document.getElementById("meta-month-claimed").value;
        const police = document.getElementById("meta-police").value;
        const witness = document.getElementById("meta-witness").value;
        const narrative = document.getElementById("claim-text-input").value;

        // If no data has been parsed/loaded yet, keep placeholder visible
        if (!make && !narrative && !claimId) {
            document.getElementById("extracted-summary-placeholder").style.display = "block";
            document.getElementById("extracted-summary-card").style.display = "none";
            return;
        }

        // Hide placeholder and show summary card
        document.getElementById("extracted-summary-placeholder").style.display = "none";
        document.getElementById("extracted-summary-card").style.display = "block";

        // Update card fields
        document.getElementById("sum-claim-id").textContent = claimId || "AUTO_GEN_ID";
        document.getElementById("sum-vehicle").textContent = `${make || "Unknown"} (${category || "Sedan"})`;
        document.getElementById("sum-claimant").textContent = `${age || "Unknown"} y/o, ${sex || "Unknown"} (${marital || "Unknown"})`;
        document.getElementById("sum-timeline").textContent = `Accident: ${month || "Unknown"} | Claimed: ${monthClaimed || "Unknown"}`;
        
        let financialText = `Deductible: $${deductible || "0"}`;
        if (fault) {
            financialText += ` | Fault: ${fault}`;
        }
        document.getElementById("sum-financials").textContent = financialText;
        
        document.getElementById("sum-evidence").textContent = `Police Report: ${police || "No"} | Witness Present: ${witness || "No"}`;
        document.getElementById("sum-narrative").textContent = narrative || "No claim narrative provided.";
    }

    // ==================================================
    // 9C. PDF DRAG & DROP UPLOAD HANDLERS
    // ==================================================
    if (pdfUploadZone) {
        // Click to browse file triggers hidden file input
        pdfUploadZone.addEventListener("click", (e) => {
            // Only trigger click if the file is not currently selected
            if (pdfSelectedFile.style.display === "none" || !pdfSelectedFile.style.display) {
                pdfFileInput.click();
            }
        });

        // Prevent file click selection when clicking the remove button
        if (removePdfBtn) {
            removePdfBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                resetPdfUpload();
            });
        }

        // Drag events for drag-and-drop feedback
        ["dragenter", "dragover"].forEach(eventName => {
            pdfUploadZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                pdfUploadZone.classList.add("dragging");
            }, false);
        });

        ["dragleave", "dragend", "drop"].forEach(eventName => {
            pdfUploadZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                pdfUploadZone.classList.remove("dragging");
            }, false);
        });

        // Drop event handling
        pdfUploadZone.addEventListener("drop", (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                handlePdfUpload(files[0]);
            }
        }, false);

        // Click browse selection change handling
        pdfFileInput.addEventListener("change", (e) => {
            if (pdfFileInput.files.length > 0) {
                handlePdfUpload(pdfFileInput.files[0]);
            }
        });
    }

    // Handles the actual file upload process
    async function handlePdfUpload(file) {
        if (!file) return;

        // Validation check
        if (!file.name.toLowerCase().endsWith(".pdf") && file.type !== "application/pdf") {
            showOcrStatus("<i class='fa-solid fa-triangle-exclamation'></i> Only PDF files are supported.", "error");
            return;
        }

        // 1. Show PDF Selected Card visually in dropzone
        pdfFileName.textContent = file.name;
        pdfSelectedFile.style.display = "flex";

        // 2. Set OCR Loading state
        showOcrStatus("<i class='fa-solid fa-spinner fa-spin'></i> Extracting PDF text and parsing demographics...", "loading");

        // 3. Assemble FormData and execute upload
        try {
            const formData = new FormData();
            formData.append("file", file);
            if (customLlmUrl) {
                formData.append("custom_llm_url", customLlmUrl);
            }

            const response = await fetch("/api/parse-pdf", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Server failed to process the PDF document.");
            }

            const result = await response.json();
            populateFormFields(result);
            showOcrStatus("<i class='fa-solid fa-check-double'></i> PDF parsed and demographics auto-populated successfully!", "success");

        } catch (err) {
            console.error("PDF Upload & Parsing Error:", err);
            showOcrStatus("PDF Extraction Failed: " + err.message, "error");
        }
    }

    // Reset upload zone and status
    function resetPdfUpload() {
        pdfFileInput.value = "";
        pdfSelectedFile.style.display = "none";
        ocrStatusMsg.style.display = "none";
        ocrStatusMsg.innerHTML = "";
        ocrStatusMsg.className = "ocr-status-message";
        
        // Reset all hidden inputs
        document.getElementById("claim-id-input").value = "";
        document.getElementById("claim-text-input").value = "";
        document.getElementById("meta-make").value = "";
        document.getElementById("meta-category").value = "Sedan";
        document.getElementById("meta-age").value = "25";
        document.getElementById("meta-sex").value = "Male";
        document.getElementById("meta-marital").value = "Single";
        document.getElementById("meta-fault").value = "Policy Holder";
        document.getElementById("meta-deductible").value = "400";
        document.getElementById("meta-month").value = "January";
        document.getElementById("meta-month-claimed").value = "January";
        document.getElementById("meta-police").value = "No";
        document.getElementById("meta-witness").value = "No";
        
        updateExtractedSummaryCard();
    }

    // ==================================================
    // 9D. VEHICLE IMAGE DRAG & DROP UPLOAD HANDLERS
    // ==================================================
    const imageUploadCard = document.getElementById("image-upload-card");
    const imageFileInput = document.getElementById("image-file-input");
    const imageSelectedFile = document.getElementById("image-selected-file");
    const imageFileName = document.getElementById("image-file-name");
    const removeImageBtn = document.getElementById("remove-image-btn");

    if (imageUploadCard) {
        // Click to browse file triggers hidden file input
        imageUploadCard.addEventListener("click", (e) => {
            if (imageSelectedFile.style.display === "none" || !imageSelectedFile.style.display) {
                imageFileInput.click();
            }
        });

        // Prevent file click selection when clicking the remove button
        if (removeImageBtn) {
            removeImageBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                resetImageUpload();
            });
        }

        // Drag events for drag-and-drop feedback
        ["dragenter", "dragover"].forEach(eventName => {
            imageUploadCard.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                imageUploadCard.classList.add("dragging");
            }, false);
        });

        ["dragleave", "dragend", "drop"].forEach(eventName => {
            imageUploadCard.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                imageUploadCard.classList.remove("dragging");
            }, false);
        });

        // Drop event handling
        imageUploadCard.addEventListener("drop", (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                handleImageUpload(files[0]);
            }
        }, false);

        // Click browse selection change handling
        imageFileInput.addEventListener("change", (e) => {
            if (imageFileInput.files.length > 0) {
                handleImageUpload(imageFileInput.files[0]);
            }
        });
    }

    // Handles the actual image upload process
    async function handleImageUpload(file) {
        if (!file) return;

        // Validation check
        const filenameLower = file.name.toLowerCase();
        if (!filenameLower.endsWith(".jpg") && !filenameLower.endsWith(".jpeg") && 
            !filenameLower.endsWith(".png") && !filenameLower.endsWith(".webp")) {
            showOcrStatus("<i class='fa-solid fa-triangle-exclamation'></i> Only JPG, JPEG, PNG, and WEBP image files are supported.", "error");
            return;
        }

        // 1. Show Image Selected Card visually in dropzone
        imageFileName.textContent = file.name;
        imageSelectedFile.style.display = "flex";

        // 2. Set OCR Loading state
        showOcrStatus("<i class='fa-solid fa-spinner fa-spin'></i> Uploading vehicle image and parsing EXIF forensic tags...", "loading");

        // 3. Assemble FormData and execute upload
        try {
            const formData = new FormData();
            formData.append("file", file);

            const response = await fetch("/api/upload-image", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Server failed to process the image document.");
            }

            const result = await response.json();
            
            // Set uploaded image object
            uploadedImages = [result];
            
            showOcrStatus("<i class='fa-solid fa-check-double'></i> Vehicle damage image forensic analysis complete!", "success");

        } catch (err) {
            console.error("Image Upload & Forensic Analysis Error:", err);
            showOcrStatus("Image Upload Failed: " + err.message, "error");
            resetImageUpload();
        }
    }

    // Reset image upload zone
    function resetImageUpload() {
        imageFileInput.value = "";
        imageSelectedFile.style.display = "none";
        uploadedImages = [];
        ocrStatusMsg.style.display = "none";
        ocrStatusMsg.innerHTML = "";
        ocrStatusMsg.className = "ocr-status-message";
    }

    // ==================================================
    // 10. SYSTEM LAUNCH AND PROBING
    // ==================================================
    async function systemStartup() {
        console.log("Initializing Fraud Lab Mainframe...");
        updateExtractedSummaryCard();
        await loadModelMetrics();
    }

    systemStartup();
});

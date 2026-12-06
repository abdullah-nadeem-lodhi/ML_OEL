/**
 * ML Predictive Analytics - Frontend Application
 * Connects UI components to FastAPI backend
 */

const API_BASE = ''; // FastAPI serves at root path

// Global state
const state = {
    currentPage: 'dashboard',
    datasets: {
        predefined: [],
        custom: [],
        current: null,
        preview: null
    },
    pipeline: {
        currentStep: 1,
        config: {
            dataset: null,
            taskType: null,
            targetColumn: null,
            featureColumns: [],
            excludeColumns: [],
            scalingMethod: 'standard',
            encodingMethod: 'onehot',
            featureSelection: false,
            nFeaturesToSelect: null,
            selectionMethod: 'f_regression',
            handleOutliers: true,
            outlierMethod: 'iqr',
            outlierThreshold: 1.5,
            testSize: 0.2,
            randomState: 42,
            stratify: true
        },
        trainedModels: [],
        bestModel: null,
        evaluationResults: null,
        visualizations: []
    },
    results: {
        currentDataset: null,
        comparison: null,
        selectedModel: null,
        evaluation: null
    }
};

// DOM Elements
const elements = {};

// Initialize application
document.addEventListener('DOMContentLoaded', async () => {
    cacheElements();
    setupEventListeners();
    await loadInitialData();
    showPage('dashboard');
});

// Cache DOM elements
function cacheElements() {
    // Navigation
    elements.navLinks = document.querySelectorAll('.nav-link');
    elements.pages = document.querySelectorAll('.page');

    // Dashboard
    elements.statDatasets = document.getElementById('stat-datasets');
    elements.statModels = document.getElementById('stat-models');
    elements.statTrained = document.getElementById('stat-trained');
    elements.statTaskCount = document.getElementById('stat-task-count');

    // Datasets
    elements.datasetTabs = document.querySelectorAll('.tab-btn');
    elements.tabContents = document.querySelectorAll('.tab-content');
    elements.predefinedDatasets = document.getElementById('predefined-datasets');
    elements.dashboardPredefinedDatasets = document.getElementById('dashboard-predefined-datasets');
    elements.customDatasets = document.getElementById('custom-datasets');
    elements.uploadArea = document.getElementById('upload-area');
    elements.fileInput = document.getElementById('file-input');
    elements.uploadProgress = document.getElementById('upload-progress');
    elements.progressFill = document.getElementById('progress-fill');
    elements.progressText = document.getElementById('progress-text');
    elements.uploadResult = document.getElementById('upload-result');
    elements.inspectDatasetSelect = document.getElementById('inspect-dataset');
    elements.edaSection = document.getElementById('eda-section');
    elements.inspectBtn = document.getElementById('inspect-btn');
    elements.inspectResult = document.getElementById('inspect-result');

    // EDA
    elements.edaDatasetSelect = document.getElementById('eda-dataset') || elements.inspectDatasetSelect;
    elements.edaOptions = document.getElementById('eda-options');
    elements.generateEdaBtn = document.getElementById('generate-eda-btn');
    elements.edaResults = document.getElementById('eda-results');

    // Pipeline
    elements.step1Dataset = document.getElementById('step1-dataset');
    elements.step1TaskType = document.getElementById('step1-task-type');
    elements.step1TargetColumn = document.getElementById('step1-target-column');
    elements.step1Next = document.getElementById('step1-next');

    elements.step2FeatureColumns = document.getElementById('step2-feature-columns');
    elements.step2ExcludeColumns = document.getElementById('step2-exclude-columns');
    elements.step2Scaling = document.getElementById('step2-scaling');
    elements.step2Encoding = document.getElementById('step2-encoding');
    elements.step2FeatureSelection = document.getElementById('step2-feature-selection');
    elements.step2NFeatures = document.getElementById('step2-n-features');
    elements.step2SelectionMethod = document.getElementById('step2-selection-method');
    elements.step2HandleOutliers = document.getElementById('step2-handle-outliers');
    elements.step2OutlierMethod = document.getElementById('step2-outlier-method');
    elements.step2OutlierThreshold = document.getElementById('step2-outlier-threshold');
    elements.step2TestSize = document.getElementById('step2-test-size');
    elements.step2RandomState = document.getElementById('step2-random-state');
    elements.step2Stratify = document.getElementById('step2-stratify');
    elements.step2Prev = document.getElementById('step2-prev');
    elements.step2Next = document.getElementById('step2-next');

    elements.step3ModelSelection = document.getElementById('step3-model-selection');
    elements.step3TuneHyperparams = document.getElementById('step3-tune-hyperparams');
    elements.step3CvFolds = document.getElementById('step3-cv-folds');
    elements.step3SearchMethod = document.getElementById('step3-search-method');
    elements.step3NIters = document.getElementById('step3-n-iters');
    elements.step3Prev = document.getElementById('step3-prev');
    elements.step3Train = document.getElementById('step3-train');

    elements.step4Results = document.getElementById('step4-results');
    elements.step4Prev = document.getElementById('step4-prev');

    // Pipeline navigation
    elements.stepIndicators = document.querySelectorAll('.step-indicator');

    // Results
    elements.resultsDataset = document.getElementById('results-dataset');
    elements.resultsModel = document.getElementById('results-model');
    elements.predictionModel = document.getElementById('prediction-model');
    elements.resultsContent = document.getElementById('results-content');
    elements.bestModelName = document.getElementById('best-model-name');
    elements.bestModelScore = document.getElementById('best-model-score');
    elements.comparisonTable = document.getElementById('comparison-table');
    elements.evaluationDetails = document.getElementById('evaluation-details');
    elements.visualizationsGrid = document.getElementById('visualizations-grid');
    elements.predictionForm = document.getElementById('prediction-form');
    elements.predictionResults = document.getElementById('prediction-results');
    elements.predictionOutput = document.getElementById('prediction-output');

    // Toast container
    elements.toastContainer = document.getElementById('toast-container') || createToastContainer();
}

// Create toast container if not exists
function createToastContainer() {
    const container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
    return container;
}

// Setup event listeners
function setupEventListeners() {
    // Navigation
    elements.navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const page = link.dataset.page;
            showPage(page);
        });
    });

    // Dataset tabs
    elements.datasetTabs.forEach(tab => {
        tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });

    // File upload
    elements.uploadArea.addEventListener('click', (event) => {
        if (event.target.closest('button, input')) return;
        elements.fileInput.click();
    });
    elements.uploadArea.addEventListener('dragover', handleDragOver);
    elements.uploadArea.addEventListener('dragleave', handleDragLeave);
    elements.uploadArea.addEventListener('drop', handleDrop);
    elements.fileInput.addEventListener('change', handleFileSelect);

    // Inspect dataset
    elements.inspectBtn.addEventListener('click', inspectDataset);

    // EDA
    elements.generateEdaBtn.addEventListener('click', generateEDA);

    // Pipeline steps
    elements.step1Next.addEventListener('click', () => goToStep(2));
    elements.step2Prev.addEventListener('click', () => goToStep(1));
    elements.step2Next.addEventListener('click', () => goToStep(3));
    elements.step3Prev.addEventListener('click', () => goToStep(2));
    elements.step3Train.addEventListener('click', trainModels);
    elements.step4Prev.addEventListener('click', () => goToStep(3));

    // Dataset change in step 1
    elements.step1Dataset.addEventListener('change', onDatasetChange);
    elements.step1TaskType.addEventListener('change', onTaskTypeChange);
    elements.step1TaskType.addEventListener('change', () => populateModelSelection(elements.step1TaskType.value));
    elements.step3TuneHyperparams.addEventListener('change', (event) => {
        document.querySelectorAll('#tune-options, #tune-options-2').forEach((item) => {
            item.classList.toggle('hidden', !event.target.checked);
        });
    });

    // Feature selection toggle
    elements.step2FeatureSelection.addEventListener('change', toggleFeatureSelection);

    // Results page
    elements.resultsDataset.addEventListener('change', onResultsDatasetChange);
    elements.resultsModel.addEventListener('change', onResultsModelChange);
    elements.predictionForm.addEventListener('submit', makePrediction);
}

// Load initial data
async function loadInitialData() {
    try {
        await loadDatasets();
        await updateDashboardStats();
    } catch (error) {
        showToast('Failed to load initial data', 'error');
        console.error(error);
    }
}

// API helper
async function apiRequest(endpoint, options = {}) {
    const url = `${API_BASE}${endpoint}`;
    const config = {
        headers: { 'Content-Type': 'application/json' },
        ...options
    };

    if (config.body && typeof config.body === 'object' && !(config.body instanceof FormData)) {
        config.body = JSON.stringify(config.body);
    }

    const response = await fetch(url, config);

    if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
}

// Load datasets
async function loadDatasets() {
    try {
        const response = await apiRequest('/datasets');
        state.datasets.predefined = response.predefined;
        state.datasets.custom = response.custom || [];

        renderDatasetCards();
        updateDatasetSelects();
    } catch (error) {
        showToast('Failed to load datasets', 'error');
        console.error(error);
    }
}

// Load custom datasets from backend
async function loadCustomDatasets() {
    try {
        const response = await apiRequest('/datasets');
        return response.custom || [];
    } catch {
        return [];
    }
}

// Render dataset cards
function renderDatasetCards() {
    [elements.predefinedDatasets, elements.dashboardPredefinedDatasets].forEach((container) => {
        if (!container) return;
        container.replaceChildren(...state.datasets.predefined.map(ds => createDatasetCard(ds, true)));
    });

    // Custom datasets
    const customContainer = elements.customDatasets;
    if (!customContainer) return;
    customContainer.innerHTML = '';

    if (state.datasets.custom.length === 0) {
        customContainer.innerHTML = '<p class="empty-state">No custom datasets uploaded yet</p>';
    } else {
        state.datasets.custom.forEach(ds => {
            const card = createDatasetCard(ds, false);
            customContainer.appendChild(card);
        });
    }
}

// Create dataset card element
function createDatasetCard(dataset, isPredefined) {
    const card = document.createElement('div');
    card.className = 'dataset-card';
    card.dataset.name = dataset.name;

    const typeClass = dataset.task_type;
    const typeIcons = {
        regression: '📊',
        classification: '🎯',
        clustering: '🔍'
    };

    const datasetName = escapeHtml(formatDatasetName(dataset.name));
    const sampleCount = Number.isFinite(dataset.n_samples) ? `<span>📦 ${dataset.n_samples} samples</span>` : '';
    const featureCount = Number.isFinite(dataset.n_features) ? `<span>📐 ${dataset.n_features} features</span>` : '';
    card.innerHTML = `
        <div class="dataset-card-header">
            <div class="dataset-card-icon">${typeIcons[dataset.task_type] || '📁'}</div>
            <span class="dataset-card-type ${escapeHtml(typeClass)}">${escapeHtml(dataset.task_type)}</span>
        </div>
        <h4 class="dataset-card-title">${datasetName}</h4>
        <p class="dataset-card-desc">${escapeHtml(dataset.description)}</p>
        <div class="dataset-card-meta">
            ${sampleCount}${featureCount}
        </div>
    `;

    card.addEventListener('click', () => selectDataset(dataset.name, isPredefined));
    return card;
}

// Format dataset name for display
function formatDatasetName(name) {
    return name.split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
}

function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;'
    })[char]);
}

function navigateTo(pageName) {
    showPage(pageName);
}

// Update dataset select dropdowns
function updateDatasetSelects() {
    const allDatasets = [
        ...state.datasets.predefined.map(d => ({ ...d, source: 'predefined' })),
        ...state.datasets.custom.map(d => ({ ...d, source: 'custom' }))
    ];

    const selects = [
        elements.step1Dataset,
        elements.edaDatasetSelect,
        elements.inspectDatasetSelect,
        elements.resultsDataset
    ];

    selects.forEach(select => {
        if (!select) return;
        const currentValue = select.value;
        select.innerHTML = '<option value="">Select a dataset...</option>';
        allDatasets.forEach(ds => {
            const option = document.createElement('option');
            option.value = ds.name;
            option.textContent = `${formatDatasetName(ds.name)} (${ds.task_type})`;
            option.dataset.source = ds.source;
            select.appendChild(option);
        });
        if (currentValue) select.value = currentValue;
    });
}

// Switch tab
function switchTab(tabName) {
    elements.datasetTabs.forEach(tab => {
        tab.classList.toggle('active', tab.dataset.tab === tabName);
    });
    elements.tabContents.forEach(content => {
        content.classList.toggle('active', content.id === `${tabName}-tab`);
    });
}

// Show page
function showPage(pageName) {
    elements.pages.forEach(page => {
        page.classList.toggle('active', page.id === `${pageName}-page`);
    });
    elements.navLinks.forEach(link => {
        link.classList.toggle('active', link.dataset.page === pageName);
    });
    state.currentPage = pageName;

    // Load page-specific data
    if (pageName === 'results' && elements.resultsDataset.value) {
        loadResultsPage();
    }
}

// Select dataset
async function selectDataset(name, isPredefined) {
    state.datasets.current = { name, isPredefined };
    elements.step1Dataset.value = name;
    await onDatasetChange();
    showToast(`Selected ${formatDatasetName(name)}`);

    // Load preview
    try {
        const preview = await apiRequest(`/datasets/${name}/preview`);
        state.datasets.preview = preview;

        // Update target column select
        populateTargetColumnSelect(preview.columns);
    } catch (error) {
        showToast('Failed to load dataset preview', 'error');
    }
}

// Populate target column select
function populateTargetColumnSelect(columns) {
    const select = elements.step1TargetColumn;
    if (!select) return;

    select.innerHTML = '<option value="">Select target column...</option>';
    columns.forEach(col => {
        const option = document.createElement('option');
        option.value = col;
        option.textContent = col;
        select.appendChild(option);
    });
}

// On dataset change in pipeline step 1
async function onDatasetChange() {
    const datasetName = elements.step1Dataset.value;
    if (!datasetName) return;

    try {
        const info = await apiRequest(`/datasets/${datasetName}`);
        state.pipeline.config.dataset = datasetName;
        state.pipeline.config.taskType = info.task_type;

        // Set task type
        elements.step1TaskType.value = info.task_type;
        onTaskTypeChange();
        populateModelSelection(info.task_type);
        document.getElementById('target-column-row').classList.toggle('hidden', info.task_type === 'clustering');

        // Populate target column
        populateTargetColumnSelect(info.feature_columns.concat(info.target_column ? [info.target_column] : []));

        // Pre-select target column if known
        if (info.target_column) {
            elements.step1TargetColumn.value = info.target_column;
            state.pipeline.config.targetColumn = info.target_column;
        }

        // Populate feature columns for step 2
        populateMultiSelect(elements.step2FeatureColumns, info.feature_columns);
        populateMultiSelect(elements.step2ExcludeColumns, info.feature_columns);

        showToast(`Loaded ${formatDatasetName(datasetName)}`);
    } catch (error) {
        showToast('Failed to load dataset info', 'error');
    }
}

// On task type change
function onTaskTypeChange() {
    const taskType = elements.step1TaskType.value;
    state.pipeline.config.taskType = taskType;
    const isClustering = taskType === 'clustering';
    document.getElementById('target-column-row').classList.toggle('hidden', isClustering);
    document.getElementById('feature-selection-control').classList.toggle('hidden', isClustering);
    if (isClustering) {
        elements.step2FeatureSelection.checked = false;
        toggleFeatureSelection();
    }

    const validMethods = taskType === 'classification'
        ? ['f_classif', 'mutual_info']
        : ['f_regression', 'mutual_info'];
    Array.from(elements.step2SelectionMethod.options).forEach((option) => {
        option.hidden = !validMethods.includes(option.value);
    });
    if (!validMethods.includes(elements.step2SelectionMethod.value)) {
        elements.step2SelectionMethod.value = validMethods[0];
    }
    state.pipeline.config.selectionMethod = elements.step2SelectionMethod.value;
}

// Populate multi-select
function populateMultiSelect(select, options) {
    if (!select) return;
    select.innerHTML = '';
    options.forEach(opt => {
        const option = document.createElement('option');
        option.value = opt;
        option.textContent = opt;
        select.appendChild(option);
    });
}

// Toggle feature selection options
function toggleFeatureSelection() {
    const enabled = elements.step2FeatureSelection.checked;
    elements.step2NFeatures.disabled = !enabled;
    elements.step2SelectionMethod.disabled = !enabled;
    document.getElementById('feature-selection-options').classList.toggle('hidden', !enabled);
    state.pipeline.config.featureSelection = enabled;
}

// Go to pipeline step
function goToStep(step) {
    // Validate current step
    if (!validateStep(state.pipeline.currentStep)) {
        return;
    }

    // Save current step config
    saveStepConfig(state.pipeline.currentStep);

    // Update UI
    state.pipeline.currentStep = step;
    updateStepUI(step);
}

// Validate step
function validateStep(step) {
    switch (step) {
        case 1:
            if (!state.pipeline.config.dataset) {
                showToast('Please select a dataset', 'error');
                return false;
            }
            if (!state.pipeline.config.taskType) {
                showToast('Please select a task type', 'error');
                return false;
            }
            if (!state.pipeline.config.targetColumn && state.pipeline.config.taskType !== 'clustering') {
                showToast('Please select a target column', 'error');
                return false;
            }
            return true;
        case 2:
            return true;
        case 3:
            const selectedModels = getSelectedModels();
            if (selectedModels.length === 0) {
                showToast('Please select at least one model', 'error');
                return false;
            }
            return true;
    }
    return true;
}

// Save step config
function saveStepConfig(step) {
    switch (step) {
        case 1:
            state.pipeline.config.dataset = elements.step1Dataset.value;
            state.pipeline.config.taskType = elements.step1TaskType.value;
            state.pipeline.config.targetColumn = elements.step1TargetColumn.value;
            break;
        case 2:
            state.pipeline.config.featureColumns = Array.from(elements.step2FeatureColumns.selectedOptions).map(o => o.value);
            state.pipeline.config.excludeColumns = Array.from(elements.step2ExcludeColumns.selectedOptions).map(o => o.value);
            state.pipeline.config.scalingMethod = elements.step2Scaling.value;
            state.pipeline.config.encodingMethod = elements.step2Encoding.value;
            state.pipeline.config.featureSelection = elements.step2FeatureSelection.checked;
            state.pipeline.config.nFeaturesToSelect = elements.step2NFeatures.value ? parseInt(elements.step2NFeatures.value) : null;
            state.pipeline.config.selectionMethod = elements.step2SelectionMethod.value;
            state.pipeline.config.handleOutliers = elements.step2HandleOutliers.checked;
            state.pipeline.config.outlierMethod = elements.step2OutlierMethod.value;
            state.pipeline.config.outlierThreshold = parseFloat(elements.step2OutlierThreshold.value);
            state.pipeline.config.testSize = parseFloat(elements.step2TestSize.value);
            state.pipeline.config.randomState = parseInt(elements.step2RandomState.value);
            state.pipeline.config.stratify = elements.step2Stratify.checked;
            break;
        case 3:
            state.pipeline.config.modelNames = getSelectedModels();
            state.pipeline.config.tuneHyperparameters = elements.step3TuneHyperparams.checked;
            state.pipeline.config.cvFolds = parseInt(elements.step3CvFolds.value);
            state.pipeline.config.searchMethod = elements.step3SearchMethod.value;
            state.pipeline.config.nIter = parseInt(elements.step3NIters.value);
            break;
    }
}

// Get selected models
function getSelectedModels() {
    const checkboxes = elements.step3ModelSelection.querySelectorAll('input[type="checkbox"]:checked');
    return Array.from(checkboxes).map(cb => cb.value);
}

// Update step UI
function updateStepUI(step) {
    // Update step indicators
    elements.stepIndicators.forEach((indicator, index) => {
        const stepNum = index + 1;
        indicator.classList.toggle('active', stepNum === step);
        indicator.classList.toggle('completed', stepNum < step);
    });

    // Show/hide step content
    document.querySelectorAll('.step').forEach((stepEl, index) => {
        stepEl.classList.toggle('active', index + 1 === step);
    });
}

// Train models
async function trainModels() {
    if (!validateStep(3)) return;

    saveStepConfig(3);

    const btn = elements.step3Train;
    btn.disabled = true;
    btn.textContent = 'Training...';

    try {
        // Step 1: Preprocess
        showToast('Preprocessing data...', 'info');
        const preprocessResponse = await apiRequest('/preprocess', {
            method: 'POST',
            body: {
                dataset_name: state.pipeline.config.dataset,
                task_type: state.pipeline.config.taskType,
                target_column: state.pipeline.config.targetColumn || null,
                feature_columns: state.pipeline.config.featureColumns.length ? state.pipeline.config.featureColumns : null,
                exclude_columns: state.pipeline.config.excludeColumns.length ? state.pipeline.config.excludeColumns : null,
                scaling_method: state.pipeline.config.scalingMethod,
                encoding_method: state.pipeline.config.encodingMethod,
                feature_selection: state.pipeline.config.featureSelection,
                n_features_to_select: state.pipeline.config.nFeaturesToSelect,
                selection_method: state.pipeline.config.selectionMethod,
                handle_outliers: state.pipeline.config.handleOutliers,
                outlier_method: state.pipeline.config.outlierMethod,
                outlier_threshold: state.pipeline.config.outlierThreshold,
                test_size: state.pipeline.config.testSize,
                random_state: state.pipeline.config.randomState,
                stratify: state.pipeline.config.stratify
            }
        });

        if (!preprocessResponse.success) {
            throw new Error(preprocessResponse.message);
        }

        // Step 2: Train
        showToast('Training models...', 'info');
        const trainRequest = {
            dataset_name: state.pipeline.config.dataset,
            task_type: state.pipeline.config.taskType,
            model_names: state.pipeline.config.modelNames,
            tune_hyperparameters: state.pipeline.config.tuneHyperparameters,
            cv_folds: state.pipeline.config.cvFolds,
            search_method: state.pipeline.config.searchMethod,
            n_iter: state.pipeline.config.nIter,
            random_state: state.pipeline.config.randomState
        };

        const trainResponse = await apiRequest('/train', {
            method: 'POST',
            body: trainRequest
        });

        if (!trainResponse.success) {
            throw new Error(trainResponse.message);
        }

        state.pipeline.trainedModels = Object.keys(trainResponse.results);
        state.pipeline.bestModel = trainResponse.best_model;
        updateDashboardStats().catch((error) => {
            showToast(`Dashboard summary failed to refresh: ${error.message}`, 'error');
        });

        // Show results
        renderTrainingResults(trainResponse);
        goToStep(4);
        showToast('Training completed successfully!', 'success');

    } catch (error) {
        showToast(`Training failed: ${error.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.textContent = 'Train Models';
    }
}

// Render training results
function renderTrainingResults(response) {
    const container = elements.step4Results;
    container.innerHTML = '';

    // Best model badge
    const badge = document.createElement('div');
    badge.className = 'best-model-badge';
    badge.innerHTML = `
        <h4>Best Model: ${response.best_model}</h4>
        <div class="metric-grid">
            ${Object.entries(response.best_metrics).map(([key, value]) => `
                <div class="metric-card">
                    <div class="metric-value">${typeof value === 'number' ? value.toFixed(4) : value}</div>
                    <div class="metric-name">${key.toUpperCase()}</div>
                </div>
            `).join('')}
        </div>
    `;
    container.appendChild(badge);

    // Comparison table
    const tableContainer = document.createElement('div');
    tableContainer.className = 'table-container';

    const models = Object.keys(response.results);
    const metrics = Object.keys(response.results[models[0]] || {});

    let tableHtml = '<table><thead><tr><th>Model</th>';
    metrics.forEach(m => tableHtml += `<th>${m.toUpperCase()}</th>`);
    tableHtml += '</tr></thead><tbody>';

    models.forEach(model => {
        const isBest = model === response.best_model;
        tableHtml += `<tr class="${isBest ? 'best-row' : ''}"><td>${model}${isBest ? ' ⭐' : ''}</td>`;
        metrics.forEach(m => {
            const val = response.results[model][m];
            tableHtml += `<td>${typeof val === 'number' ? val.toFixed(4) : val}</td>`;
        });
        tableHtml += '</tr>';
    });

    tableHtml += '</tbody></table>';
    tableContainer.innerHTML = tableHtml;
    container.appendChild(tableContainer);

    renderTrainingHistory(response.training_history || {}, container);

    // Download buttons
    const downloads = document.createElement('div');
    downloads.className = 'download-buttons';
    downloads.innerHTML = `
        <button class="btn btn-secondary btn-sm" onclick="downloadModel('${state.pipeline.config.dataset}', '${response.best_model}')">Download Best Model</button>
        <button class="btn btn-secondary btn-sm" onclick="downloadFeatureEngineer('${state.pipeline.config.dataset}')">Download Feature Engineer</button>
        <button class="btn btn-secondary btn-sm" onclick="downloadComparison('${state.pipeline.config.dataset}')">Download Comparison</button>
    `;
    container.appendChild(downloads);
}

function renderTrainingHistory(trainingHistory, container) {
    Object.entries(trainingHistory).forEach(([modelName, history]) => {
        if (!history.loss || history.loss.length === 0) return;
        const values = history.loss;
        const minimum = Math.min(...values);
        const maximum = Math.max(...values);
        const span = maximum - minimum || 1;
        const points = values.map((value, index) => {
            const x = values.length === 1 ? 150 : (index / (values.length - 1)) * 290 + 5;
            const y = 65 - ((value - minimum) / span) * 55;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
        }).join(' ');
        const finalValidation = history.validation_score?.slice(-1)[0];
        const figure = document.createElement('figure');
        figure.className = 'card training-history';
        figure.innerHTML = `
            <figcaption>${escapeHtml(modelName)} training loss (${values.length} epochs)</figcaption>
            <svg viewBox="0 0 300 75" role="img" aria-label="${escapeHtml(modelName)} training loss curve">
                <polyline points="${points}" fill="none" stroke="currentColor" stroke-width="2"></polyline>
            </svg>
            <p>Final loss: ${values[values.length - 1].toFixed(5)}${
                Number.isFinite(finalValidation) ? ` · Validation score: ${finalValidation.toFixed(4)}` : ''
            }</p>
        `;
        container.appendChild(figure);
    });
}

// Load results page
async function loadResultsPage() {
    if (!elements.resultsDataset.value) return;

    try {
        const comparison = await apiRequest(`/compare`, {
            method: 'POST',
            body: {
                dataset_name: elements.resultsDataset.value,
                task_type: getTaskTypeForDataset(elements.resultsDataset.value)
            }
        });

        state.results.comparison = comparison;
        elements.resultsContent.classList.remove('hidden');
        renderComparisonTable(comparison);
        updateBestModelBadge(comparison);
        populateModelSelect(comparison);
    } catch (error) {
        // No comparison yet
        elements.resultsContent.classList.remove('hidden');
        elements.comparisonTable.innerHTML = '<p class="empty-state">No trained models found. Train models first in the Pipeline page.</p>';
    }
}

// Get task type for dataset
function getTaskTypeForDataset(name) {
    const ds = state.datasets.predefined.find(d => d.name === name);
    if (ds) return ds.task_type;
    const custom = state.datasets.custom.find(d => d.name === name);
    if (custom) return custom.task_type;
    return 'classification';
}

// Render comparison table
function renderComparisonTable(comparison) {
    const container = elements.comparisonTable;
    const df = comparison.comparison;

    const models = Object.keys(df);
    const metrics = Object.keys(df[models[0]] || {});

    let html = '<div class="table-container"><table><thead><tr><th>Model</th>';
    metrics.forEach(m => html += `<th>${m.toUpperCase()}</th>`);
    html += '</tr></thead><tbody>';

    models.forEach(model => {
        const isBest = model === comparison.best_model;
        html += `<tr class="${isBest ? 'best-row' : ''}"><td>${model}${isBest ? ' ⭐' : ''}</td>`;
        metrics.forEach(m => {
            const val = df[model][m];
            html += `<td>${typeof val === 'number' ? val.toFixed(4) : val}</td>`;
        });
        html += '</tr>';
    });

    html += '</tbody></table></div>';
    container.innerHTML = html;
}

// Update best model badge
function updateBestModelBadge(comparison) {
    elements.bestModelName.textContent = comparison.best_model;
    const primaryMetric = comparison.task_type === 'regression' ? 'r2' :
                          comparison.task_type === 'classification' ? 'f1' : 'silhouette';
    const score = comparison.best_metrics[primaryMetric];
    elements.bestModelScore.textContent = typeof score === 'number' ? score.toFixed(4) : score;
}

// Populate model select
function populateModelSelect(comparison) {
    [elements.resultsModel, elements.predictionModel].forEach((select) => {
        const prompt = select === elements.resultsModel ? 'Select a model...' : 'Use best model';
        select.replaceChildren(new Option(prompt, ''));
        Object.keys(comparison.comparison).forEach(model => {
            select.appendChild(new Option(model, model));
        });
    });
}

// On results dataset change
async function onResultsDatasetChange() {
    if (!elements.resultsDataset.value) {
        elements.resultsContent.classList.add('hidden');
        return;
    }
    await loadResultsPage();
}

// On results model change
async function onResultsModelChange() {
    const modelName = elements.resultsModel.value;
    if (!modelName) return;

    try {
        const evaluation = await apiRequest('/evaluate', {
            method: 'POST',
            body: {
                dataset_name: elements.resultsDataset.value,
                task_type: getTaskTypeForDataset(elements.resultsDataset.value),
                model_name: modelName
            }
        });

        state.results.evaluation = evaluation;
        renderEvaluationDetails(evaluation);
        loadVisualizations(elements.resultsDataset.value);
    } catch (error) {
        showToast('Failed to load evaluation', 'error');
    }
}

// Render evaluation details
function renderEvaluationDetails(evaluation) {
    const container = elements.evaluationDetails;
    const metrics = evaluation.metrics;

    let html = '<h4>Detailed Metrics</h4><div class="metric-grid">';
    Object.entries(metrics).forEach(([key, value]) => {
        html += `
            <div class="metric-card">
                <div class="metric-value">${typeof value === 'number' ? value.toFixed(4) : value}</div>
                <div class="metric-name">${key.toUpperCase()}</div>
            </div>
        `;
    });
    html += '</div>';

    if (evaluation.confusion_matrix) {
        html += '<h4>Confusion Matrix</h4><div class="table-container"><table>';
        evaluation.confusion_matrix.forEach((row, i) => {
            html += '<tr>';
            row.forEach((val, j) => {
                html += `<td${i === j ? ' class="correct"' : ''}>${val}</td>`;
            });
            html += '</tr>';
        });
        html += '</table></div>';
    }

    if (evaluation.classification_report) {
        html += '<h4>Classification Report</h4><pre>' + JSON.stringify(evaluation.classification_report, null, 2) + '</pre>';
    }

    container.innerHTML = html;
}

// Load visualizations
async function loadVisualizations(datasetName) {
    const container = elements.visualizationsGrid;
    container.innerHTML = '<p class="empty-state">Loading visualizations...</p>';

    try {
        // Try to get visualization list from reports/figures
        const response = await apiRequest(`/visualizations/${encodeURIComponent(datasetName)}`);
        const visualizations = response.visualizations || [];
        if (!visualizations.length) {
            container.innerHTML = '<p class="empty-state">No visualizations available for this dataset.</p>';
            return;
        }
        container.innerHTML = visualizations.map((item) => `
            <figure class="eda-result">
                <figcaption>${escapeHtml(item.name)}</figcaption>
                <img src="${API_BASE}${item.url}" alt="${escapeHtml(item.name)}" loading="lazy">
            </figure>
        `).join('');
    } catch {
        container.innerHTML = '<p class="empty-state">No visualizations available.</p>';
    }
}

// Make prediction
async function makePrediction(e) {
    e.preventDefault();
    const textarea = elements.predictionForm.querySelector('textarea');
    let features;
    try {
        features = JSON.parse(textarea.value);
        if (!Array.isArray(features)) features = [features];
    } catch (error) {
        showToast('Prediction input must be valid JSON', 'error');
        return;
    }

    try {
        const response = await apiRequest('/predict', {
            method: 'POST',
            body: {
                dataset_name: elements.resultsDataset.value,
                features,
                model_name: elements.predictionModel.value || null
            }
        });

        elements.predictionResults.classList.remove('hidden');
        elements.predictionOutput.textContent = JSON.stringify(response, null, 2);
        showToast('Prediction completed', 'success');
    } catch (error) {
        showToast(`Prediction failed: ${error.message}`, 'error');
    }
}

// Inspect dataset
async function inspectDataset() {
    const datasetName = elements.inspectDatasetSelect.value;
    if (!datasetName) {
        showToast('Please select a dataset', 'error');
        return;
    }

    try {
        const preview = await apiRequest(`/datasets/${datasetName}/preview`);
        renderInspectResult(preview, datasetName);
        elements.edaSection.classList.remove('hidden');
    } catch (error) {
        showToast('Failed to inspect dataset', 'error');
    }
}

// Render inspect result
function renderInspectResult(preview, datasetName) {
    const container = elements.inspectResult;
    container.classList.remove('hidden');

    let html = `
        <h4>Dataset Preview: ${escapeHtml(formatDatasetName(datasetName))}</h4>
        <div class="metric-grid">
            <div class="metric-card"><div class="metric-value">${preview.shape[0]}</div><div class="metric-name">Rows</div></div>
            <div class="metric-card"><div class="metric-value">${preview.shape[1]}</div><div class="metric-name">Columns</div></div>
            <div class="metric-card"><div class="metric-value">${preview.duplicates}</div><div class="metric-name">Duplicates</div></div>
            <div class="metric-card"><div class="metric-value">${preview.numeric_columns.length}</div><div class="metric-name">Numeric Cols</div></div>
        </div>
    `;

    // Missing values
    const missingTotal = Object.values(preview.missing_values).reduce((a, b) => a + b, 0);
    if (missingTotal > 0) {
        html += '<h4>Missing Values</h4><div class="table-container"><table><thead><tr><th>Column</th><th>Missing</th><th>%</th></tr></thead><tbody>';
        Object.entries(preview.missing_values).forEach(([col, count]) => {
            if (count > 0) {
                html += `<tr><td>${escapeHtml(col)}</td><td>${count}</td><td>${preview.missing_percentages[col]}%</td></tr>`;
            }
        });
        html += '</tbody></table></div>';
    }

    // Column types
    html += '<h4>Column Types</h4><div class="table-container"><table><thead><tr><th>Column</th><th>Type</th></tr></thead><tbody>';
    Object.entries(preview.dtypes).forEach(([col, type]) => {
        html += `<tr><td>${escapeHtml(col)}</td><td>${escapeHtml(type)}</td></tr>`;
    });
    html += '</tbody></table></div>';

    // Sample data
    html += '<h4>Sample Data (First 5 rows)</h4><div class="table-container"><table><thead><tr>';
    if (preview.head.length > 0) {
        Object.keys(preview.head[0]).forEach(col => html += `<th>${escapeHtml(col)}</th>`);
        html += '</tr></thead><tbody>';
        preview.head.forEach(row => {
            html += '<tr>';
            Object.values(row).forEach(val => html += `<td>${escapeHtml(String(val ?? ''))}</td>`);
            html += '</tr>';
        });
    }
    html += '</tbody></table></div>';

    container.innerHTML = html;
}

// Generate EDA
async function generateEDA() {
    const datasetName = elements.edaDatasetSelect.value;
    if (!datasetName) {
        showToast('Please select a dataset', 'error');
        return;
    }

    const checkboxes = elements.edaOptions.querySelectorAll('input[type="checkbox"]:checked');
    const vizTypes = Array.from(checkboxes).map(cb => cb.value);

    if (vizTypes.length === 0) {
        showToast('Please select at least one visualization type', 'error');
        return;
    }

    elements.generateEdaBtn.disabled = true;
    elements.generateEdaBtn.textContent = 'Generating...';

    try {
        const response = await apiRequest('/eda', {
            method: 'POST',
            body: { dataset_name: datasetName, viz_types: vizTypes }
        });

        renderEDAResults(response.visualizations);
        showToast(`Generated ${response.visualizations.length} visualizations`, 'success');
    } catch (error) {
        showToast(`EDA generation failed: ${error.message}`, 'error');
    } finally {
        elements.generateEdaBtn.disabled = false;
        elements.generateEdaBtn.textContent = 'Generate EDA';
    }
}

// Render EDA results
function renderEDAResults(vizPaths) {
    const container = elements.edaResults;
    container.innerHTML = '';

    vizPaths.forEach(path => {
        const filename = path.split(/[\\/]/).pop();
        const div = document.createElement('div');
        div.className = 'eda-result';
        div.innerHTML = `
            <h5>${escapeHtml(filename)}</h5>
            <img src="${API_BASE}/visualizations/${encodeURIComponent(elements.edaDatasetSelect.value)}/${encodeURIComponent(filename)}" alt="${escapeHtml(filename)}" onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
            <p class="empty-state" style="display:none;">Image not available</p>
        `;
        container.appendChild(div);
    });
}

// Update dashboard stats
async function updateDashboardStats() {
    elements.statDatasets.textContent = state.datasets.predefined.length + state.datasets.custom.length;
    const summary = await apiRequest('/summary');
    elements.statModels.textContent = summary.models_available;
    elements.statTrained.textContent = summary.models_trained;
    elements.statTaskCount.textContent = summary.task_types_evaluated;
}

// File upload handlers
function handleDragOver(e) {
    e.preventDefault();
    elements.uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    elements.uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    elements.uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        uploadFile(files[0]);
    }
}

function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        uploadFile(files[0]);
    }
}

// Upload file
async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    elements.uploadProgress.classList.remove('hidden');
    elements.progressFill.style.width = '0%';
    elements.progressText.textContent = 'Uploading...';

    try {
        // Simulate progress
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += 10;
            if (progress > 90) progress = 90;
            elements.progressFill.style.width = `${progress}%`;
            elements.progressText.textContent = `Uploading... ${progress}%`;
        }, 100);

        const response = await fetch(`${API_BASE}/datasets/upload`, {
            method: 'POST',
            body: formData
        });

        clearInterval(progressInterval);
        elements.progressFill.style.width = '100%';
        elements.progressText.textContent = 'Processing...';

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || 'Upload failed');
        }

        elements.uploadProgress.classList.add('hidden');
        showUploadResult(result);
        await loadDatasets(); // Refresh dataset list
    } catch (error) {
        elements.uploadProgress.classList.add('hidden');
        showToast(`Upload failed: ${error.message}`, 'error');
    }
}

// Show upload result
function showUploadResult(result) {
    const container = elements.uploadResult;
    container.classList.remove('hidden');
    container.className = 'upload-result ' + (result.success ? 'success' : 'error');

    if (result.success) {
        container.innerHTML = `
            <h4>✅ ${result.message}</h4>
            <div class="preview-stats">
                <div class="stat-item">
                    <div class="stat-value">${result.preview.shape[0]}</div>
                    <div class="stat-label">Rows</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">${result.preview.shape[1]}</div>
                    <div class="stat-label">Columns</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">${result.suggested_task}</div>
                    <div class="stat-label">Suggested Task</div>
                </div>
            </div>
        `;
    } else {
        container.innerHTML = `<h4>❌ Upload Failed</h4><p>${result.message}</p>`;
    }
}

// Toast notifications
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;

    elements.toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(100%)';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// Download functions
async function downloadModel(datasetName, modelName) {
    try {
        const response = await fetch(`${API_BASE}/download/model/${datasetName}/${modelName}`);
        if (response.ok) {
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${modelName}_${datasetName}.joblib`;
            a.click();
            window.URL.revokeObjectURL(url);
            showToast('Model downloaded', 'success');
        }
    } catch (error) {
        showToast('Download failed', 'error');
    }
}

async function downloadFeatureEngineer(datasetName) {
    try {
        const response = await fetch(`${API_BASE}/download/feature-engineer/${datasetName}`);
        if (response.ok) {
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `feature_engineer_${datasetName}.joblib`;
            a.click();
            window.URL.revokeObjectURL(url);
            showToast('Feature engineer downloaded', 'success');
        }
    } catch (error) {
        showToast('Download failed', 'error');
    }
}

async function downloadComparison(datasetName) {
    datasetName = datasetName || elements.resultsDataset.value;
    try {
        const response = await fetch(`${API_BASE}/download/comparison/${datasetName}`);
        if (!response.ok) throw new Error('Comparison file not available');
        if (response.ok) {
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${datasetName}_comparison.csv`;
            a.click();
            window.URL.revokeObjectURL(url);
            showToast('Comparison downloaded', 'success');
        }
    } catch (error) {
        showToast(`Comparison download failed: ${error.message}`, 'error');
    }
}

async function downloadReport(datasetName) {
    datasetName = datasetName || elements.resultsDataset.value;
    try {
        const response = await fetch(`${API_BASE}/download/report/${datasetName}`);
        if (!response.ok) throw new Error('Report not available');
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `${datasetName}_evaluation_report.md`;
        link.click();
        window.URL.revokeObjectURL(url);
    } catch (error) {
        showToast(`Report download failed: ${error.message}`, 'error');
    }
}

// Populate model selection in step 3
function populateModelSelection(taskType) {
    const container = elements.step3ModelSelection;
    const models = getModelsForTask(taskType);

    container.innerHTML = models.map(model => `
        <label class="model-checkbox">
            <input type="checkbox" value="${model.name}">
            <div class="model-checkbox-label">
                <span class="model-checkbox-name">${model.display}</span>
                <span class="model-checkbox-type">${model.type}</span>
            </div>
        </label>
    `).join('');

    // Add change listeners
    container.querySelectorAll('input[type="checkbox"]').forEach(cb => {
        cb.addEventListener('change', (e) => {
            e.target.closest('.model-checkbox').classList.toggle('selected', e.target.checked);
        });
    });
}

// Get models for task type
function getModelsForTask(taskType) {
    const modelLists = {
        regression: [
            { name: 'linear_regression', display: 'Linear Regression', type: 'Linear' },
            { name: 'decision_tree', display: 'Decision Tree Regressor', type: 'Tree' },
            { name: 'random_forest', display: 'Random Forest', type: 'Tree' },
            { name: 'mlp', display: 'Neural Network Regressor', type: 'Neural Network' }
        ],
        classification: [
            { name: 'logistic_regression', display: 'Logistic Regression', type: 'Linear' },
            { name: 'random_forest', display: 'Random Forest', type: 'Tree' },
            { name: 'svm', display: 'Support Vector Machine', type: 'SVM' },
            { name: 'knn', display: 'K-Nearest Neighbors', type: 'Instance' },
            { name: 'naive_bayes', display: 'Naive Bayes', type: 'Probabilistic' },
            { name: 'decision_tree', display: 'Decision Tree', type: 'Tree' },
            { name: 'mlp', display: 'Neural Network', type: 'Neural Network' }
        ],
        clustering: [
            { name: 'kmeans', display: 'K-Means', type: 'Centroid' }
        ]
    };

    return modelLists[taskType] || [];
}

// Initialize
document.addEventListener('DOMContentLoaded', () => populateModelSelection('regression'));

// Make functions globally accessible for onclick handlers
window.downloadModel = downloadModel;
window.downloadFeatureEngineer = downloadFeatureEngineer;
window.downloadComparison = downloadComparison;
window.downloadReport = downloadReport;
window.navigateTo = navigateTo;
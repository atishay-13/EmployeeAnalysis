// Fixed Ultimate Employee Analytics Dashboard - Main Application
class FixedUltimateAnalyticsDashboard {
    constructor() {
        this.dataLoader = new FixedDataLoader();
        this.chartManager = new ChartManager();
        this.currentData = null;
        this.filteredData = null;
        this.currentFilters = {};
        
        this.init();
    }

    async init() {
        console.log('🚀 Initializing Fixed Ultimate Employee Analytics Dashboard...');
        
        // Show loading overlay
        this.showLoading();
        
        try {
            // Quick initialization - bypass complex loading
            console.log('📊 Quick loading employee data...');
            
            // Generate simple demo data immediately
            this.currentData = this.generateQuickDemoData();
            this.filteredData = this.currentData;
            
            console.log(`✅ Loaded ${this.currentData.length} employee records`);
            
            // Initialize UI quickly
            console.log('🔧 Initializing UI...');
            this.initializeUI();
            this.setupEventListeners();
            this.updateDashboard();
            
            // Hide loading overlay immediately
            this.hideLoading();
            
            console.log('✅ Dashboard initialized successfully');
            
        } catch (error) {
            console.error('❌ Error initializing dashboard:', error);
            // Force hide loading even on error
            this.hideLoading();
            this.showError(`Dashboard initialization error: ${error.message}`);
        }
    }

    generateQuickDemoData() {
        console.log('🔧 Generating quick demo data...');
        
        const data = [];
        const departments = ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations'];
        const archetypes = [
            'Technical Specialists', 'Team Leaders', 'High Performers', 'Steady Contributors',
            'Rising Stars', 'Experienced Veterans', 'Creative Innovators', 'Client Champions',
            'Process Optimizers', 'Collaboration Masters', 'Strategic Thinkers', 'Quality Experts',
            'Learning Enthusiasts', 'Mentorship Leaders', 'Change Agents', 'Remote Specialists',
            'Cross-Functional Bridges', 'Performance Coaches', 'Cultural Champions'
        ];
        
        // Generate 1000 employees quickly
        for (let i = 1; i <= 1000; i++) {
            const age = 25 + Math.floor(Math.random() * 40);
            const performance = 2.5 + Math.random() * 2.5;
            const salary = 50000 + Math.floor(Math.random() * 100000);
            const cluster_id = Math.floor(Math.random() * 19);
            
            data.push({
                employee_id: i,
                age: age,
                salary: salary,
                performance_score: Math.round(performance * 100) / 100,
                years_at_company: Math.round(Math.random() * 15 * 100) / 100,
                department: departments[Math.floor(Math.random() * departments.length)],
                gender: Math.random() > 0.5 ? 'Male' : 'Female',
                cluster_id: cluster_id,
                archetype: archetypes[cluster_id],
                promotion: Math.random() < 0.15 ? 1 : 0,
                bonus: Math.random() < 0.25 ? 1 : 0,
                demotion: Math.random() < 0.05 ? 1 : 0
            });
        }
        
        console.log(`✅ Generated ${data.length} demo employees`);
        return data;
    }

    initializeUI() {
        // Update data source info
        const dataSourceElement = document.getElementById('dataSourceInfo');
        if (dataSourceElement) {
            dataSourceElement.textContent = this.dataLoader.getDataSource();
        }

        // Initialize filters
        this.initializeFilters();
        
        // Set initial tab
        this.showTab('overview');
    }

    initializeFilters() {
        console.log('🔧 Initializing filters...');
        
        // Populate cluster filter
        const clusterFilter = document.getElementById('clusterFilter');
        if (clusterFilter) {
            const clusters = this.dataLoader.getClusters();
            clusterFilter.innerHTML = '<option value="all">All Clusters</option>';
            clusters.forEach(cluster => {
                const option = document.createElement('option');
                option.value = cluster;
                option.textContent = `Cluster ${cluster}`;
                clusterFilter.appendChild(option);
            });
            console.log(`   Added ${clusters.length} cluster options`);
        }

        // Populate department filter
        const departmentFilter = document.getElementById('departmentFilter');
        if (departmentFilter) {
            const departments = this.dataLoader.getDepartments();
            departmentFilter.innerHTML = '<option value="all">All Departments</option>';
            departments.forEach(dept => {
                const option = document.createElement('option');
                option.value = dept;
                option.textContent = dept;
                departmentFilter.appendChild(option);
            });
            console.log(`   Added ${departments.length} department options`);
        }

        // Initialize range sliders with data-driven ranges
        this.initializeRangeSliders();
    }

    initializeRangeSliders() {
        if (!this.currentData || this.currentData.length === 0) return;
        
        // Get data ranges
        const performances = this.currentData.map(emp => emp.performance_score || 0);
        const ages = this.currentData.map(emp => emp.age || 0);
        const salaries = this.currentData.map(emp => emp.salary || 0);
        
        const perfMin = Math.min(...performances);
        const perfMax = Math.max(...performances);
        const ageMin = Math.min(...ages);
        const ageMax = Math.max(...ages);
        const salaryMin = Math.min(...salaries);
        const salaryMax = Math.max(...salaries);
        
        // Performance range
        const perfMinSlider = document.getElementById('performanceMin');
        const perfMaxSlider = document.getElementById('performanceMax');
        const perfMinVal = document.getElementById('perfMinVal');
        const perfMaxVal = document.getElementById('perfMaxVal');

        if (perfMinSlider && perfMaxSlider && perfMinVal && perfMaxVal) {
            perfMinSlider.min = perfMin;
            perfMinSlider.max = perfMax;
            perfMinSlider.value = perfMin;
            perfMaxSlider.min = perfMin;
            perfMaxSlider.max = perfMax;
            perfMaxSlider.value = perfMax;
            
            perfMinVal.textContent = perfMin.toFixed(1);
            perfMaxVal.textContent = perfMax.toFixed(1);
            
            perfMinSlider.addEventListener('input', () => {
                perfMinVal.textContent = parseFloat(perfMinSlider.value).toFixed(1);
                this.applyFilters();
            });
            perfMaxSlider.addEventListener('input', () => {
                perfMaxVal.textContent = parseFloat(perfMaxSlider.value).toFixed(1);
                this.applyFilters();
            });
        }

        // Age range
        const ageMinSlider = document.getElementById('ageMin');
        const ageMaxSlider = document.getElementById('ageMax');
        const ageMinVal = document.getElementById('ageMinVal');
        const ageMaxVal = document.getElementById('ageMaxVal');

        if (ageMinSlider && ageMaxSlider && ageMinVal && ageMaxVal) {
            ageMinSlider.min = ageMin;
            ageMinSlider.max = ageMax;
            ageMinSlider.value = ageMin;
            ageMaxSlider.min = ageMin;
            ageMaxSlider.max = ageMax;
            ageMaxSlider.value = ageMax;
            
            ageMinVal.textContent = ageMin;
            ageMaxVal.textContent = ageMax;
            
            ageMinSlider.addEventListener('input', () => {
                ageMinVal.textContent = ageMinSlider.value;
                this.applyFilters();
            });
            ageMaxSlider.addEventListener('input', () => {
                ageMaxVal.textContent = ageMaxSlider.value;
                this.applyFilters();
            });
        }
        
        console.log('✅ Range sliders initialized with data ranges');
    }

    setupEventListeners() {
        console.log('🔧 Setting up event listeners...');
        
        // Navigation buttons
        document.querySelectorAll('.nav-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const tab = e.target.closest('.nav-btn').dataset.tab;
                this.showTab(tab);
            });
        });

        // Apply filters button
        const applyFiltersBtn = document.getElementById('applyFilters');
        if (applyFiltersBtn) {
            applyFiltersBtn.addEventListener('click', () => {
                this.applyFilters();
            });
        }

        // Filter dropdowns (immediate updates)
        const filterSelects = ['clusterFilter', 'departmentFilter'];
        filterSelects.forEach(selectId => {
            const select = document.getElementById(selectId);
            if (select) {
                select.addEventListener('change', () => {
                    this.applyFilters();
                });
            }
        });
        
        console.log('✅ Event listeners set up');
    }

    showTab(tabName) {
        // Update navigation
        document.querySelectorAll('.nav-btn').forEach(btn => {
            btn.classList.remove('active');
        });
        const activeBtn = document.querySelector(`[data-tab="${tabName}"]`);
        if (activeBtn) activeBtn.classList.add('active');

        // Update content
        document.querySelectorAll('.tab-content').forEach(content => {
            content.classList.remove('active');
        });
        const activeContent = document.getElementById(tabName);
        if (activeContent) activeContent.classList.add('active');

        // Update tab-specific content
        this.updateTabContent(tabName);
    }

    updateTabContent(tabName) {
        switch (tabName) {
            case 'overview':
                this.updateOverviewTab();
                break;
            case 'clusters':
                this.updateClustersTab();
                break;
            case 'vade':
                this.updateVadeTab();
                break;
            case 'analytics':
                this.updateAnalyticsTab();
                break;
            case 'predictions':
                this.updatePredictionsTab();
                break;
        }
    }

    applyFilters() {
        console.log('🔍 Applying filters...');
        
        // Collect filter values
        const filters = {
            cluster: document.getElementById('clusterFilter')?.value || 'all',
            department: document.getElementById('departmentFilter')?.value || 'all',
            performanceMin: parseFloat(document.getElementById('performanceMin')?.value || 1),
            performanceMax: parseFloat(document.getElementById('performanceMax')?.value || 5),
            ageMin: parseInt(document.getElementById('ageMin')?.value || 22),
            ageMax: parseInt(document.getElementById('ageMax')?.value || 65)
        };

        console.log('Filter values:', filters);

        this.currentFilters = filters;
        this.filteredData = this.dataLoader.getFilteredData(filters);
        
        // Update dashboard
        this.updateDashboard();
        
        console.log(`✅ Filters applied: ${this.filteredData.length} employees match criteria`);
    }

    updateDashboard() {
        this.updateMetrics();
        this.updateFilterSummary();
        this.updateCharts();
    }

    updateMetrics() {
        const data = this.filteredData || this.currentData;
        if (!data || data.length === 0) return;

        console.log(`📊 Updating metrics for ${data.length} employees`);

        // Calculate metrics
        const totalEmployees = data.length;
        const totalClusters = [...new Set(data.map(emp => emp.cluster_id))].length;
        
        const avgPerformance = data.reduce((sum, emp) => sum + (emp.performance_score || 0), 0) / totalEmployees;
        const avgSalary = data.reduce((sum, emp) => sum + (emp.salary || 0), 0) / totalEmployees;
        const promotionRate = data.reduce((sum, emp) => sum + (emp.promotion || 0), 0) / totalEmployees * 100;

        console.log(`   Avg Performance: ${avgPerformance.toFixed(2)}`);
        console.log(`   Avg Salary: ₹${Math.round(avgSalary).toLocaleString()}`);
        console.log(`   Promotion Rate: ${promotionRate.toFixed(1)}%`);

        // Update UI
        this.updateElement('totalEmployees', totalEmployees.toLocaleString());
        this.updateElement('totalClusters', totalClusters);
        this.updateElement('avgPerformance', avgPerformance.toFixed(2));
        this.updateElement('avgSalary', `₹${Math.round(avgSalary).toLocaleString()}`);
        this.updateElement('promotionRate', `${promotionRate.toFixed(1)}%`);

        // Update cluster analysis count
        this.updateElement('clusterAnalysisCount', totalClusters);
        this.updateElement('vadeClusters', totalClusters);
        this.updateElement('vadeClusterCount', totalClusters);

        // Update latent dimensions
        const embeddingCols = this.dataLoader.getEmbeddingColumns();
        this.updateElement('latentDims', embeddingCols.length);
    }

    updateFilterSummary() {
        const totalCount = this.currentData ? this.currentData.length : 0;
        const filteredCount = this.filteredData ? this.filteredData.length : 0;
        const clusterCount = this.filteredData ? [...new Set(this.filteredData.map(emp => emp.cluster_id))].length : 0;

        this.updateElement('totalCount', totalCount.toLocaleString());
        this.updateElement('filteredCount', filteredCount.toLocaleString());
        this.updateElement('clusterCount', clusterCount);
    }

    updateCharts() {
        const data = this.filteredData || this.currentData;
        if (!data || data.length === 0) return;

        console.log(`📈 Updating charts for ${data.length} employees`);

        // Create charts
        this.chartManager.createDepartmentChart(data);
        this.chartManager.createClusterChart(data);
        this.chartManager.createPerformanceSalaryPlot(data);
        this.chartManager.createOutcomesChart(data);
    }

    updateOverviewTab() {
        console.log('📊 Updating overview tab');
        // Charts are updated in updateCharts()
    }

    updateClustersTab() {
        const data = this.filteredData || this.currentData;
        if (!data) return;

        console.log('🎯 Updating clusters tab');

        // Update cluster characteristics table
        this.updateClusterTable(data);
        
        // Update cluster analysis charts
        this.chartManager.createPerformanceByClusterChart(data);
        this.chartManager.createSalaryByClusterChart(data);
        this.chartManager.createOutcomeRatesChart(data);
        
        // Update cluster profiles
        this.updateClusterProfiles(data);
    }

    updateClusterTable(data) {
        const characteristics = this.dataLoader.getClusterCharacteristics(data);
        const tableBody = document.querySelector('#clusterTable tbody');
        
        if (!tableBody) return;

        tableBody.innerHTML = '';
        
        characteristics.forEach(cluster => {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td>Cluster ${cluster.cluster_id}</td>
                <td>${cluster.size}</td>
                <td>${cluster.percentage}%</td>
                <td>${cluster.avg_age}</td>
                <td>₹${parseInt(cluster.avg_salary).toLocaleString()}</td>
                <td>${cluster.avg_performance}</td>
                <td>${cluster.promotion_rate}%</td>
                <td>${cluster.archetype_name}</td>
            `;
            tableBody.appendChild(row);
        });
    }

    updateClusterProfiles(data) {
        const characteristics = this.dataLoader.getClusterCharacteristics(data);
        const container = document.getElementById('clusterProfiles');
        
        if (!container) return;

        container.innerHTML = '';
        
        characteristics.slice(0, 6).forEach(cluster => {
            const card = document.createElement('div');
            card.className = 'cluster-profile-card';
            card.innerHTML = `
                <h4>Cluster ${cluster.cluster_id}: ${cluster.archetype_name}</h4>
                <p>${cluster.archetype_description}</p>
                <div class="profile-metrics">
                    <div>Size: ${cluster.size} (${cluster.percentage}%)</div>
                    <div>Avg Performance: ${cluster.avg_performance}</div>
                    <div>Avg Salary: ₹${parseInt(cluster.avg_salary).toLocaleString()}</div>
                    <div>Promotion Rate: ${cluster.promotion_rate}%</div>
                </div>
            `;
            container.appendChild(card);
        });
    }

    updateVadeTab() {
        const data = this.filteredData || this.currentData;
        if (!data) return;

        console.log('🧠 Updating VaDE tab');

        // Update embedding visualization
        const embeddingCols = this.dataLoader.getEmbeddingColumns();
        if (embeddingCols.length >= 2) {
            this.chartManager.createEmbeddingPlot(data, embeddingCols);
            this.chartManager.createEmbeddingVarianceChart(data, embeddingCols);
        }

        // Update quality metrics
        const qualityMetrics = this.dataLoader.calculateQualityMetrics(data);
        this.updateElement('clusterBalance', qualityMetrics.balance.toFixed(3));
        this.updateElement('silhouetteScore', qualityMetrics.silhouette.toFixed(3));
        this.updateElement('clusterDiversity', qualityMetrics.diversity.toFixed(3));
    }

    updateAnalyticsTab() {
        console.log('📊 Updating analytics tab');
        
        // Create evolution chart
        this.chartManager.createEvolutionChart();
        
        // Create correlation plot (placeholder)
        this.createCorrelationPlot();
        
        // Create trend plot (placeholder)
        this.createTrendPlot();
    }

    updatePredictionsTab() {
        const data = this.filteredData || this.currentData;
        if (!data) return;

        console.log('🔮 Updating predictions tab');

        // Update prediction summary
        const promotionCandidates = data.filter(emp => emp.promotion === 1).length;
        const bonusRecipients = data.filter(emp => emp.bonus === 1).length;
        const atRiskEmployees = data.filter(emp => emp.demotion === 1).length;

        this.updateElement('promotionCandidates', promotionCandidates);
        this.updateElement('bonusRecipients', bonusRecipients);
        this.updateElement('atRiskEmployees', atRiskEmployees);

        // Update recommendations
        this.updateRecommendations(data);
    }

    updateRecommendations(data) {
        const characteristics = this.dataLoader.getClusterCharacteristics(data);
        const container = document.getElementById('recommendationsGrid');
        
        if (!container) return;

        container.innerHTML = '';
        
        characteristics.slice(0, 4).forEach(cluster => {
            const card = document.createElement('div');
            card.className = 'recommendation-card';
            
            const recommendations = this.generateRecommendations(cluster);
            
            card.innerHTML = `
                <h4>Cluster ${cluster.cluster_id}: ${cluster.archetype_name} (${cluster.size} employees)</h4>
                <div class="rec-content">
                    <div class="rec-section">
                        <h5>Development Focus:</h5>
                        <ul>
                            ${recommendations.development.map(rec => `<li>${rec}</li>`).join('')}
                        </ul>
                    </div>
                    <div class="rec-section">
                        <h5>Retention Strategy:</h5>
                        <ul>
                            ${recommendations.retention.map(rec => `<li>${rec}</li>`).join('')}
                        </ul>
                    </div>
                </div>
            `;
            container.appendChild(card);
        });
    }

    generateRecommendations(cluster) {
        const development = [];
        const retention = [];

        if (parseFloat(cluster.avg_performance) > 4.0) {
            development.push('Leadership development programs');
            development.push('Stretch assignments');
        } else if (parseFloat(cluster.avg_performance) < 3.0) {
            development.push('Performance improvement plans');
            development.push('Skills training');
        } else {
            development.push('Career development planning');
            development.push('Cross-functional exposure');
        }

        if (parseInt(cluster.avg_salary) > 150000) {
            retention.push('Equity compensation');
            retention.push('Executive perks');
        } else {
            retention.push('Competitive salary review');
            retention.push('Performance bonuses');
        }

        if (parseFloat(cluster.promotion_rate) > 20) {
            retention.push('Fast-track career paths');
        } else {
            retention.push('Clear advancement criteria');
        }

        return { development, retention };
    }

    createCorrelationPlot() {
        const container = document.getElementById('correlationPlot');
        if (!container) return;

        const correlationData = [
            {
                z: [
                    [1, 0.8, 0.3, 0.2],
                    [0.8, 1, 0.4, 0.1],
                    [0.3, 0.4, 1, 0.6],
                    [0.2, 0.1, 0.6, 1]
                ],
                x: ['Performance', 'Salary', 'Experience', 'Age'],
                y: ['Performance', 'Salary', 'Experience', 'Age'],
                type: 'heatmap',
                colorscale: 'RdBu'
            }
        ];

        const layout = {
            title: '',
            xaxis: { title: 'Features' },
            yaxis: { title: 'Features' },
            plot_bgcolor: 'rgba(0,0,0,0)',
            paper_bgcolor: 'rgba(0,0,0,0)',
            font: { family: 'Segoe UI, Tahoma, Geneva, Verdana, sans-serif' }
        };

        Plotly.newPlot(container, correlationData, layout, { responsive: true, displayModeBar: false });
    }

    createTrendPlot() {
        const container = document.getElementById('trendPlot');
        if (!container) return;

        const data = this.filteredData || this.currentData;
        if (!data) return;

        const trace = {
            x: data.map(emp => emp.years_at_company || 0),
            y: data.map(emp => emp.performance_score || 0),
            mode: 'markers',
            type: 'scatter',
            name: 'Employees',
            marker: { size: 6, opacity: 0.6, color: '#667eea' }
        };

        const layout = {
            title: '',
            xaxis: { title: 'Years at Company', gridcolor: 'rgba(0,0,0,0.1)' },
            yaxis: { title: 'Performance Score', gridcolor: 'rgba(0,0,0,0.1)' },
            plot_bgcolor: 'rgba(0,0,0,0)',
            paper_bgcolor: 'rgba(0,0,0,0)',
            font: { family: 'Segoe UI, Tahoma, Geneva, Verdana, sans-serif' },
            showlegend: false
        };

        Plotly.newPlot(container, [trace], layout, { responsive: true, displayModeBar: false });
    }

    updateElement(id, value) {
        const element = document.getElementById(id);
        if (element) {
            element.textContent = value;
        }
    }

    showLoading() {
        const overlay = document.getElementById('loadingOverlay');
        if (overlay) {
            overlay.style.display = 'flex';
        }
    }

    hideLoading() {
        const overlay = document.getElementById('loadingOverlay');
        if (overlay) {
            overlay.style.display = 'none';
        }
    }

    showError(message) {
        console.error(message);
        alert(message);
    }
}

// Initialize dashboard when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    try {
        console.log('🚀 Starting dashboard initialization...');
        window.dashboard = new FixedUltimateAnalyticsDashboard();
    } catch (error) {
        console.error('❌ Dashboard initialization failed:', error);
        // Force hide loading overlay on error
        const loadingOverlay = document.getElementById('loadingOverlay');
        if (loadingOverlay) {
            loadingOverlay.style.display = 'none';
        }
        // Show error message
        document.body.innerHTML = `
            <div style="padding: 2rem; text-align: center; font-family: Arial, sans-serif;">
                <h1>🔧 Dashboard Loading Error</h1>
                <p>There was an issue loading the dashboard. Please refresh the page.</p>
                <button onclick="location.reload()" style="padding: 1rem 2rem; background: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer;">
                    🔄 Refresh Page
                </button>
            </div>
        `;
    }
});

// Export for debugging
window.FixedUltimateAnalyticsDashboard = FixedUltimateAnalyticsDashboard;

// Performance Evaluation Service Integration
class PerformanceEvaluationService {
    constructor() {
        this.apiBaseUrl = 'http://localhost:8000';
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.checkApiStatus();
    }

    setupEventListeners() {
        // File upload handling
        const fileInput = document.getElementById('performanceFileInput');
        const fileLabel = document.getElementById('performanceFileLabel');
        const uploadForm = document.getElementById('performanceUploadForm');

        if (fileInput && fileLabel) {
            fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
            
            // Drag and drop
            fileLabel.addEventListener('dragover', (e) => this.handleDragOver(e));
            fileLabel.addEventListener('dragleave', (e) => this.handleDragLeave(e));
            fileLabel.addEventListener('drop', (e) => this.handleFileDrop(e));
        }

        if (uploadForm) {
            uploadForm.addEventListener('submit', (e) => this.handleFormSubmit(e));
        }
    }

    async checkApiStatus() {
        const apiStatusElement = document.getElementById('apiStatus');
        const modelsStatusElement = document.getElementById('modelsStatus');

        try {
            // Check API health
            const response = await fetch(`${this.apiBaseUrl}/`, { timeout: 5000 });
            
            if (response.ok) {
                const data = await response.json();
                this.updateStatus(apiStatusElement, 'online', '✅ Online');
                
                // Check models
                const modelsResponse = await fetch(`${this.apiBaseUrl}/models`);
                if (modelsResponse.ok) {
                    const modelsData = await modelsResponse.json();
                    const modelCount = Object.keys(modelsData.available_models || {}).length;
                    this.updateStatus(modelsStatusElement, 'online', `✅ ${modelCount} Models Loaded`);
                } else {
                    this.updateStatus(modelsStatusElement, 'offline', '❌ Models Not Available');
                }
            } else {
                this.updateStatus(apiStatusElement, 'offline', '❌ Offline');
                this.updateStatus(modelsStatusElement, 'offline', '❌ Not Available');
            }
        } catch (error) {
            console.error('API status check failed:', error);
            this.updateStatus(apiStatusElement, 'offline', '❌ Connection Failed');
            this.updateStatus(modelsStatusElement, 'offline', '❌ Not Available');
            
            // Show helpful message
            this.showApiHelp();
        }
    }

    updateStatus(element, status, text) {
        if (element) {
            element.textContent = text;
            element.className = `status-indicator ${status}`;
        }
    }

    showApiHelp() {
        const helpMessage = document.createElement('div');
        helpMessage.className = 'api-help';
        helpMessage.innerHTML = `
            <div style="background: #fff3cd; padding: 1rem; border-radius: 10px; margin: 1rem 0; border-left: 4px solid #ffc107;">
                <h4 style="color: #856404; margin-bottom: 0.5rem;">🔧 API Service Not Running</h4>
                <p style="color: #856404; margin-bottom: 0.5rem;">To use the Performance Evaluation Service, start the API:</p>
                <code style="background: #f8f9fa; padding: 0.5rem; border-radius: 5px; display: block; margin: 0.5rem 0;">
                    uvicorn api.employee_clustering_service:app --host 127.0.0.1 --port 8000
                </code>
                <p style="color: #856404; font-size: 0.9rem;">Then refresh this page to connect to the service.</p>
            </div>
        `;
        
        const apiStatusSection = document.querySelector('.api-status');
        if (apiStatusSection && !apiStatusSection.querySelector('.api-help')) {
            apiStatusSection.appendChild(helpMessage);
        }
    }

    handleFileSelect(event) {
        const file = event.target.files[0];
        if (file) {
            this.updateFileLabel(file);
        }
    }

    handleDragOver(event) {
        event.preventDefault();
        event.currentTarget.classList.add('dragover');
    }

    handleDragLeave(event) {
        event.preventDefault();
        event.currentTarget.classList.remove('dragover');
    }

    handleFileDrop(event) {
        event.preventDefault();
        event.currentTarget.classList.remove('dragover');
        
        const files = event.dataTransfer.files;
        if (files.length > 0) {
            const fileInput = document.getElementById('performanceFileInput');
            fileInput.files = files;
            this.updateFileLabel(files[0]);
        }
    }

    updateFileLabel(file) {
        const fileLabel = document.getElementById('performanceFileLabel');
        if (fileLabel) {
            fileLabel.innerHTML = `
                <div class="upload-icon">✅</div>
                <div class="upload-text">
                    <h4 style="color: #28a745;">${file.name}</h4>
                    <p>${(file.size / 1024 / 1024).toFixed(2)} MB - Ready to analyze</p>
                </div>
            `;
        }
    }

    async handleFormSubmit(event) {
        event.preventDefault();
        
        const fileInput = document.getElementById('performanceFileInput');
        const file = fileInput.files[0];
        
        if (!file) {
            alert('Please select a CSV file');
            return;
        }

        // Show loading
        this.showLoading();
        
        try {
            const formData = new FormData();
            formData.append('file', file);
            formData.append('company_name', document.getElementById('companyNamePerf').value);
            formData.append('model_type', document.getElementById('modelTypePerf').value);
            
            const evaluationName = document.getElementById('evaluationName').value;
            if (evaluationName) {
                formData.append('evaluation_name', evaluationName);
            }

            // Always use the working performance evaluation endpoint
            const response = await fetch(`${this.apiBaseUrl}/evaluate-performance`, {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Analysis failed');
            }

            const result = await response.json();
            
            // Hide loading and show enhanced results
            this.hideLoading();
            this.displayEnhancedResults(result);

        } catch (error) {
            console.error('Analysis error:', error);
            this.hideLoading();
            this.showError(error.message);
        }
    }

    showLoading() {
        const loadingElement = document.getElementById('analysisLoading');
        const resultsElement = document.getElementById('performanceResults');
        const analyzeBtn = document.getElementById('analyzeBtn');
        
        if (loadingElement) loadingElement.style.display = 'block';
        if (resultsElement) resultsElement.style.display = 'none';
        if (analyzeBtn) analyzeBtn.disabled = true;
    }

    hideLoading() {
        const loadingElement = document.getElementById('analysisLoading');
        const analyzeBtn = document.getElementById('analyzeBtn');
        
        if (loadingElement) loadingElement.style.display = 'none';
        if (analyzeBtn) analyzeBtn.disabled = false;
    }

    displayResults(result, analysisType) {
        const resultsElement = document.getElementById('performanceResults');
        const summaryElement = document.getElementById('resultsSummary');
        const insightsElement = document.getElementById('performanceInsights');
        const downloadElement = document.getElementById('downloadSection');

        if (!resultsElement) return;

        // Show results section
        resultsElement.style.display = 'block';

        // Display summary
        if (summaryElement) {
            if (analysisType === 'performance') {
                this.displayPerformanceSummary(summaryElement, result);
            } else {
                this.displayAnalysisSummary(summaryElement, result);
            }
        }

        // Display insights
        if (insightsElement) {
            this.displayInsights(insightsElement, result);
        }

        // Display download links
        if (downloadElement) {
            this.displayDownloadLinks(downloadElement, result);
        }

        // Scroll to results
        resultsElement.scrollIntoView({ behavior: 'smooth' });
    }

    displayPerformanceSummary(element, result) {
        const summary = result.performance_summary || {};
        
        element.innerHTML = `
            <div class="summary-card high-performers">
                <h4>${summary.high_performers || 0}</h4>
                <p>High Performer Clusters</p>
            </div>
            <div class="summary-card solid-contributors">
                <h4>${summary.solid_contributors || 0}</h4>
                <p>Solid Contributor Clusters</p>
            </div>
            <div class="summary-card needs-improvement">
                <h4>${summary.needs_improvement || 0}</h4>
                <p>Needs Improvement Clusters</p>
            </div>
            <div class="summary-card retention-risk">
                <h4>${summary.retention_risk_level || 'Unknown'}</h4>
                <p>Overall Retention Risk</p>
            </div>
        `;
    }

    displayAnalysisSummary(element, result) {
        element.innerHTML = `
            <div class="summary-card">
                <h4>${result.total_employees || 0}</h4>
                <p>Employees Analyzed</p>
            </div>
            <div class="summary-card">
                <h4>${result.clusters_found || 0}</h4>
                <p>Clusters Identified</p>
            </div>
            <div class="summary-card">
                <h4>${result.model_used || 'Unknown'}</h4>
                <p>VaDE Model Used</p>
            </div>
            <div class="summary-card">
                <h4>✅</h4>
                <p>Analysis Complete</p>
            </div>
        `;
    }

    displayInsights(element, result) {
        const insights = result.key_insights || result.recommendations || [];
        
        if (insights.length === 0) {
            element.innerHTML = '<p>No specific insights available for this analysis.</p>';
            return;
        }

        const insightsHtml = insights.slice(0, 5).map(insight => {
            const priorityClass = insight.priority === 'High' ? 'high-priority' : 
                                 insight.priority === 'Critical' ? 'critical-priority' : '';
            
            return `
                <div class="insight-card ${priorityClass}">
                    <h4>${insight.category || insight.archetype || 'Insight'} ${insight.priority ? `(${insight.priority} Priority)` : ''}</h4>
                    <p><strong>Action:</strong> ${insight.action || insight.development_focus?.join(', ') || 'No specific action'}</p>
                    <p><strong>Expected Impact:</strong> ${insight.expected_impact || insight.business_impact || 'Positive business impact expected'}</p>
                </div>
            `;
        }).join('');

        element.innerHTML = insightsHtml;
    }

    displayDownloadLinks(element, result) {
        const downloadLinks = result.download_links || {};
        
        if (Object.keys(downloadLinks).length === 0) {
            element.innerHTML = '<p>No download links available.</p>';
            return;
        }

        const linksHtml = Object.entries(downloadLinks).map(([name, url]) => {
            const displayName = name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            const icon = name.includes('performance') ? '🎯' : 
                        name.includes('report') ? '📊' : 
                        name.includes('embedding') ? '🧠' : '📄';
            
            return `
                <a href="${this.apiBaseUrl}${url}" class="download-btn" target="_blank">
                    <i class="fas fa-download"></i> ${icon} ${displayName}
                </a>
            `;
        }).join('');

        element.innerHTML = linksHtml;
    }

    displayEnhancedResults(result) {
        const summaryElement = document.getElementById('resultsSummary');
        const insightsElement = document.getElementById('performanceInsights');
        const downloadElement = document.getElementById('downloadSection');
        const resultsElement = document.getElementById('performanceResults');

        if (!resultsElement) return;

        // Show results section
        resultsElement.style.display = 'block';

        // Display enhanced summary
        if (summaryElement) {
            const summary = result.performance_summary || {};
            const clusterProfiles = result.cluster_profiles || [];
            
            summaryElement.innerHTML = `
                <div style="background: #d4edda; color: #155724; padding: 1.5rem; border-radius: 10px; margin-bottom: 2rem; border-left: 4px solid #28a745;">
                    <h3>🎉 AI-Powered Analysis Complete!</h3>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-top: 1rem;">
                        <div><strong>📊 Evaluation ID:</strong> ${result.evaluation_id}</div>
                        <div><strong>👥 Employees Analyzed:</strong> ${result.total_employees.toLocaleString()}</div>
                        <div><strong>🎯 Clusters Identified:</strong> ${result.clusters_identified}</div>
                        <div><strong>🧠 Model Used:</strong> ${result.model_used}</div>
                    </div>
                </div>

                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 2rem;">
                    <div style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); color: white; padding: 1.5rem; border-radius: 15px; text-align: center;">
                        <h4>${summary.high_performers || 0}</h4>
                        <p>High Performer Clusters</p>
                    </div>
                    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 1.5rem; border-radius: 15px; text-align: center;">
                        <h4>${summary.solid_contributors || 0}</h4>
                        <p>Solid Contributor Clusters</p>
                    </div>
                    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; padding: 1.5rem; border-radius: 15px; text-align: center;">
                        <h4>${summary.needs_improvement || 0}</h4>
                        <p>Needs Improvement Clusters</p>
                    </div>
                    <div style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); color: #333; padding: 1.5rem; border-radius: 15px; text-align: center;">
                        <h4>${summary.retention_risk_level || 'Medium'}</h4>
                        <p>Retention Risk Level</p>
                    </div>
                </div>

                ${clusterProfiles.length > 0 ? `
                    <div style="background: #f8f9fa; padding: 2rem; border-radius: 15px; margin-bottom: 2rem;">
                        <h3>🎯 AI-Discovered Employee Archetypes</h3>
                        <p style="color: #666; margin-bottom: 1.5rem;">Realistic cluster sizes based on your actual employee data patterns</p>
                        <div style="display: grid; gap: 1rem;">
                            ${clusterProfiles.slice(0, 8).map(profile => `
                                <div style="background: white; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #667eea;">
                                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                                        <h4 style="color: #667eea; margin: 0;">${profile.archetype}</h4>
                                        <span style="background: #e3f2fd; color: #1976d2; padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.9rem; font-weight: bold;">
                                            ${profile.size} employees (${profile.percentage}%)
                                        </span>
                                    </div>
                                    <p style="color: #666; margin: 0; font-size: 0.9rem;">${profile.description}</p>
                                </div>
                            `).join('')}
                        </div>
                        ${clusterProfiles.length > 8 ? `
                            <p style="text-align: center; color: #666; margin-top: 1rem;">
                                Showing top 8 clusters. Full analysis available in downloadable reports.
                            </p>
                        ` : ''}
                    </div>
                ` : ''}
            `;
        }

        // Display insights
        if (insightsElement) {
            const insights = result.key_insights || [];
            
            if (insights.length > 0) {
                insightsElement.innerHTML = `
                    <div style="background: #fff3cd; padding: 2rem; border-radius: 15px; border-left: 4px solid #ffc107;">
                        <h3>💡 Strategic Business Insights</h3>
                        ${insights.slice(0, 3).map(insight => `
                            <div style="background: white; padding: 1rem; margin: 1rem 0; border-radius: 8px;">
                                <h4 style="color: #856404;">${insight.category} (${insight.priority} Priority)</h4>
                                <p><strong>Recommended Action:</strong> ${insight.action}</p>
                                <p><strong>Expected Business Impact:</strong> ${insight.expected_impact}</p>
                            </div>
                        `).join('')}
                    </div>
                `;
            } else {
                insightsElement.innerHTML = '';
            }
        }

        // Display download links
        if (downloadElement) {
            const downloadLinks = result.download_links || {};
            
            if (Object.keys(downloadLinks).length > 0) {
                downloadElement.innerHTML = `
                    <div style="text-align: center; margin-top: 2rem;">
                        <h4>📥 Download Comprehensive Reports</h4>
                        <p style="color: #666; margin-bottom: 1rem;">Get detailed analysis files for stakeholder review</p>
                        ${Object.entries(downloadLinks).map(([name, url]) => `
                            <a href="${this.apiBaseUrl}${url}" style="display: inline-block; background: #28a745; color: white; padding: 0.75rem 1.5rem; border-radius: 8px; text-decoration: none; margin: 0.5rem; font-weight: 600;" target="_blank">
                                📊 ${name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
                            </a>
                        `).join('')}
                    </div>
                `;
            } else {
                downloadElement.innerHTML = `
                    <div style="text-align: center; color: #666; padding: 1rem;">
                        <p>📊 Analysis results are ready!</p>
                        <p>Download functionality available in the full version.</p>
                    </div>
                `;
            }
        }

        // Scroll to results
        resultsElement.scrollIntoView({ behavior: 'smooth' });
    }

    showError(message) {
        const errorDiv = document.createElement('div');
        errorDiv.className = 'error-message';
        errorDiv.innerHTML = `
            <div style="background: #f8d7da; color: #721c24; padding: 1rem; border-radius: 10px; margin: 1rem 0; border-left: 4px solid #dc3545;">
                <h4>❌ Analysis Failed</h4>
                <p>${message}</p>
                <p>Please check your CSV file format and API service status.</p>
            </div>
        `;
        
        const resultsElement = document.getElementById('performanceResults');
        if (resultsElement) {
            resultsElement.innerHTML = '';
            resultsElement.appendChild(errorDiv);
            resultsElement.style.display = 'block';
        }
    }
}

// Initialize Performance Evaluation Service when dashboard loads
document.addEventListener('DOMContentLoaded', function() {
    // Wait a bit for the main dashboard to initialize
    setTimeout(() => {
        window.performanceService = new PerformanceEvaluationService();
    }, 1000);
});
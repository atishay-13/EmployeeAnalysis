// Ultimate Employee Analytics Dashboard - Charts
class ChartManager {
    constructor() {
        this.charts = {};
        this.colors = {
            primary: '#667eea',
            secondary: '#764ba2',
            success: '#28a745',
            warning: '#ffc107',
            danger: '#dc3545',
            info: '#17a2b8',
            gradients: [
                'rgba(102, 126, 234, 0.8)',
                'rgba(118, 75, 162, 0.8)',
                'rgba(240, 147, 251, 0.8)',
                'rgba(245, 87, 108, 0.8)',
                'rgba(74, 172, 254, 0.8)',
                'rgba(0, 242, 254, 0.8)',
                'rgba(67, 233, 123, 0.8)',
                'rgba(56, 249, 215, 0.8)',
                'rgba(250, 112, 154, 0.8)',
                'rgba(254, 225, 64, 0.8)'
            ]
        };
    }

    createDepartmentChart(data) {
        const ctx = document.getElementById('departmentChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.department) {
            this.charts.department.destroy();
        }

        // Count employees by department
        const deptCounts = {};
        data.forEach(emp => {
            const dept = emp.department || 'Unknown';
            deptCounts[dept] = (deptCounts[dept] || 0) + 1;
        });

        const labels = Object.keys(deptCounts);
        const values = Object.values(deptCounts);

        this.charts.department = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: this.colors.gradients.slice(0, labels.length),
                    borderWidth: 2,
                    borderColor: '#fff'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            padding: 20,
                            usePointStyle: true
                        }
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = ((context.parsed / total) * 100).toFixed(1);
                                return `${context.label}: ${context.parsed} (${percentage}%)`;
                            }
                        }
                    }
                }
            }
        });
    }

    createClusterChart(data) {
        const ctx = document.getElementById('clusterChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.cluster) {
            this.charts.cluster.destroy();
        }

        // Count employees by cluster
        const clusterCounts = {};
        data.forEach(emp => {
            const cluster = emp.cluster_id !== undefined ? emp.cluster_id : 'Unknown';
            clusterCounts[cluster] = (clusterCounts[cluster] || 0) + 1;
        });

        const labels = Object.keys(clusterCounts).sort((a, b) => a - b).map(c => `Cluster ${c}`);
        const values = labels.map(label => {
            const clusterId = label.split(' ')[1];
            return clusterCounts[clusterId] || 0;
        });

        this.charts.cluster = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Employee Count',
                    data: values,
                    backgroundColor: this.colors.gradients.slice(0, labels.length),
                    borderColor: this.colors.primary,
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = ((context.parsed.y / total) * 100).toFixed(1);
                                return `${context.parsed.y} employees (${percentage}%)`;
                            }
                        }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    createPerformanceSalaryPlot(data) {
        const container = document.getElementById('performanceSalaryPlot');
        if (!container) return;

        // Prepare data for Plotly
        const traces = {};
        
        data.forEach(emp => {
            const cluster = emp.cluster_id !== undefined ? emp.cluster_id : 0;
            if (!traces[cluster]) {
                traces[cluster] = {
                    x: [],
                    y: [],
                    text: [],
                    mode: 'markers',
                    type: 'scatter',
                    name: `Cluster ${cluster}`,
                    marker: {
                        size: 8,
                        opacity: 0.7,
                        color: this.colors.gradients[cluster % this.colors.gradients.length]
                    }
                };
            }
            
            traces[cluster].x.push(emp.performance_score || 0);
            traces[cluster].y.push(emp.salary || 0);
            traces[cluster].text.push(`Employee ${emp.employee_id}<br>Dept: ${emp.department || 'Unknown'}<br>Age: ${emp.age || 'N/A'}`);
        });

        const plotData = Object.values(traces);

        const layout = {
            title: '',
            xaxis: {
                title: 'Performance Score',
                gridcolor: 'rgba(0,0,0,0.1)'
            },
            yaxis: {
                title: 'Salary (₹)',
                gridcolor: 'rgba(0,0,0,0.1)'
            },
            plot_bgcolor: 'rgba(0,0,0,0)',
            paper_bgcolor: 'rgba(0,0,0,0)',
            font: {
                family: 'Segoe UI, Tahoma, Geneva, Verdana, sans-serif'
            },
            margin: {
                l: 60,
                r: 20,
                t: 20,
                b: 60
            },
            showlegend: true,
            legend: {
                orientation: 'h',
                y: -0.2
            }
        };

        const config = {
            responsive: true,
            displayModeBar: false
        };

        Plotly.newPlot(container, plotData, layout, config);
    }

    createOutcomesChart(data) {
        const ctx = document.getElementById('outcomesChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.outcomes) {
            this.charts.outcomes.destroy();
        }

        // Count outcomes
        const promotions = data.filter(emp => emp.promotion === 1).length;
        const bonuses = data.filter(emp => emp.bonus === 1).length;
        const demotions = data.filter(emp => emp.demotion === 1).length;

        this.charts.outcomes = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: ['Promotions', 'Bonuses', 'Demotions'],
                datasets: [{
                    label: 'Count',
                    data: [promotions, bonuses, demotions],
                    backgroundColor: [
                        'rgba(40, 167, 69, 0.8)',
                        'rgba(0, 123, 255, 0.8)',
                        'rgba(220, 53, 69, 0.8)'
                    ],
                    borderColor: [
                        '#28a745',
                        '#007bff',
                        '#dc3545'
                    ],
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    createPerformanceByClusterChart(data) {
        const ctx = document.getElementById('performanceByClusterChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.performanceByCluster) {
            this.charts.performanceByCluster.destroy();
        }

        // Calculate average performance by cluster
        const clusterPerf = {};
        data.forEach(emp => {
            const cluster = emp.cluster_id !== undefined ? emp.cluster_id : 0;
            if (!clusterPerf[cluster]) {
                clusterPerf[cluster] = { sum: 0, count: 0 };
            }
            clusterPerf[cluster].sum += emp.performance_score || 0;
            clusterPerf[cluster].count += 1;
        });

        const labels = Object.keys(clusterPerf).sort((a, b) => a - b).map(c => `Cluster ${c}`);
        const values = labels.map(label => {
            const clusterId = label.split(' ')[1];
            const perf = clusterPerf[clusterId];
            return perf ? (perf.sum / perf.count) : 0;
        });

        this.charts.performanceByCluster = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Average Performance',
                    data: values,
                    backgroundColor: this.colors.gradients.slice(0, labels.length),
                    borderColor: this.colors.primary,
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 5,
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    createSalaryByClusterChart(data) {
        const ctx = document.getElementById('salaryByClusterChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.salaryByCluster) {
            this.charts.salaryByCluster.destroy();
        }

        // Calculate average salary by cluster
        const clusterSalary = {};
        data.forEach(emp => {
            const cluster = emp.cluster_id !== undefined ? emp.cluster_id : 0;
            if (!clusterSalary[cluster]) {
                clusterSalary[cluster] = { sum: 0, count: 0 };
            }
            clusterSalary[cluster].sum += emp.salary || 0;
            clusterSalary[cluster].count += 1;
        });

        const labels = Object.keys(clusterSalary).sort((a, b) => a - b).map(c => `Cluster ${c}`);
        const values = labels.map(label => {
            const clusterId = label.split(' ')[1];
            const salary = clusterSalary[clusterId];
            return salary ? (salary.sum / salary.count) : 0;
        });

        this.charts.salaryByCluster = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Average Salary (₹)',
                    data: values,
                    backgroundColor: this.colors.gradients.slice(0, labels.length),
                    borderColor: this.colors.secondary,
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                return `₹${context.parsed.y.toLocaleString()}`;
                            }
                        }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        },
                        ticks: {
                            callback: function(value) {
                                return '₹' + (value / 1000) + 'K';
                            }
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    createOutcomeRatesChart(data) {
        const ctx = document.getElementById('outcomeRatesChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.outcomeRates) {
            this.charts.outcomeRates.destroy();
        }

        // Calculate outcome rates by cluster
        const clusterOutcomes = {};
        data.forEach(emp => {
            const cluster = emp.cluster_id !== undefined ? emp.cluster_id : 0;
            if (!clusterOutcomes[cluster]) {
                clusterOutcomes[cluster] = { 
                    total: 0, 
                    promotions: 0, 
                    bonuses: 0, 
                    demotions: 0 
                };
            }
            clusterOutcomes[cluster].total += 1;
            clusterOutcomes[cluster].promotions += emp.promotion || 0;
            clusterOutcomes[cluster].bonuses += emp.bonus || 0;
            clusterOutcomes[cluster].demotions += emp.demotion || 0;
        });

        const labels = Object.keys(clusterOutcomes).sort((a, b) => a - b).map(c => `Cluster ${c}`);
        
        const promotionRates = labels.map(label => {
            const clusterId = label.split(' ')[1];
            const outcomes = clusterOutcomes[clusterId];
            return outcomes ? (outcomes.promotions / outcomes.total * 100) : 0;
        });

        const bonusRates = labels.map(label => {
            const clusterId = label.split(' ')[1];
            const outcomes = clusterOutcomes[clusterId];
            return outcomes ? (outcomes.bonuses / outcomes.total * 100) : 0;
        });

        const demotionRates = labels.map(label => {
            const clusterId = label.split(' ')[1];
            const outcomes = clusterOutcomes[clusterId];
            return outcomes ? (outcomes.demotions / outcomes.total * 100) : 0;
        });

        this.charts.outcomeRates = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Promotion Rate (%)',
                        data: promotionRates,
                        backgroundColor: 'rgba(40, 167, 69, 0.8)',
                        borderColor: '#28a745',
                        borderWidth: 1
                    },
                    {
                        label: 'Bonus Rate (%)',
                        data: bonusRates,
                        backgroundColor: 'rgba(0, 123, 255, 0.8)',
                        borderColor: '#007bff',
                        borderWidth: 1
                    },
                    {
                        label: 'Demotion Rate (%)',
                        data: demotionRates,
                        backgroundColor: 'rgba(220, 53, 69, 0.8)',
                        borderColor: '#dc3545',
                        borderWidth: 1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top'
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        },
                        ticks: {
                            callback: function(value) {
                                return value + '%';
                            }
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    createEmbeddingPlot(data, embeddingCols) {
        const container = document.getElementById('embeddingPlot');
        if (!container || embeddingCols.length < 2) return;

        // Use first two embedding dimensions
        const traces = {};
        
        data.forEach(emp => {
            const cluster = emp.cluster_id !== undefined ? emp.cluster_id : 0;
            if (!traces[cluster]) {
                traces[cluster] = {
                    x: [],
                    y: [],
                    text: [],
                    mode: 'markers',
                    type: 'scatter',
                    name: `Cluster ${cluster}`,
                    marker: {
                        size: 6,
                        opacity: 0.7,
                        color: this.colors.gradients[cluster % this.colors.gradients.length]
                    }
                };
            }
            
            traces[cluster].x.push(emp[embeddingCols[0]] || 0);
            traces[cluster].y.push(emp[embeddingCols[1]] || 0);
            traces[cluster].text.push(`Employee ${emp.employee_id}<br>Cluster: ${cluster}<br>Dept: ${emp.department || 'Unknown'}`);
        });

        const plotData = Object.values(traces);

        const layout = {
            title: '',
            xaxis: {
                title: 'Embedding Dimension 1',
                gridcolor: 'rgba(0,0,0,0.1)'
            },
            yaxis: {
                title: 'Embedding Dimension 2',
                gridcolor: 'rgba(0,0,0,0.1)'
            },
            plot_bgcolor: 'rgba(0,0,0,0)',
            paper_bgcolor: 'rgba(0,0,0,0)',
            font: {
                family: 'Segoe UI, Tahoma, Geneva, Verdana, sans-serif'
            },
            margin: {
                l: 60,
                r: 20,
                t: 20,
                b: 60
            },
            showlegend: true,
            legend: {
                orientation: 'h',
                y: -0.2
            }
        };

        const config = {
            responsive: true,
            displayModeBar: false
        };

        Plotly.newPlot(container, plotData, layout, config);
    }

    createEmbeddingVarianceChart(data, embeddingCols) {
        const ctx = document.getElementById('embeddingVarianceChart');
        if (!ctx || embeddingCols.length === 0) return;

        // Destroy existing chart
        if (this.charts.embeddingVariance) {
            this.charts.embeddingVariance.destroy();
        }

        // Calculate variance for each embedding dimension
        const variances = embeddingCols.slice(0, 20).map(col => {
            const values = data.map(emp => emp[col] || 0);
            const mean = values.reduce((a, b) => a + b, 0) / values.length;
            const variance = values.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / values.length;
            return variance;
        });

        const labels = embeddingCols.slice(0, 20).map((_, i) => `Dim ${i + 1}`);

        this.charts.embeddingVariance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Variance',
                    data: variances,
                    backgroundColor: this.colors.gradients[0],
                    borderColor: this.colors.primary,
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    createEvolutionChart() {
        const ctx = document.getElementById('evolutionChart');
        if (!ctx) return;

        // Destroy existing chart
        if (this.charts.evolution) {
            this.charts.evolution.destroy();
        }

        const evolutionData = {
            labels: ['Basic VaDE', 'Advanced VaDE', 'Ultra-Advanced VaDE', 'Ultimate VaDE'],
            datasets: [
                {
                    label: 'Attributes',
                    data: [18, 46, 79, 85],
                    backgroundColor: 'rgba(102, 126, 234, 0.8)',
                    borderColor: '#667eea',
                    borderWidth: 2,
                    yAxisID: 'y'
                },
                {
                    label: 'Clusters',
                    data: [9, 15, 15, 19],
                    backgroundColor: 'rgba(118, 75, 162, 0.8)',
                    borderColor: '#764ba2',
                    borderWidth: 2,
                    yAxisID: 'y1'
                }
            ]
        };

        this.charts.evolution = new Chart(ctx, {
            type: 'bar',
            data: evolutionData,
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top'
                    }
                },
                scales: {
                    y: {
                        type: 'linear',
                        display: true,
                        position: 'left',
                        title: {
                            display: true,
                            text: 'Number of Attributes'
                        },
                        grid: {
                            color: 'rgba(0,0,0,0.1)'
                        }
                    },
                    y1: {
                        type: 'linear',
                        display: true,
                        position: 'right',
                        title: {
                            display: true,
                            text: 'Number of Clusters'
                        },
                        grid: {
                            drawOnChartArea: false
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    destroyAllCharts() {
        Object.values(this.charts).forEach(chart => {
            if (chart && typeof chart.destroy === 'function') {
                chart.destroy();
            }
        });
        this.charts = {};
    }
}

// Export for use in other files
window.ChartManager = ChartManager;
// Uber Trip Demand Prediction Dashboard - Frontend JavaScript

const API_BASE = 'http://localhost:5000/api';

// Chart instances
let dailyTrendsChart = null;
let weekdayChart = null;
let baseChart = null;
let tripsVehiclesChart = null;

// Initialize dashboard
document.addEventListener('DOMContentLoaded', () => {
    initializeTheme();
    setDefaultDate();
    setupPredictionForm();
    setupSampleDataLoader();
    
    // Load data with retry mechanism
    loadBases();
    loadTrends();
    
    // Retry loading bases after a short delay if initial load fails
    setTimeout(() => {
        const select = document.getElementById('baseNumber');
        if (select.options.length <= 1 && select.options[0].textContent.includes('Loading')) {
            console.log('Retrying to load bases...');
            loadBases();
        }
    }, 2000);
});

// Theme Toggle
function initializeTheme() {
    const theme = localStorage.getItem('theme') || 'light';
    document.documentElement.setAttribute('data-theme', theme);
    updateThemeButton();
}

function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', newTheme);
    localStorage.setItem('theme', newTheme);
    updateThemeButton();
}

function updateThemeButton() {
    const theme = document.documentElement.getAttribute('data-theme');
    const button = document.getElementById('themeToggle');
    button.textContent = theme === 'dark' ? '☀️ Light Mode' : '🌙 Dark Mode';
}

document.getElementById('themeToggle').addEventListener('click', toggleTheme);

// Set default date to today
function setDefaultDate() {
    const today = new Date().toISOString().split('T')[0];
    document.getElementById('dateInput').value = today;
}

// Load available base numbers
async function loadBases() {
    const select = document.getElementById('baseNumber');
    
    try {
        const response = await fetch(`${API_BASE}/bases`);
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        if (data.success && data.bases && data.bases.length > 0) {
            select.innerHTML = '<option value="">Select a base...</option>';
            data.bases.forEach(base => {
                const option = document.createElement('option');
                option.value = base;
                option.textContent = base;
                select.appendChild(option);
            });
            console.log(`✅ Loaded ${data.bases.length} bases`);
        } else {
            // Show error message in dropdown
            const errorMsg = data.error || 'No bases available';
            select.innerHTML = `<option value="">Error: ${errorMsg}</option>`;
            console.error('Failed to load bases:', data);
        }
    } catch (error) {
        console.error('Error loading bases:', error);
        let errorMsg = 'Error loading bases';
        if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
            errorMsg = 'Cannot connect to server. Ensure backend is running.';
        }
        select.innerHTML = `<option value="">${errorMsg}</option>`;
    }
}

// Update prediction insights
function updateInsights(predictionData) {
    const demandPattern = document.getElementById('demandPattern');
    const vehicleUtilization = document.getElementById('vehicleUtilization');
    const trendAnalysis = document.getElementById('trendAnalysis');
    
    if (!predictionData || !predictionData.inputs) return;
    
    const { base_number, active_vehicles, weekday, date } = predictionData.inputs;
    const prediction = predictionData.prediction;
    
    // Demand Pattern Analysis
    const isWeekend = ['Saturday', 'Sunday'].includes(weekday);
    let pattern = '';
    if (isWeekend) {
        pattern = 'Weekend demand typically shows different patterns. ';
    } else {
        pattern = 'Weekday demand follows regular business patterns. ';
    }
    
    if (prediction > 1000) {
        pattern += 'High demand expected.';
    } else if (prediction > 500) {
        pattern += 'Moderate demand expected.';
    } else {
        pattern += 'Lower demand expected.';
    }
    demandPattern.textContent = pattern;
    
    // Vehicle Utilization
    const tripsPerVehicle = active_vehicles > 0 ? (prediction / active_vehicles).toFixed(2) : 0;
    vehicleUtilization.textContent = `${tripsPerVehicle} trips per vehicle (estimated)`;
    
    // Trend Analysis
    const dateObj = new Date(date);
    const month = dateObj.toLocaleString('default', { month: 'long' });
    trendAnalysis.textContent = `${weekday} in ${month} - Historical patterns suggest ${isWeekend ? 'variable' : 'consistent'} demand`;
}

// Load and display trends
async function loadTrends() {
    try {
        const response = await fetch(`${API_BASE}/trends`);
        const data = await response.json();
        
        if (data.success) {
            createDailyTrendsChart(data.daily_trends);
            createWeekdayChart(data.weekday_trends);
            createBaseChart(data.base_trends);
            createTripsVehiclesChart(data.time_series);
        }
    } catch (error) {
        console.error('Error loading trends:', error);
    }
}

// Create daily trends chart
function createDailyTrendsChart(data) {
    const ctx = document.getElementById('dailyTrendsChart').getContext('2d');
    
    if (dailyTrendsChart) {
        dailyTrendsChart.destroy();
    }
    
    const dates = data.map(d => d.date);
    const trips = data.map(d => d.trips);
    
    dailyTrendsChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [{
                label: 'Daily Trips',
                data: trips,
                borderColor: 'rgb(99, 102, 241)',
                backgroundColor: 'rgba(99, 102, 241, 0.1)',
                borderWidth: 2,
                fill: true,
                tension: 0.4,
                pointRadius: 2,
                pointHoverRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                x: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        maxRotation: 45,
                        minRotation: 45
                    }
                }
            },
            animation: {
                duration: 1000
            }
        }
    });
}

// Create weekday chart
function createWeekdayChart(data) {
    const ctx = document.getElementById('weekdayChart').getContext('2d');
    
    // Order weekdays
    const weekdayOrder = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    const orderedData = weekdayOrder.map(day => {
        const found = data.find(d => d.weekday === day);
        return found ? found.trips : 0;
    });
    
    if (weekdayChart) {
        weekdayChart.destroy();
    }
    
    weekdayChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: weekdayOrder,
            datasets: [{
                label: 'Average Trips',
                data: orderedData,
                backgroundColor: 'rgba(139, 92, 246, 0.8)',
                borderColor: 'rgb(139, 92, 246)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            },
            animation: {
                duration: 1000
            }
        }
    });
}

// Create base comparison chart
function createBaseChart(data) {
    const ctx = document.getElementById('baseChart').getContext('2d');
    
    if (baseChart) {
        baseChart.destroy();
    }
    
    const bases = data.map(d => d.dispatching_base_number);
    const trips = data.map(d => d.trips);
    
    baseChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: bases,
            datasets: [{
                label: 'Total Trips',
                data: trips,
                backgroundColor: 'rgba(16, 185, 129, 0.8)',
                borderColor: 'rgb(16, 185, 129)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            },
            animation: {
                duration: 1000
            }
        }
    });
}

// Create trips vs vehicles chart
function createTripsVehiclesChart(data) {
    const ctx = document.getElementById('tripsVehiclesChart').getContext('2d');
    
    if (tripsVehiclesChart) {
        tripsVehiclesChart.destroy();
    }
    
    // Sample data for better visualization (use every nth point)
    const sampleSize = Math.min(50, data.length);
    const step = Math.floor(data.length / sampleSize);
    const sampledData = data.filter((_, i) => i % step === 0);
    
    const dates = sampledData.map(d => d.date);
    const trips = sampledData.map(d => d.trips);
    const vehicles = sampledData.map(d => d.active_vehicles);
    
    tripsVehiclesChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [
                {
                    label: 'Trips',
                    data: trips,
                    borderColor: 'rgb(99, 102, 241)',
                    backgroundColor: 'rgba(99, 102, 241, 0.1)',
                    borderWidth: 2,
                    yAxisID: 'y',
                    tension: 0.4
                },
                {
                    label: 'Active Vehicles',
                    data: vehicles,
                    borderColor: 'rgb(245, 158, 11)',
                    backgroundColor: 'rgba(245, 158, 11, 0.1)',
                    borderWidth: 2,
                    yAxisID: 'y1',
                    tension: 0.4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            interaction: {
                mode: 'index',
                intersect: false
            },
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                }
            },
            scales: {
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    beginAtZero: true,
                    grid: {
                        drawOnChartArea: false
                    }
                },
                x: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        maxRotation: 45,
                        minRotation: 45
                    }
                }
            },
            animation: {
                duration: 1000
            }
        }
    });
}

// Setup prediction form
function setupPredictionForm() {
    const form = document.getElementById('predictionForm');
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const baseNumber = document.getElementById('baseNumber').value;
        const activeVehicles = document.getElementById('activeVehicles').value;
        const date = document.getElementById('dateInput').value;
        
        if (!baseNumber || !activeVehicles || !date) {
            alert('Please fill in all fields');
            return;
        }
        
        try {
            const response = await fetch(`${API_BASE}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    base_number: baseNumber,
                    active_vehicles: parseInt(activeVehicles),
                    date: date
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                // Add actual trips if available from sample data
                if (window.currentSampleActualTrips !== undefined) {
                    data.actual_trips = window.currentSampleActualTrips;
                }
                displayPrediction(data);
                updateInsights(data);
            } else {
                alert('Prediction failed: ' + data.error);
            }
        } catch (error) {
            console.error('Error making prediction:', error);
            alert('Error making prediction. Please ensure the backend is running.');
        }
    });
}

// Display prediction result
function displayPrediction(data) {
    const resultDiv = document.getElementById('predictionResult');
    const valueDiv = document.getElementById('predictedValue');
    const confidenceDiv = document.getElementById('confidenceValue');
    const actualTripsDiv = document.getElementById('actualTripsInfo');
    
    valueDiv.textContent = Math.round(data.prediction);
    confidenceDiv.textContent = data.confidence.toFixed(1);
    
    // Show actual trips if available (from sample data)
    if (data.actual_trips !== undefined) {
        const actualTrips = data.actual_trips;
        const error = Math.abs(data.prediction - actualTrips);
        const errorPercent = ((error / actualTrips) * 100).toFixed(1);
        actualTripsDiv.innerHTML = `
            <strong>Actual Trips:</strong> ${actualTrips}<br>
            <strong>Error:</strong> ${error.toFixed(2)} (${errorPercent}%)
        `;
        actualTripsDiv.classList.remove('hidden');
    } else {
        actualTripsDiv.classList.add('hidden');
    }
    
    resultDiv.classList.remove('hidden');
    
    // Scroll to result
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Setup sample data loader
function setupSampleDataLoader() {
    const loadSampleBtn = document.getElementById('loadSampleBtn');
    const sampleInfoDiv = document.getElementById('sampleDataInfo');
    
    loadSampleBtn.addEventListener('click', async () => {
        try {
            loadSampleBtn.disabled = true;
            loadSampleBtn.textContent = 'Loading...';
            sampleInfoDiv.classList.add('hidden'); // Hide previous messages
            
            const response = await fetch(`${API_BASE}/sample-data`);
            
            // Check if response is OK
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const data = await response.json();
            
            if (data.success && data.samples && data.samples.length > 0) {
                // Pick a random sample
                const randomSample = data.samples[Math.floor(Math.random() * data.samples.length)];
                
                // Populate form
                document.getElementById('baseNumber').value = randomSample.base_number;
                document.getElementById('activeVehicles').value = randomSample.active_vehicles;
                document.getElementById('dateInput').value = randomSample.date;
                
                // Show sample info
                let infoHtml = `<strong>Sample Data Loaded:</strong><br>`;
                infoHtml += `Base: ${randomSample.base_number} | `;
                infoHtml += `Vehicles: ${randomSample.active_vehicles} | `;
                infoHtml += `Date: ${randomSample.date}`;
                if (randomSample.weekday) {
                    infoHtml += ` (${randomSample.weekday})`;
                }
                infoHtml += `<br>`;
                if (randomSample.actual_trips !== null && randomSample.actual_trips !== undefined) {
                    infoHtml += `<em>Actual trips in data: ${randomSample.actual_trips}</em>`;
                } else if (data.note) {
                    infoHtml += `<em style="color: var(--accent-warning);">${data.note}</em>`;
                }
                sampleInfoDiv.innerHTML = infoHtml;
                sampleInfoDiv.classList.remove('hidden');
                
                // Store actual trips for comparison
                window.currentSampleActualTrips = randomSample.actual_trips;
            } else {
                // Show detailed error message
                let errorMsg = 'Failed to load sample data';
                if (data.error) {
                    errorMsg += `: ${data.error}`;
                }
                if (data.hint) {
                    errorMsg += `<br><small>${data.hint}</small>`;
                }
                sampleInfoDiv.innerHTML = `<span style="color: var(--accent-danger);">${errorMsg}</span>`;
                sampleInfoDiv.classList.remove('hidden');
                console.error('Sample data error:', data);
            }
        } catch (error) {
            console.error('Error loading sample data:', error);
            let errorMsg = `Error loading sample data: ${error.message}`;
            if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
                errorMsg = 'Cannot connect to server. Please ensure the backend is running on http://localhost:5000';
            }
            sampleInfoDiv.innerHTML = `<span style="color: var(--accent-danger);">${errorMsg}</span>`;
            sampleInfoDiv.classList.remove('hidden');
        } finally {
            loadSampleBtn.disabled = false;
            loadSampleBtn.textContent = '📋 Load Sample Test Data';
        }
    });
}


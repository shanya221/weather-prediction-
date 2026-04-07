// Populate states and seasons on load
window.onload = function () {

    const stateSelect = document.getElementById("state");
    const seasonSelect = document.getElementById("season");

    // Populate states (show full name but keep code as value)
    for (let stateCode in locationData) {
        let option = document.createElement("option");

        option.value = stateCode;  // Important: keep original code
        option.text = stateFullNames[stateCode] || stateCode;

        stateSelect.appendChild(option);
    }

    // Populate seasons dynamically
    seasonSelect.innerHTML = "<option value=''>Select Season</option>";
    seasons.forEach(season => {
        let option = document.createElement("option");
        option.value = season;
        option.text = season;
        seasonSelect.appendChild(option);
    });
};

function updateDistricts() {
    const state = document.getElementById("state").value;
    const districtSelect = document.getElementById("district");
    const stationSelect = document.getElementById("station_name");

    districtSelect.innerHTML = "<option value=''>Select District</option>";
    stationSelect.innerHTML = "<option value=''>Select Station</option>";

    if (state in locationData) {
        for (let district in locationData[state]) {
            let option = document.createElement("option");
            option.value = district;
            option.text = district;
            districtSelect.appendChild(option);
        }
    }
}

function updateStations() {
    const state = document.getElementById("state").value;
    const district = document.getElementById("district").value;
    const stationSelect = document.getElementById("station_name");

    stationSelect.innerHTML = "<option value=''>Select Station</option>";

    if (state in locationData && district in locationData[state]) {
        locationData[state][district].forEach(station => {
            let option = document.createElement("option");
            option.value = station;
            option.text = station;
            stationSelect.appendChild(option);
        });
    }
}
function predictWeather() {

    const data = {
        station_name: document.getElementById("station_name").value,
        state: document.getElementById("state").value,
        district: document.getElementById("district").value,
        season: document.getElementById("season").value,
        month: document.getElementById("month").value,

        min_temp: parseFloat(document.getElementById("min_temp").value),
        max_temp: parseFloat(document.getElementById("max_temp").value),
        wind_speed: parseFloat(document.getElementById("wind_speed").value),
        air_pressure: parseFloat(document.getElementById("air_pressure").value),
        elevation: parseFloat(document.getElementById("elevation").value),
        latitude: parseFloat(document.getElementById("latitude").value),
        longitude: parseFloat(document.getElementById("longitude").value),

        rain_lag1: parseFloat(document.getElementById("rain_lag1").value),
        rain_lag3: parseFloat(document.getElementById("rain_lag3").value),
        rain_lag5: parseFloat(document.getElementById("rain_lag5").value),

        temp_lag1: parseFloat(document.getElementById("temp_lag1").value),
        temp_lag3: parseFloat(document.getElementById("temp_lag3").value),
        temp_lag5: parseFloat(document.getElementById("temp_lag5").value),

        rain_3day_avg: parseFloat(document.getElementById("rain_3day_avg").value),
        rain_7day_avg: parseFloat(document.getElementById("rain_7day_avg").value),

        temp_3day_avg: parseFloat(document.getElementById("temp_3day_avg").value),
        temp_7day_avg: parseFloat(document.getElementById("temp_7day_avg").value)
    };

fetch("/predict", {
    method: "POST",
    headers: {
        "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
})
.then(response => response.json())
.then(result => {

    const resultBox = document.getElementById("result");
    resultBox.style.display = "block";

    resultBox.innerHTML = `
        <h2>🌤 Prediction Result</h2>
        <div class="result-grid">
            <div class="result-item rain">
                🌧 <span>${result.predicted_rainfall} mm</span>
                <p>Predicted Rainfall</p>
            </div>

            <div class="result-item temp">
                🌡 <span>${result.predicted_temperature} °C</span>
                <p>Predicted Temperature</p>
            </div>

            <div class="result-item status">
                ☔ <span>${result.will_it_rain}</span>
                <p>Will It Rain?</p>
            </div>
        </div>
    `;
  })
     .catch(error => {
    console.error("Error:", error);
  });
}

(function () {
  "use strict";

  const data = window.dashboardData;
  if (!data || typeof Chart === "undefined") {
    return;
  }

  Chart.defaults.font.family = "Inter, system-ui, sans-serif";
  Chart.defaults.color = "#475569";

  const palette = {
    blue: "#2563eb",
    cyan: "#0891b2",
    green: "#16a34a",
    yellow: "#d97706",
    red: "#dc2626",
    slate: "#64748b",
    grid: "#e2e8f0",
  };

  const baseOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        labels: {
          boxWidth: 12,
          usePointStyle: true,
        },
      },
    },
    scales: {
      y: {
        beginAtZero: true,
        max: 100,
        grid: { color: palette.grid },
        ticks: { callback: (value) => `${value}%` },
      },
      x: {
        grid: { display: false },
      },
    },
  };

  function chartById(id, config) {
    const element = document.getElementById(id);
    if (element) {
      return new Chart(element, config);
    }
    return null;
  }

  chartById("routeChart", {
    type: "bar",
    data: {
      labels: data.occupancyByRoute.map((item) => item.route),
      datasets: [{
        label: "Occupancy",
        data: data.occupancyByRoute.map((item) => item.occupancy),
        backgroundColor: palette.blue,
        borderRadius: 6,
      }],
    },
    options: baseOptions,
  });

  chartById("dayChart", {
    type: "line",
    data: {
      labels: data.occupancyByDay.map((item) => item.day),
      datasets: [{
        label: "Average Occupancy",
        data: data.occupancyByDay.map((item) => item.occupancy),
        borderColor: palette.cyan,
        backgroundColor: "rgba(8, 145, 178, 0.12)",
        tension: 0.35,
        fill: true,
        pointRadius: 4,
      }],
    },
    options: baseOptions,
  });

  chartById("peakChart", {
    type: "doughnut",
    data: {
      labels: Object.keys(data.peakComparison),
      datasets: [{
        data: Object.values(data.peakComparison),
        backgroundColor: [palette.red, palette.green],
        borderColor: "#ffffff",
        borderWidth: 4,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });

  chartById("trendChart", {
    type: "line",
    data: {
      labels: data.trend.map((item) => item.time),
      datasets: [{
        label: "Trend",
        data: data.trend.map((item) => item.occupancy),
        borderColor: palette.blue,
        backgroundColor: "rgba(37, 99, 235, 0.1)",
        tension: 0.32,
        fill: true,
      }],
    },
    options: baseOptions,
  });

  chartById("crowdedChart", {
    type: "bar",
    data: {
      labels: data.mostCrowded.map((item) => item.route),
      datasets: [{
        label: "Occupancy",
        data: data.mostCrowded.map((item) => item.occupancy),
        backgroundColor: palette.red,
        borderRadius: 6,
      }],
    },
    options: { ...baseOptions, indexAxis: "y" },
  });

  chartById("leastChart", {
    type: "bar",
    data: {
      labels: data.leastCrowded.map((item) => item.route),
      datasets: [{
        label: "Occupancy",
        data: data.leastCrowded.map((item) => item.occupancy),
        backgroundColor: palette.green,
        borderRadius: 6,
      }],
    },
    options: { ...baseOptions, indexAxis: "y" },
  });

  chartById("modelChart", {
    type: "bar",
    data: {
      labels: data.modelPerformance.map((item) => item.model),
      datasets: [
        {
          label: "MAE",
          data: data.modelPerformance.map((item) => item.mae),
          backgroundColor: palette.blue,
          borderRadius: 6,
        },
        {
          label: "RMSE",
          data: data.modelPerformance.map((item) => item.rmse),
          backgroundColor: palette.yellow,
          borderRadius: 6,
        },
        {
          label: "R2 Score",
          data: data.modelPerformance.map((item) => item.r2),
          backgroundColor: palette.green,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, grid: { color: palette.grid } },
        x: { grid: { display: false } },
      },
    },
  });
})();

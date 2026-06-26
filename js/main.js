(function () {
  "use strict";

  const forms = document.querySelectorAll(".needs-validation");
  Array.from(forms).forEach((form) => {
    form.addEventListener("submit", (event) => {
      if (!form.checkValidity()) {
        event.preventDefault();
        event.stopPropagation();
      }
      form.classList.add("was-validated");
    });
  });

  const routeSelect = document.getElementById("route");
  const sourceSelect = document.getElementById("source");
  const destinationSelect = document.getElementById("destination");
  const routes = window.routeOptions || [];

  function syncRouteFields() {
    if (!routeSelect || !sourceSelect || !destinationSelect) {
      return;
    }
    const selected = routes.find((route) => route.route_id === routeSelect.value);
    if (!selected) {
      return;
    }
    sourceSelect.value = selected.source;
    destinationSelect.value = selected.destination;
  }

  if (routeSelect) {
    routeSelect.addEventListener("change", syncRouteFields);
    syncRouteFields();
  }

  const tables = document.querySelectorAll(".sortable-table");
  tables.forEach((table) => {
    table.querySelectorAll("th").forEach((header, index) => {
      header.addEventListener("click", () => {
        const tbody = table.querySelector("tbody");
        const rows = Array.from(tbody.querySelectorAll("tr"));
        const ascending = header.dataset.direction !== "asc";
        rows.sort((a, b) => {
          const aCell = a.children[index];
          const bCell = b.children[index];
          const aValue = aCell ? (aCell.dataset.sort || aCell.textContent.trim()) : "";
          const bValue = bCell ? (bCell.dataset.sort || bCell.textContent.trim()) : "";
          const aNumber = Number.parseFloat(aValue);
          const bNumber = Number.parseFloat(bValue);
          if (!Number.isNaN(aNumber) && !Number.isNaN(bNumber)) {
            return ascending ? aNumber - bNumber : bNumber - aNumber;
          }
          return ascending ? aValue.localeCompare(bValue) : bValue.localeCompare(aValue);
        });
        header.dataset.direction = ascending ? "asc" : "desc";
        rows.forEach((row) => tbody.appendChild(row));
      });
    });
  });
})();

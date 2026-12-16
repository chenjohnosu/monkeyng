// Open WebUI loads this file on every page. The banner's link to the report page holds a fixed
// address; point it at the host this user came in on, so it works from any computer.
function useThisHost(event) {
  const link = event.target instanceof Element ? event.target.closest("a") : null;
  if (link && link.port === "3100" && link.hash === "#reports") {
    link.protocol = location.protocol;
    link.hostname = location.hostname;
  }
}
for (const type of ["pointerover", "focusin", "click"]) {
  document.addEventListener(type, useThisHost, true);
}

// Put finished reports in this user's Notes, and delete the reports whose note they deleted. The
// browser sends the Open WebUI login along; the answer is not needed.
function syncNotes() {
  if (document.hidden || !localStorage.getItem("token")) return;
  fetch(location.protocol + "//" + location.hostname + ":3100/api/notes", {
    mode: "no-cors",
    credentials: "include",
  }).catch(() => {});
}
syncNotes();
setInterval(syncNotes, 60000);

// Open WebUI lets people reorder New Chat, Search, Notes and Workspace by dragging, so a click that
// moves a few pixels counts as a drag and opens nothing. Keep those buttons click-only.
document.addEventListener("dragstart", (event) => {
  if (event.target instanceof Element && event.target.closest("#pinned-menu-items-list")) {
    event.preventDefault();
    event.stopImmediatePropagation();
  }
}, true);

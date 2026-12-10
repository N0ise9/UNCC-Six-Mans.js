(() => {
  const guides = document.querySelector(".platform-guides");
  const choices = [...guides.querySelectorAll(".guide-links a")];

  function show(choice) {
    for (const link of choices) {
      const current = link === choice;
      document.getElementById(link.hash.slice(1)).hidden = !current;
      if (current) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }

  function syncLocation() {
    show(choices.find(link => link.hash === location.hash) || choices[0]);
  }

  document.addEventListener("click", event => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest("a");
    const choice = link && choices.find(item => item.hash === link.getAttribute("href"));
    if (!choice) return;

    // Reveal the destination before a first-time setup link follows its native fragment.
    show(choice);
    if (link !== choice) return;
    event.preventDefault();
    if (location.hash !== choice.hash) history.pushState(null, "", choice.hash);
  });

  guides.classList.remove("fragment-guides");
  syncLocation();
  window.addEventListener("popstate", syncLocation);
  window.addEventListener("hashchange", syncLocation);
})();

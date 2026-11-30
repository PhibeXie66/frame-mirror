"use strict";

const measurementId = document.querySelector('meta[name="frame-mirror-ga4"]').content;

if (/^G-[A-Z0-9]+$/.test(measurementId)) {
  const settings = document.querySelector("#analytics-settings");
  const dialog = document.querySelector("#analytics-dialog");
  const key = "frame-mirror-analytics";
  const disableKey = `ga-disable-${measurementId}`;
  let trackingStarted = false;
  let allowed = false;

  function startAnalytics() {
    window[disableKey] = false;
    if (trackingStarted) return;
    trackingStarted = true;
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    const tag = document.createElement("script");
    tag.async = true;
    tag.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
    document.head.append(tag);
    window.gtag("js", new Date());
    window.gtag("config", measurementId, {
      allow_google_signals: false,
      allow_ad_personalization_signals: false,
      page_location: location.origin + location.pathname,
    });
  }

  function enable() {
    allowed = true;
    startAnalytics();
  }

  function report(name) {
    if (allowed) window.gtag("event", name);
  }

  settings.hidden = false;
  settings.addEventListener("click", () => {
    dialog.returnValue = "";
    dialog.showModal();
  });
  dialog.addEventListener("close", () => {
    if (!["yes", "no"].includes(dialog.returnValue)) return;
    try { localStorage.setItem(key, dialog.returnValue); } catch {}
    if (dialog.returnValue === "yes") {
      enable();
    } else {
      allowed = false;
      window[disableKey] = true;
    }
  });
  try { if (localStorage.getItem(key) === "yes") enable(); } catch {}
  for (const link of document.querySelectorAll("[data-event]")) {
    link.addEventListener("click", () => report(link.dataset.event));
  }
  document.querySelector("[data-motion]").addEventListener("play", () => report("motion_play"));
}

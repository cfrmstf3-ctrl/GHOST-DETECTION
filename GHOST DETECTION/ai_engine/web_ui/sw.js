/* Ghost Detection Pro — Offline-Ready PWA Service Worker (Instant Native Alert Notifications) */
self.addEventListener("install", (event) => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("message", (event) => {
  const data = event.data || {};
  if (data.type === "SHOW_ALERT_NOTIFICATION") {
    const title = data.title || "🚨 Ghost Detection Pro Alarm";
    const options = {
      body: data.body || "Yeni güvenlik uyarısı algılandı. İncelemek için dokunun.",
      icon: "/web_assets/favicon.png",
      badge: "/web_assets/favicon.png",
      tag: data.tag || "ghost-alert",
      renotify: true,
      requireInteraction: true,
      data: { url: data.url || "/kasa" },
    };
    event.waitUntil(self.registration.showNotification(title, options));
  }
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || "/kasa";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if (client.url.includes("/kasa") && "focus" in client) {
          return client.focus();
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow(targetUrl);
      }
      return undefined;
    })
  );
});

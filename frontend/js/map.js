// ─── Config ──────────────────────────────────────────────────────────────────
const BACKEND_ORIGIN = resolveBackendOrigin();
const BACKEND_URL    = `${BACKEND_ORIGIN}/optimize-route`;
const REROUTE_THRESHOLD_M  = 120;
const REROUTE_COOLDOWN_MS  = 45_000;
const FRONTEND_GPS_THROTTLE_MS = 800;
const WS_RECONNECT_BASE_MS = 1_500;
const WS_RECONNECT_MAX_MS  = 10_000;
const TRACKING_TOKEN = "dev-local-token";
const GPS_OPTIONS = { enableHighAccuracy: true, maximumAge: 0, timeout: 8_000 };

// ─── State ────────────────────────────────────────────────────────────────────
let map;
let userMarkerEl   = null;   // DOM element for AdvancedMarkerElement
let userAdvMarker  = null;   // AdvancedMarkerElement or fallback Marker
let userHeading    = 0;
let destMarker     = null;
let routePolylines = new Map();
let traveledPolyline = null;   // grayed-out segment of already-traveled path
let currentRoutes  = [];
let selectedRouteId = null;
let isOptimizing   = false;
let isNavigating   = false;
let gpsWatchId     = null;
let lastKnownPosition = null;
let lastRerouteAt  = 0;
let prevGpsLatLng  = null;
let prevGpsTs      = null;
let followUser     = true;
let lastMovedPos   = null;
let lastMoveTime   = Date.now();
let navigationSteps    = [];
let currentStepIndex   = 0;
let socket             = null;
let reconnectTimer     = null;
let reconnectAttempt   = 0;
let lastSentRouteSignature = null;
let pendingLocation    = null;
let lastGpsSentAt      = 0;
let markerAnimFrame    = null;

const localVehicleId = getOrCreateVehicleId();
const selectedOrigin = { label: "", lat: null, lng: null };
const selectedDest   = { label: "", lat: null, lng: null };

// ─── Bootstrap helpers ────────────────────────────────────────────────────────
function resolveBackendOrigin() {
  if (window.location.protocol === "file:") return "http://127.0.0.1:8000";
  if (window.location.port === "8000")
    return `${window.location.protocol}//${window.location.host}`;
  const proto = window.location.protocol === "https:" ? "https:" : "http:";
  return `${proto}//${window.location.hostname || "127.0.0.1"}:8000`;
}

function resolveWsUrl() {
  const parsed = new URL(BACKEND_ORIGIN);
  const proto  = parsed.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${parsed.host}/ws?token=${encodeURIComponent(TRACKING_TOKEN)}`;
}

function authHeaders() {
  return { "Content-Type": "application/json", "X-API-Key": TRACKING_TOKEN };
}

function normalizeCoord(v) { return Number(Number(v).toFixed(6)); }

function getOrCreateVehicleId() {
  const KEY = "dynamic-route-vehicle-id";
  let id = localStorage.getItem(KEY);
  if (!id) {
    const s = crypto?.randomUUID?.()?.slice(0, 8)
      ?? `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
    id = `vehicle-${s}`;
    localStorage.setItem(KEY, id);
  }
  return id;
}

// ─── Formatting ───────────────────────────────────────────────────────────────
function fmtDist(m) {
  if (!Number.isFinite(m) || m <= 0) return "—";
  return m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`;
}

function fmtDur(s) {
  if (!Number.isFinite(s) || s < 0) return "—";
  const mins = Math.round(s / 60);
  if (mins === 0) return "0 min";
  if (mins < 60) return `${mins} min`;
  return `${Math.floor(mins / 60)} hr ${mins % 60} min`;
}

// ─── Distance: always use real provider value, not graph estimate ─────────────
function getRouteDistance(route) {
  return route?.provider_distance_m || route?.estimated_distance_m || 0;
}
function getRouteDuration(route) {
  return route?.provider_duration_in_traffic_s || route?.estimated_duration_s || 0;
}

function getSelectedRoute() {
  return currentRoutes.find(r => r.route_id === selectedRouteId) || null;
}

function cleanInstruction(v) {
  return (v || "Continue").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
}

function setNavInstruction(text, visible = true) {
  const el = document.getElementById("navInstruction");
  if (!el) return;
  el.textContent = text;
  el.classList.toggle("hidden", !visible);
}

// ─── User Marker (Google-Maps style blue dot + heading arrow) ─────────────────
function buildUserMarkerSVG(heading) {
  const div = document.createElement("div");
  div.style.cssText = `width:48px;height:48px;position:relative;display:flex;
    align-items:center;justify-content:center;pointer-events:none;`;

  // Outer accuracy halo — large, semi-transparent, always visible
  const halo = document.createElement("div");
  halo.style.cssText = `position:absolute;width:48px;height:48px;border-radius:50%;
    background:rgba(66,133,244,0.18);border:1px solid rgba(66,133,244,0.25);`;

  // Pulsing ring — clearly visible pulse expanding outward
  const ring = document.createElement("div");
  ring.style.cssText = `position:absolute;width:28px;height:28px;border-radius:50%;
    border:2px solid rgba(66,133,244,0.6);
    animation:gps-pulse 2s ease-out infinite;`;

  // Inner blue dot with white border — Google Maps style
  const dot = document.createElement("div");
  dot.id = "user-dot";
  dot.style.cssText = `position:absolute;width:16px;height:16px;border-radius:50%;
    background:#4285F4;border:2.5px solid white;
    box-shadow:0 2px 8px rgba(66,133,244,0.6),0 1px 3px rgba(0,0,0,0.3);
    z-index:2;`;

  // Direction chevron (only visible when heading is known)
  const arrow = document.createElement("div");
  arrow.id = "user-arrow";
  arrow.innerHTML = `<svg width="18" height="18" viewBox="0 0 20 20">
    <polygon points="10,1 15,14 10,10 5,14" fill="#4285F4" stroke="white" stroke-width="1.8"
             stroke-linejoin="round"/>
  </svg>`;
  arrow.style.cssText = `position:absolute;transform-origin:center center;
    transform:rotate(${heading}deg) translateY(-16px);will-change:transform;z-index:3;`;

  div.appendChild(halo);
  div.appendChild(ring);
  div.appendChild(arrow);
  div.appendChild(dot);
  return { container: div, arrow };
}

function ensureUserMarker(position, heading) {
  if (!map) return;
  heading = Number.isFinite(heading) ? heading : userHeading;

  const AME = google.maps?.marker?.AdvancedMarkerElement;
  if (AME) {
    if (!userAdvMarker) {
      const { container, arrow } = buildUserMarkerSVG(heading);
      userMarkerEl = { container, arrow };
      userAdvMarker = new AME({
        map,
        position,
        content: container,
        zIndex: 100,
      });
    } else {
      userAdvMarker.position = position;
      if (userMarkerEl?.arrow) {
        userMarkerEl.arrow.style.transform =
          `rotate(${heading}deg) translateY(-14px)`;
      }
    }
  } else {
    // Fallback legacy Marker
    if (!userAdvMarker) {
      userAdvMarker = new google.maps.Marker({
        map, position, zIndex: 100,
        icon: buildLegacyIcon(heading),
      });
    } else {
      userAdvMarker.setPosition(position);
      userAdvMarker.setIcon(buildLegacyIcon(heading));
    }
  }
  userHeading = heading;
}

function buildLegacyIcon(heading) {
  return {
    path: google.maps.SymbolPath.FORWARD_CLOSED_ARROW,
    scale: 7,
    fillColor: "#4285F4",
    fillOpacity: 1,
    strokeColor: "#ffffff",
    strokeWeight: 2.5,
    rotation: heading,
    anchor: new google.maps.Point(0, 2.5),
  };
}

// Smooth heading rotation only — position updates instantly (no GPS lag)
function animateUserMarker(newPos, newHeading) {
  // Position: instant snap
  if (userAdvMarker) {
    const AME = google.maps?.marker?.AdvancedMarkerElement;
    if (AME && userAdvMarker instanceof AME) userAdvMarker.position = newPos;
    else userAdvMarker.setPosition(newPos);
  }

  // Heading: smooth rotation over 300ms
  if (markerAnimFrame) { cancelAnimationFrame(markerAnimFrame); markerAnimFrame = null; }

  const fromH = userHeading;
  let delta   = ((newHeading - fromH) % 360 + 360) % 360;
  if (delta > 180) delta -= 360;
  if (Math.abs(delta) < 2) { userHeading = newHeading; return; }

  const ANIM = 300;
  const t0   = performance.now();

  function step(now) {
    const p = Math.min(1, (now - t0) / ANIM);
    const e = 1 - (1 - p) ** 3;
    const h = fromH + delta * e;
    userHeading = h;

    const AME = google.maps?.marker?.AdvancedMarkerElement;
    if (AME && userAdvMarker instanceof AME && userMarkerEl?.arrow) {
      userMarkerEl.arrow.style.transform = `rotate(${h}deg) translateY(-14px)`;
    } else if (userAdvMarker) {
      userAdvMarker.setIcon(buildLegacyIcon(h));
    }
    if (p < 1) markerAnimFrame = requestAnimationFrame(step);
    else { markerAnimFrame = null; userHeading = newHeading; }
  }
  markerAnimFrame = requestAnimationFrame(step);
}

// ─── Destination Marker ───────────────────────────────────────────────────────
function syncDestMarker() {
  let pos = null;
  if (selectedDest.lat !== null) {
    pos = { lat: selectedDest.lat, lng: selectedDest.lng };
  } else {
    const sel = getSelectedRoute();
    if (sel) { const c = getRouteCoords(sel); pos = c[c.length - 1] || null; }
  }
  if (!pos) return;
  if (!destMarker) {
    destMarker = new google.maps.Marker({
      map, position: pos, title: "Destination",
      icon: "https://maps.google.com/mapfiles/ms/icons/red-dot.png",
    });
  } else {
    destMarker.setPosition(pos);
  }
}

// ─── Polyline helpers ─────────────────────────────────────────────────────────
function decodePolyline(encoded) {
  if (!encoded) return [];
  const pts = []; let idx = 0, lat = 0, lng = 0;
  while (idx < encoded.length) {
    let sh = 0, res = 0, b;
    do { b = encoded.charCodeAt(idx++) - 63; res |= (b & 0x1f) << sh; sh += 5; } while (b >= 0x20);
    lat += (res & 1) ? ~(res >> 1) : res >> 1;
    sh = 0; res = 0;
    do { b = encoded.charCodeAt(idx++) - 63; res |= (b & 0x1f) << sh; sh += 5; } while (b >= 0x20);
    lng += (res & 1) ? ~(res >> 1) : res >> 1;
    pts.push({ lat: lat / 1e5, lng: lng / 1e5 });
  }
  return pts;
}

function getRouteCoords(route) {
  if (!route) return [];
  if (Array.isArray(route.decodedPath) && route.decodedPath.length) return route.decodedPath;
  const c = decodePolyline(route.overview_polyline || "");
  route.decodedPath = c;
  return c;
}

function clearPolylines() {
  routePolylines.forEach(p => p.setMap(null));
  routePolylines = new Map();
  if (traveledPolyline) { traveledPolyline.setMap(null); traveledPolyline = null; }
}

// ─── Traveled Path Greying ────────────────────────────────────────────────────
// Splits the active route polyline at the closest point to the user and renders
// the already-traveled portion in grey so only the remaining path stays blue.
function updateTraveledPolyline(curLL) {
  if (!isNavigating) {
    if (traveledPolyline) { traveledPolyline.setMap(null); traveledPolyline = null; }
    return;
  }
  const sel = getSelectedRoute();
  if (!sel) return;
  const coords = getRouteCoords(sel);
  if (coords.length < 2) return;

  // Find the index of the closest point on the path to the user's current position
  let minDist = Infinity, closestIdx = 0;
  coords.forEach((p, i) => {
    const d = google.maps.geometry.spherical.computeDistanceBetween(
      curLL, new google.maps.LatLng(p.lat, p.lng)
    );
    if (d < minDist) { minDist = d; closestIdx = i; }
  });

  // Build traveled path = from start up to closest point (inclusive)
  const traveledPath = coords.slice(0, closestIdx + 1);
  // Trim remaining path so it doesn't overlap with the traveled grey segment
  const remainingPath = coords.slice(closestIdx);

  if (traveledPath.length >= 2) {
    if (!traveledPolyline) {
      traveledPolyline = new google.maps.Polyline({
        path: traveledPath,
        strokeColor: "#9aa0a6",
        strokeOpacity: 0.85,
        strokeWeight: 7,
        zIndex: 25,   // above the active route so grey visually covers it
        map,
      });
    } else {
      traveledPolyline.setPath(traveledPath);
    }
  }

  // Update the active (remaining) route polyline path so it starts from current pos
  const activePoly = routePolylines.get(selectedRouteId);
  if (activePoly && remainingPath.length >= 2) {
    activePoly.setPath(remainingPath);
  }
}

// ─── Route Style ──────────────────────────────────────────────────────────────
function routeStyle(routeId) {
  const sel = routeId === selectedRouteId;
  return {
    strokeColor:   sel ? "#1a73e8" : "#9aa0a6",
    strokeOpacity: 0.9,
    strokeWeight:  sel ? 7 : 4,
    zIndex:        sel ? 20 : 10,
  };
}

function applyRouteStyles() {
  routePolylines.forEach((p, id) => p.setOptions(routeStyle(id)));
}

// ─── Route Rendering ──────────────────────────────────────────────────────────
function renderMapRoutes() {
  clearPolylines();
  const bounds = new google.maps.LatLngBounds();

  currentRoutes.forEach(route => {
    const coords = decodePolyline(route.overview_polyline || "");
    if (coords.length < 2) return;
    route.decodedPath = coords;
    const poly = new google.maps.Polyline({
      path: coords, clickable: true, map, ...routeStyle(route.route_id),
    });
    poly.addListener("click", () => selectRoute(route.route_id, true));
    routePolylines.set(route.route_id, poly);
    coords.forEach(p => bounds.extend(p));
  });

  if (!isNavigating) {
    const sel = getSelectedRoute();
    if (sel) {
      const c = getRouteCoords(sel);
      if (c.length) {
        const rb = new google.maps.LatLngBounds();
        c.forEach(p => rb.extend(p));
        map.fitBounds(rb, { top: 80, bottom: 60, left: 40, right: 40 });
      } else if (!bounds.isEmpty()) {
        map.fitBounds(bounds);
      }
    }
  }
  syncDestMarker();
}

function renderRouteInfo() {
  const selBox = document.getElementById("selectedRoute");
  const altList = document.getElementById("alternatives");
  const navBtn  = document.getElementById("navigationBtn");
  const sel     = getSelectedRoute();

  selBox.innerHTML  = "";
  altList.innerHTML = "";

  if (!sel) { navBtn.disabled = true; return; }

  selBox.innerHTML = `
    <div class="card selected">
      <h3>${sel.display_name}</h3>
      <span class="badge">${sel.congestion_label}</span>
      <div class="route-meta">
        <span>Distance: ${fmtDist(getRouteDistance(sel))}</span>
        <span>Est. time: ${fmtDur(getRouteDuration(sel))}</span>
      </div>
      <div class="route-meta">
        <span>Source: ${sel.source}</span>
        <span>A* cost: ${sel.cost.toFixed(2)}</span>
      </div>
    </div>`;

  currentRoutes.forEach(route => {
    const li = document.createElement("li");
    li.className = `card route-card${route.route_id === selectedRouteId ? " selected" : ""}`;
    li.innerHTML = `
      <strong>${route.display_name}</strong>
      <span class="badge">${route.congestion_label}</span>
      <div class="route-meta">
        <span>Distance: ${fmtDist(getRouteDistance(route))}</span>
        <span>Est. time: ${fmtDur(getRouteDuration(route))}</span>
      </div>`;
    li.addEventListener("click", () => selectRoute(route.route_id, true));
    altList.appendChild(li);
  });

  navBtn.disabled = false;
}

// ─── Navigation Steps ─────────────────────────────────────────────────────────
function syncNavSteps({ resetIndex = true } = {}) {
  const sel = getSelectedRoute();
  navigationSteps = Array.isArray(sel?.steps) ? sel.steps : [];
  if (resetIndex) currentStepIndex = 0;
  if (!isNavigating) { setNavInstruction("Start navigation...", false); return; }
  if (!navigationSteps.length) { setNavInstruction("Follow the highlighted route"); return; }
  if (!lastKnownPosition) {
    setNavInstruction(cleanInstruction(navigationSteps[0].html_instructions)); return;
  }
  updateInstruction(new google.maps.LatLng(lastKnownPosition.lat, lastKnownPosition.lng));
}

function updateInstruction(userLL) {
  if (!isNavigating) { setNavInstruction("Start navigation...", false); return; }
  if (!navigationSteps.length) { setNavInstruction("Follow the highlighted route"); return; }

  while (currentStepIndex < navigationSteps.length) {
    const step   = navigationSteps[currentStepIndex];
    const stepLL = new google.maps.LatLng(step.end_location.lat, step.end_location.lng);
    const d      = google.maps.geometry.spherical.computeDistanceBetween(userLL, stepLL);
    if (d >= 50 || currentStepIndex === navigationSteps.length - 1) {
      const suffix = d > 15 ? ` in ${fmtDist(d)}` : "";
      setNavInstruction(`${cleanInstruction(step.html_instructions)}${suffix}`);
      return;
    }
    currentStepIndex++;
  }
  setNavInstruction("Arrive at your destination");
}

// ─── Route Selection ──────────────────────────────────────────────────────────
function selectRoute(routeId, fromUser = false) {
  selectedRouteId = routeId;
  applyRouteStyles();
  renderRouteInfo();
  syncNavSteps();
  sendRoutePlan(true);
  if (fromUser) document.getElementById("status").textContent = "Route selection updated.";
  if (isNavigating && lastKnownPosition) updateNavMetrics(lastKnownPosition);
}

// ─── GPS / Location ───────────────────────────────────────────────────────────
function setFollowUser(val) {
  followUser = val;
  const el = document.getElementById("followToggle");
  if (el) el.checked = val;
}

function ensureLocationTracking({ recenter: doRecenter = false, msg = "" } = {}) {
  const status = document.getElementById("status");
  if (!navigator.geolocation) { status.textContent = "Geolocation not supported."; return; }
  if (msg) status.textContent = msg;

  if (gpsWatchId !== null) {
    // GPS already running — just recenter to the current live position
    if (doRecenter && lastKnownPosition) {
      map.panTo(lastKnownPosition);
      map.setZoom(isNavigating ? 17 : 15);
    }
    return;
  }

  gpsWatchId = navigator.geolocation.watchPosition(
    pos => handleGpsPosition(pos, { recenter: doRecenter }),
    err => { document.getElementById("status").textContent = `GPS error: ${err.message}`; },
    GPS_OPTIONS
  );
}

function handleGpsPosition(position, { recenter = false } = {}) {
  const coords  = {
    lat: normalizeCoord(position.coords.latitude),
    lng: normalizeCoord(position.coords.longitude),
  };
  const curLL   = new google.maps.LatLng(coords.lat, coords.lng);
  const tsMs    = position.timestamp || Date.now();
  const speed   = resolveSpeed(position.coords.speed, curLL, tsMs);
  const heading = resolveHeading(position.coords.heading, curLL);

  // Always keep selectedOrigin live so reroutes use current position
  selectedOrigin.label = "Current Location";
  selectedOrigin.lat   = coords.lat;
  selectedOrigin.lng   = coords.lng;
  document.getElementById("source").value = "Current Location";
  lastKnownPosition = coords;

  pendingLocation = {
    id: localVehicleId, lat: coords.lat, lng: coords.lng,
    speed, heading, timestamp: new Date(tsMs).toISOString(),
    route_id: getSelectedRoute()?.route_id || null,
  };

  // Ensure marker exists then animate
  ensureUserMarker(coords, heading);
  animateUserMarker(coords, heading);

  if (isSocketOpen() && tsMs - lastGpsSentAt >= FRONTEND_GPS_THROTTLE_MS) {
    sendSocketMsg({ type: "location_update", ...pendingLocation });
    sendRoutePlan();
    lastGpsSentAt = tsMs;
  }

  if (recenter && followUser) {
    map.panTo(coords);
    map.setZoom(isNavigating ? 17 : 15);
  }

  trackMovement(curLL);

  if (isNavigating) {
    updateNavViewport(curLL);
    updateNavMetrics(coords);
    updateInstruction(curLL);
    updateTraveledPolyline(curLL);
    if (followUser && typeof map.setHeading === "function" && Number.isFinite(heading))
      map.setHeading(heading);
  }

  prevGpsLatLng = curLL;
  prevGpsTs     = tsMs;
}

function resolveSpeed(bs, curLL, tsMs) {
  if (Number.isFinite(bs) && bs >= 0) return bs * 3.6;
  if (prevGpsLatLng && prevGpsTs) {
    const elapsed = (tsMs - prevGpsTs) / 1000;
    if (elapsed > 0) {
      const d = google.maps.geometry.spherical.computeDistanceBetween(prevGpsLatLng, curLL);
      return (d / elapsed) * 3.6;
    }
  }
  return 0;
}

function resolveHeading(bh, curLL) {
  if (Number.isFinite(bh)) return bh;
  if (prevGpsLatLng)
    return google.maps.geometry.spherical.computeHeading(prevGpsLatLng, curLL);
  return 0;
}

function trackMovement(curLL) {
  if (lastMovedPos) {
    const d = google.maps.geometry.spherical.computeDistanceBetween(lastMovedPos, curLL);
    if (d > 3) lastMoveTime = Date.now();
  } else { lastMoveTime = Date.now(); }
  lastMovedPos = curLL;
}

function updateNavViewport(curLL) {
  if (!isNavigating || !followUser) return;
  const stopped = Date.now() - lastMoveTime;
  map.setZoom(stopped > 4000 ? 14 : 17);
  map.panTo(curLL);
}

function recenter() {
  // Always pan to the most recent GPS position, not the origin/start point
  if (lastKnownPosition) {
    map.panTo(lastKnownPosition);
    map.setZoom(isNavigating ? 17 : 15);
  } else if (navigator.geolocation) {
    // No GPS fix yet — get one fresh
    navigator.geolocation.getCurrentPosition(
      pos => {
        const coords = {
          lat: normalizeCoord(pos.coords.latitude),
          lng: normalizeCoord(pos.coords.longitude),
        };
        lastKnownPosition = coords;
        map.panTo(coords);
        map.setZoom(isNavigating ? 17 : 15);
      },
      err => { document.getElementById("status").textContent = `GPS error: ${err.message}`; },
      GPS_OPTIONS
    );
  }
  setFollowUser(true);
}

// ─── Navigation Metrics + Reroute ─────────────────────────────────────────────
function computeOffRoute(curPos, path) {
  let minD = Infinity, minI = 0;
  path.forEach((p, i) => {
    const d = google.maps.geometry.spherical.computeDistanceBetween(curPos, p);
    if (d < minD) { minD = d; minI = i; }
  });
  let rem = minD;
  for (let i = minI; i < path.length - 1; i++)
    rem += google.maps.geometry.spherical.computeDistanceBetween(path[i], path[i + 1]);
  return { offRoute: minD, remaining: rem };
}

function updateNavMetrics(position) {
  const sel   = getSelectedRoute();
  const panel = document.getElementById("navigationPanel");
  const distEl = document.getElementById("distanceRemaining");
  const timeEl = document.getElementById("timeRemaining");
  if (!sel || !panel) return;

  const coords = getRouteCoords(sel);
  if (!coords.length) return;

  const curPos  = new google.maps.LatLng(position.lat, position.lng);
  // remaining = along-path distance from closest polyline point to destination
  const { offRoute, remaining: remainingDist } = computeOffRoute(curPos, coords);

  // Scale provider duration by fraction of path remaining — gives accurate ETA
  const totalDist = getRouteDistance(sel);
  const totalDur  = getRouteDuration(sel);
  const fraction  = totalDist > 0 ? Math.min(1, remainingDist / totalDist) : 1;
  const remDur    = totalDur * fraction;

  panel.classList.remove("hidden");
  distEl.textContent = fmtDist(remainingDist);
  timeEl.textContent = fmtDur(remDur);

  // Trigger reroute if off-route
  if (offRoute > REROUTE_THRESHOLD_M && !isOptimizing
      && Date.now() - lastRerouteAt > REROUTE_COOLDOWN_MS) {
    lastRerouteAt = Date.now();
    // Update origin to live position before rerouting
    selectedOrigin.lat   = position.lat;
    selectedOrigin.lng   = position.lng;
    selectedOrigin.label = "Current Location";
    optimizeRoute({ navigationReroute: true });
  }
}

// ─── Route Optimisation ───────────────────────────────────────────────────────
function collectWaypoints() {
  return Array.from(document.querySelectorAll(".waypoint-input")).map(inp => {
    const v = inp.value.trim();
    if (!v) return null;
    return (inp.dataset.lat && inp.dataset.lng)
      ? `${inp.dataset.lat},${inp.dataset.lng}` : v;
  }).filter(Boolean);
}

function buildPayload() {
  const origin = document.getElementById("source").value.trim();
  const dest   = document.getElementById("destination").value.trim();
  const payload = {
    origin:      selectedOrigin.label || origin || null,
    destination: selectedDest.label   || dest   || null,
    waypoints:   collectWaypoints(),
  };
  if (selectedOrigin.lat !== null) {
    payload.origin_lat = selectedOrigin.lat;
    payload.origin_lng = selectedOrigin.lng;
  }
  if (selectedDest.lat !== null) {
    payload.destination_lat = selectedDest.lat;
    payload.destination_lng = selectedDest.lng;
  }
  return payload;
}

async function optimizeRoute({ navigationReroute = false } = {}) {
  if (isOptimizing) return;
  const status   = document.getElementById("status");
  const optimBtn = document.getElementById("optimizeBtn");

  // If "Use My Location" picked but coords not yet resolved — fetch now
  const srcVal  = document.getElementById("source").value.trim();
  const needGps = (srcVal === "Current Location" || selectedOrigin.label === "Current Location")
                   && (selectedOrigin.lat === null || selectedOrigin.lng === null);
  if (needGps) {
    if (!navigator.geolocation) { status.textContent = "Geolocation not supported."; return; }
    status.textContent = "Getting your location…";
    try {
      const pos = await new Promise((res, rej) =>
        navigator.geolocation.getCurrentPosition(res, rej, GPS_OPTIONS));
      selectedOrigin.lat   = normalizeCoord(pos.coords.latitude);
      selectedOrigin.lng   = normalizeCoord(pos.coords.longitude);
      selectedOrigin.label = "Current Location";
      document.getElementById("source").value = "Current Location";
      ensureUserMarker({ lat: selectedOrigin.lat, lng: selectedOrigin.lng }, 0);
      if (followUser) { map.panTo({ lat: selectedOrigin.lat, lng: selectedOrigin.lng }); map.setZoom(14); }
    } catch (e) { status.textContent = `Location error: ${e.message}`; return; }
  }

  // During navigation reroute ensure origin = live GPS
  if (navigationReroute && lastKnownPosition) {
    selectedOrigin.lat   = lastKnownPosition.lat;
    selectedOrigin.lng   = lastKnownPosition.lng;
    selectedOrigin.label = "Current Location";
  }

  const payload = buildPayload();
  if (!payload.origin && payload.origin_lat == null) {
    status.textContent = "Please enter a source location."; return;
  }
  if (!payload.destination && payload.destination_lat == null) {
    status.textContent = "Please enter a destination."; return;
  }

  isOptimizing = true;
  optimBtn.disabled = true;
  status.textContent = navigationReroute ? "Off route — recalculating…" : "Optimizing route…";

  try {
    const res = await fetch(BACKEND_URL, {
      method: "POST", headers: authHeaders(), body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const e = await res.json().catch(() => ({}));
      throw new Error(e.detail || `HTTP ${res.status}`);
    }
    const data  = await res.json();
    const prevId = selectedRouteId;

    currentRoutes = [data.selected_route, ...(data.alternative_routes || [])].map(
      (r, i) => ({ ...r, display_name: `Route ${i + 1}` })
    );
    selectedRouteId = currentRoutes.some(r => r.route_id === prevId)
      ? prevId : data.selected_route.route_id;

    syncNavSteps();
    renderMapRoutes();
    renderRouteInfo();
    sendRoutePlan(true);

    status.textContent = navigationReroute ? "Route recalculated." : "Route optimized.";
    if (isNavigating && lastKnownPosition) updateNavMetrics(lastKnownPosition);
  } catch (err) {
    status.textContent = `Optimization failed: ${err.message}`;
  } finally {
    isOptimizing = false;
    optimBtn.disabled = false;
  }
}

// ─── Navigation Control ───────────────────────────────────────────────────────
function startNavigation() {
  const status = document.getElementById("status");
  if (!getSelectedRoute()) { status.textContent = "Please optimize a route first."; return; }
  isNavigating = true;
  setFollowUser(true);
  lastMovedPos = null; lastMoveTime = Date.now();
  if (map.getZoom() !== 17) map.setZoom(17);
  syncNavSteps();
  ensureLocationTracking({ recenter: true, msg: "Navigation active — GPS tracking on." });
  if (lastKnownPosition) {
    updateNavMetrics(lastKnownPosition);
    updateInstruction(new google.maps.LatLng(lastKnownPosition.lat, lastKnownPosition.lng));
  }
  document.getElementById("navigationBtn").textContent = "Stop Navigation";
  status.textContent = "Navigation active.";
}

function stopNavigation() {
  releaseRouteCost();
  isNavigating = false; navigationSteps = []; currentStepIndex = 0; lastMovedPos = null;
  if (typeof map?.setHeading === "function") map.setHeading(0);
  document.getElementById("navigationPanel").classList.add("hidden");
  document.getElementById("navigationBtn").textContent = "Start Navigation";
  setNavInstruction("Start navigation...", false);

  // Clear traveled grey overlay and restore full route polylines from stored decoded path
  if (traveledPolyline) { traveledPolyline.setMap(null); traveledPolyline = null; }
  routePolylines.forEach((poly, routeId) => {
    const route = currentRoutes.find(r => r.route_id === routeId);
    if (route) {
      const fullPath = getRouteCoords(route);
      if (fullPath.length) poly.setPath(fullPath);
    }
  });

  // Restore the route overview — zoom out to show all routes
  if (currentRoutes.length) {
    const sel = getSelectedRoute();
    if (sel) {
      const c = getRouteCoords(sel);
      if (c.length) {
        const rb = new google.maps.LatLngBounds();
        c.forEach(p => rb.extend(p));
        map.fitBounds(rb, { top: 80, bottom: 60, left: 40, right: 40 });
      }
    }
  }
}

function toggleNavigation() {
  if (isNavigating) {
    stopNavigation();
    document.getElementById("status").textContent = "Navigation stopped.";
  } else { startNavigation(); }
}

function useMyLocation() {
  ensureLocationTracking({ recenter: true, msg: "Starting GPS tracking…" });
}

// ─── Autocomplete / Inputs ────────────────────────────────────────────────────
function attachAutocomplete(input, onPlace) {
  const ac = new google.maps.places.Autocomplete(input, { componentRestrictions: { country: "in" } });
  ac.addListener("place_changed", () => { const p = ac.getPlace(); if (p.geometry) onPlace(p); });
}

function addWaypointField(value = "") {
  const container = document.getElementById("waypoints");
  const row = document.createElement("div"); row.className = "waypoint-row";
  const inp = document.createElement("input");
  inp.type = "text"; inp.className = "waypoint-input"; inp.placeholder = "Add stop"; inp.value = value;
  inp.addEventListener("input", () => { delete inp.dataset.lat; delete inp.dataset.lng; });
  const rem = document.createElement("button");
  rem.type = "button"; rem.className = "secondary"; rem.textContent = "Remove";
  rem.addEventListener("click", () => row.remove());
  row.appendChild(inp); row.appendChild(rem); container.appendChild(row);
  attachAutocomplete(inp, p => {
    inp.value = p.formatted_address || p.name || inp.value;
    inp.dataset.lat = p.geometry.location.lat();
    inp.dataset.lng = p.geometry.location.lng();
  });
}

function bindInputs() {
  const srcInp  = document.getElementById("source");
  const destInp = document.getElementById("destination");

  srcInp.addEventListener("input", () => {
    selectedOrigin.label = srcInp.value.trim();
    selectedOrigin.lat = null; selectedOrigin.lng = null;
  });
  destInp.addEventListener("input", () => {
    selectedDest.label = destInp.value.trim();
    selectedDest.lat = null; selectedDest.lng = null;
  });

  attachAutocomplete(srcInp, p => {
    selectedOrigin.label = p.formatted_address || p.name || srcInp.value;
    selectedOrigin.lat = p.geometry.location.lat();
    selectedOrigin.lng = p.geometry.location.lng();
    srcInp.value = selectedOrigin.label;
  });

  attachAutocomplete(destInp, p => {
    selectedDest.label = p.formatted_address || p.name || destInp.value;
    selectedDest.lat = p.geometry.location.lat();
    selectedDest.lng = p.geometry.location.lng();
    destInp.value = selectedDest.label;
    syncDestMarker();
  });
}

// ─── WebSocket ────────────────────────────────────────────────────────────────
function updateConnStatus(label, online) {
  const el = document.getElementById("connectionStatus");
  if (!el) return;
  el.textContent = label;
  el.classList.toggle("online", online);
  el.classList.toggle("offline", !online);
}

function setupWebSocket() {
  if (socket && (socket.readyState === WebSocket.OPEN
    || socket.readyState === WebSocket.CONNECTING)) return;
  updateConnStatus("Connecting", false);
  socket = new WebSocket(resolveWsUrl());
  socket.addEventListener("open", () => {
    reconnectAttempt = 0; updateConnStatus("Live", true);
    if (pendingLocation) sendSocketMsg({ type: "location_update", ...pendingLocation });
    sendRoutePlan(true);
  });
  socket.addEventListener("message", ev => {
    try { handleSocketMsg(JSON.parse(ev.data)); } catch {}
  });
  socket.addEventListener("close", ev => {
    updateConnStatus(ev.code === 4401 ? "Unauthorized" : "Disconnected", false);
    if (ev.code !== 4401) scheduleReconnect();
  });
  socket.addEventListener("error", () => updateConnStatus("Connection error", false));
}

function scheduleReconnect() {
  if (reconnectTimer !== null) return;
  const delay = Math.min(WS_RECONNECT_MAX_MS, WS_RECONNECT_BASE_MS * 2 ** reconnectAttempt);
  reconnectAttempt++;
  reconnectTimer = setTimeout(() => { reconnectTimer = null; setupWebSocket(); }, delay);
}

function isSocketOpen() { return socket?.readyState === WebSocket.OPEN; }

function sendSocketMsg(payload) {
  if (!isSocketOpen()) return false;
  try { socket.send(JSON.stringify(payload)); return true; } catch { return false; }
}

function handleSocketMsg(payload) {
  if (payload?.type === "error")
    document.getElementById("status").textContent = payload.message || "WebSocket error";
}

function getRoutePlanSig() {
  const sel = getSelectedRoute();
  if (!sel) return `${localVehicleId}:none`;
  return `${localVehicleId}:${sel.route_id}:${getRouteCoords(sel).length}`;
}

function sendRoutePlan(force = false) {
  const sig = getRoutePlanSig();
  if (!force && sig === lastSentRouteSignature) return;
  if (!isSocketOpen()) return;
  const sel  = getSelectedRoute();
  const path = sel ? getRouteCoords(sel).map(p => ({ lat: p.lat, lng: p.lng })) : [];
  sendSocketMsg({
    type: "route_plan", id: localVehicleId, route_id: sel?.route_id || null,
    planned_path: path,
    estimated_distance_m: getRouteDistance(sel),
    estimated_duration_s: getRouteDuration(sel),
    congestion_score: sel?.congestion_score || 0,
  });
  lastSentRouteSignature = sig;
}

function releaseRouteCost() {
  const sel = getSelectedRoute();
  if (!sel || !isSocketOpen()) return;
  sendSocketMsg({
    type: "route_released", id: localVehicleId, route_id: sel.route_id,
    planned_path: getRouteCoords(sel).map(p => ({ lat: p.lat, lng: p.lng })),
  });
}

// ─── Map Init ─────────────────────────────────────────────────────────────────
function initMap() {
  map = new google.maps.Map(document.getElementById("map"), {
    center: { lat: 12.9716, lng: 77.5946 },
    zoom: 12,
    mapId: "DEMO_MAP_ID",
    mapTypeControl: false,
    streetViewControl: false,
    fullscreenControl: false,
    gestureHandling: "greedy",
  });

  map.addListener("dragstart", () => setFollowUser(false));

  const followToggle = document.getElementById("followToggle");
  if (followToggle) {
    followToggle.addEventListener("change", ev => {
      setFollowUser(ev.target.checked);
      if (ev.target.checked) recenter();
    });
  }

  bindInputs();
  setupWebSocket();

  document.getElementById("locationBtn").addEventListener("click", useMyLocation);
  document.getElementById("addStopBtn").addEventListener("click", () => addWaypointField());
  document.getElementById("optimizeBtn").addEventListener("click", () => optimizeRoute());
  document.getElementById("navigationBtn").addEventListener("click", toggleNavigation);
  document.getElementById("recenterBtn").addEventListener("click", recenter);
}

// ─── Cleanup ──────────────────────────────────────────────────────────────────
window.addEventListener("beforeunload", () => {
  releaseRouteCost();
  if (markerAnimFrame) cancelAnimationFrame(markerAnimFrame);
  if (gpsWatchId !== null && navigator.geolocation)
    navigator.geolocation.clearWatch(gpsWatchId);
  if (socket) socket.close();
  if (reconnectTimer) clearTimeout(reconnectTimer);
});

window.initMap = initMap;

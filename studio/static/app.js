/* MegaSlot Studio Chat — Stage M1 Pixel Chat Cockpit Controller (zero-dependency) */
(function () {
  'use strict';

  const R = window.MegaSlotRender;
  const SCALE_KEY = 'megaslot_studio_ui_scale';
  const RAIL_KEY = 'megaslot_studio_rail_collapsed';
  const AUTOSCROLL_KEY = 'megaslot_studio_autoscroll';
  const FONT_KEY = 'megaslot_studio_reading_font';
  const CHAT_SIZE_KEY = 'megaslot_studio_chat_size';
  const PIXEL_FX_KEY = 'megaslot_studio_pixel_fx';
  const CHAT_SIZE_CYCLE = ['xs', 's', 'm', 'l'];
  const AUTOIMG_KEY = 'megaslot_studio_auto_img';
  const MEM_COLLAPSED_KEY = 'megaslot_studio_mem_collapsed';
  const MEM_SEC_KEY = 'megaslot_studio_mem_sec_collapsed';
  const DRAFTS_KEY = 'megaslot_studio_drafts';
  const SCALE_CYCLE = ['auto', '1', '1.15', '1.35', '1.5'];
  const PHASE_RANK = { idle: 0, queued: 1, prefill: 2, thinking: 3, decoding: 4 };

  const TZ_COUNTRY_MAP = {
    'Europe/Vienna': 'Austria',
    'Europe/Berlin': 'Germany',
    'Europe/Busingen': 'Germany',
    'Europe/Zurich': 'Switzerland',
    'Europe/Vaduz': 'Liechtenstein',
    'Europe/Luxembourg': 'Luxembourg',
    'Europe/Brussels': 'Belgium',
    'Europe/Amsterdam': 'Netherlands',
    'Europe/Paris': 'France',
    'Europe/London': 'United Kingdom',
    'Europe/Dublin': 'Ireland',
    'Europe/Rome': 'Italy',
    'Europe/Madrid': 'Spain',
    'Europe/Lisbon': 'Portugal',
    'Europe/Prague': 'Czechia',
    'Europe/Bratislava': 'Slovakia',
    'Europe/Budapest': 'Hungary',
    'Europe/Warsaw': 'Poland',
    'Europe/Ljubljana': 'Slovenia',
    'Europe/Zagreb': 'Croatia',
    'Europe/Copenhagen': 'Denmark',
    'Europe/Stockholm': 'Sweden',
    'Europe/Oslo': 'Norway',
    'Europe/Helsinki': 'Finland',
    'Europe/Athens': 'Greece',
    'Europe/Bucharest': 'Romania',
    'Europe/Sofia': 'Bulgaria',
    'Europe/Istanbul': 'Turkey',
    'America/New_York': 'United States',
    'America/Chicago': 'United States',
    'America/Denver': 'United States',
    'America/Los_Angeles': 'United States',
    'America/Phoenix': 'United States',
    'America/Anchorage': 'United States',
    'Pacific/Honolulu': 'United States',
    'America/Toronto': 'Canada',
    'America/Vancouver': 'Canada',
    'America/Sao_Paulo': 'Brazil',
    'America/Mexico_City': 'Mexico',
    'Asia/Tokyo': 'Japan',
    'Asia/Seoul': 'South Korea',
    'Asia/Shanghai': 'China',
    'Asia/Hong_Kong': 'Hong Kong',
    'Asia/Singapore': 'Singapore',
    'Asia/Kolkata': 'India',
    'Asia/Dubai': 'United Arab Emirates',
    'Australia/Sydney': 'Australia',
    'Australia/Melbourne': 'Australia',
    'Pacific/Auckland': 'New Zealand',
  };

  // Compact offline region coordinate table (lat, lon, human label) — ZERO external API calls.
  const OFFLINE_REGIONS = [
    [48.2082, 16.3738, 'Vienna, Austria'],
    [48.2000, 15.6300, 'Lower Austria, Austria'],
    [47.8000, 16.2400, 'Lower Austria, Austria'],
    [48.3069, 14.2858, 'Linz, Upper Austria'],
    [47.8095, 13.0550, 'Salzburg, Austria'],
    [47.0707, 15.4395, 'Graz, Styria, Austria'],
    [47.2692, 11.4041, 'Innsbruck, Tyrol, Austria'],
    [46.6247, 14.3053, 'Klagenfurt, Carinthia, Austria'],
    [47.5031, 9.7471, 'Vorarlberg, Austria'],
    [47.8450, 16.5280, 'Burgenland, Austria'],
    [48.1351, 11.5820, 'Munich, Bavaria, Germany'],
    [49.4521, 11.0767, 'Nuremberg, Bavaria, Germany'],
    [48.7758, 9.1829, 'Stuttgart, Germany'],
    [50.1109, 8.6821, 'Frankfurt, Germany'],
    [50.9375, 6.9603, 'Cologne, Germany'],
    [51.2277, 6.7735, 'Dusseldorf, Germany'],
    [53.5511, 9.9937, 'Hamburg, Germany'],
    [52.5200, 13.4050, 'Berlin, Germany'],
    [51.3397, 12.3731, 'Leipzig, Germany'],
    [51.0504, 13.7373, 'Dresden, Germany'],
    [52.3759, 9.7320, 'Hanover, Germany'],
    [47.3769, 8.5417, 'Zurich, Switzerland'],
    [46.9480, 7.4474, 'Bern, Switzerland'],
    [47.5596, 7.5886, 'Basel, Switzerland'],
    [46.2044, 6.1432, 'Geneva, Switzerland'],
    [47.1410, 9.5209, 'Liechtenstein'],
    [50.0755, 14.4378, 'Prague, Czechia'],
    [48.1486, 17.1077, 'Bratislava, Slovakia'],
    [47.4979, 19.0402, 'Budapest, Hungary'],
    [46.0569, 14.5058, 'Ljubljana, Slovenia'],
    [45.8150, 15.9819, 'Zagreb, Croatia'],
    [52.2297, 21.0122, 'Warsaw, Poland'],
    [50.0647, 19.9450, 'Krakow, Poland'],
    [45.4642, 9.1900, 'Milan, Italy'],
    [41.9028, 12.4964, 'Rome, Italy'],
    [45.4408, 12.3155, 'Venice, Italy'],
    [46.4983, 11.3548, 'South Tyrol, Italy'],
    [48.8566, 2.3522, 'Paris, France'],
    [45.7640, 4.8357, 'Lyon, France'],
    [52.3676, 4.9041, 'Amsterdam, Netherlands'],
    [50.8503, 4.3517, 'Brussels, Belgium'],
    [49.6116, 6.1319, 'Luxembourg'],
    [51.5072, -0.1276, 'London, United Kingdom'],
    [53.4808, -2.2426, 'Manchester, United Kingdom'],
    [55.9533, -3.1883, 'Edinburgh, United Kingdom'],
    [53.3498, -6.2603, 'Dublin, Ireland'],
    [40.4168, -3.7038, 'Madrid, Spain'],
    [41.3874, 2.1686, 'Barcelona, Spain'],
    [38.7223, -9.1393, 'Lisbon, Portugal'],
    [55.6761, 12.5683, 'Copenhagen, Denmark'],
    [59.3293, 18.0686, 'Stockholm, Sweden'],
    [59.9139, 10.7522, 'Oslo, Norway'],
    [60.1699, 24.9384, 'Helsinki, Finland'],
    [37.9838, 23.7275, 'Athens, Greece'],
    [44.4268, 26.1025, 'Bucharest, Romania'],
    [41.0082, 28.9784, 'Istanbul, Turkey'],
    [40.7128, -74.0060, 'New York, United States'],
    [41.8781, -87.6298, 'Chicago, United States'],
    [37.7749, -122.4194, 'San Francisco, United States'],
    [34.0522, -118.2437, 'Los Angeles, United States'],
    [47.6062, -122.3321, 'Seattle, United States'],
    [30.2672, -97.7431, 'Austin, United States'],
    [43.6532, -79.3832, 'Toronto, Canada'],
    [49.2827, -123.1207, 'Vancouver, Canada'],
    [35.6762, 139.6503, 'Tokyo, Japan'],
    [37.5665, 126.9780, 'Seoul, South Korea'],
    [1.3521, 103.8198, 'Singapore'],
    [-33.8688, 151.2093, 'Sydney, Australia'],
    [-36.8509, 174.7645, 'Auckland, New Zealand'],
  ];

  function inferOfflineTimezoneAndLocation() {
    let tz = '';
    try {
      tz = Intl.DateTimeFormat().resolvedOptions().timeZone || '';
    } catch (_) {}
    state.inferredTz = tz;
    state.inferredLocation = (tz && TZ_COUNTRY_MAP[tz]) ? TZ_COUNTRY_MAP[tz] : '';
  }

  function nearestOfflineRegion(lat, lon) {
    const toRad = function (deg) { return deg * Math.PI / 180; };
    let bestLabel = '';
    let bestKm = Infinity;
    for (const entry of OFFLINE_REGIONS) {
      const dLat = toRad(entry[0] - lat);
      const dLon = toRad(entry[1] - lon);
      const a = Math.sin(dLat / 2) * Math.sin(dLat / 2)
        + Math.cos(toRad(lat)) * Math.cos(toRad(entry[0])) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
      const km = 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
      if (km < bestKm) {
        bestKm = km;
        bestLabel = entry[2];
      }
    }
    if (bestLabel && bestKm <= 600) return bestLabel;
    return state.inferredLocation || '';
  }

  const state = {
    engineUrl: 'http://127.0.0.1:4481',
    engineStatus: null,
    engineLive: null,
    engineBusy: false,
    engineQueued: false,
    livePollTimer: null,
    livePollInFlight: false,
    livePollGen: 0,
    statusPollInFlight: false,
    liveFailCount: 0,
    hasSeenEngineOnline: false,
    ssePhase: 'idle',
    sendStartMs: 0,
    firstDeltaMs: null,
    lastHudSeq: null,
    lastHudPhaseRank: 0,
    lastTurnThinkTokens: 0,
    lastTurnAnswerTokens: 0,
    activeToolCount: 0,
    activeToolStartMs: 0,
    activeToolProvider: '',
    queueWaitStartMs: 0,
    hudTickTimer: null,
    projects: [],
    projectFilter: 'all', // 'all' | 'free' | <project_id>
    memories: [],
    memCollapsed: false,
    memSecCollapsed: {},
    reviewShowAll: false,
    expandedMemIds: new Set(),
    armedMemDeleteId: null,
    armedMemDeleteTimer: null,
    chats: [],
    activeChatId: null,
    activeChat: null,
    messages: [],
    searchQuery: '',
    searchResults: null,
    searchScope: 'all',
    searchReqSeq: 0,
    searchSelectedIdx: -1,
    lastTitleEventN: 0,
    renamingChatId: null,
    openMenuChatId: null,
    armedDeleteId: null,
    armedDeleteAt: 0,
    armedDeleteTimer: null,
    armedRewind: null,
    streaming: false,
    streamAbort: null,
    streamGen: 0,
    blobUrls: new Set(),
    lightboxBlobUrl: null,
    activeStreamMsgId: null,
    lastEffortRef: 'high',
    selectedEffort: 'high',
    temperature: 0.6,
    maxRuntimeS: 0,
    maxRunCustomOpen: false,
    runtimeTimer: null,
    runtimeDeadlineMs: 0,
    runtimeCapPhase: '',
    uiScale: 'auto',
    autoScroll: true,
    autoScrollPaused: false,
    railCollapsed: false,
    readingFont: 'mono',
    chatSize: 's',
    sysPromptSettings: { default_prompt: '', custom_prompt: '', effective_prompt: '', is_custom: false, scope_note: '' },
    sysModalTab: 'global',
    thinkOpenOverride: new Map(), // msgId -> boolean (true=open, false=closed)
    thinkFullExpanded: new Set(), // msgId -> show all lines instead of 3-line tail
    thinkScrollPaused: new Set(), // msgId -> user scrolled up in 3-line think tail
    toolGroupOpenOverride: new Map(), // msgId -> boolean (true=open, false=closed)
    toolGroupShowAll: new Set(),      // msgId -> show all tool calls instead of last 3
    toolGroupWheelScroll: new Set(),  // msgId -> unlocked earlier tool calls via mouse wheel
    toolBodyScrollTop: new Map(),     // msgId -> preserved scrollTop in wheel-scroll tool group
    toolDetailScrollTop: new Map(),   // toolId -> preserved scrollTop in open tool detail box
    streamFrozenKeys: new Map(),  // msgId -> string[] frozen block keys
    streamPatchTimer: null,
    streamLastPatchMs: 0,
    searchTimer: null,
    pollTimer: null,
    statusHoldUntil: 0,
    statusTimer: null,
    pendingAttachments: [],
    visionEnabled: false,
    dragDepth: 0,
    webMode: 'auto',
    mcpStatus: null,
    compactionInfo: null,
    ctxPrefs: { inject_date_location: true, location: '', timezone: '', auto_compaction: true },
    inferredTz: '',
    inferredLocation: '',
    autoImg: false,
    openToolIds: new Set(),
    engineWasOnline: false,
    slashOpen: false,
    slashMode: 'cmd',
    slashItems: [],
    slashActiveIdx: 0,
    slashDismissedVal: null,
    pixelFxEnabled: true,
    chonkStickyMood: '',
    chonkStickyUntil: 0,
    chonkSleepTimer: null,
    chonkAsleep: false,
    vuPeakIdx: -1,
    vuPeakTimer: null,
    effSweepTimer: null,
    eggIdx: 0
  };

  try {
    const sc = localStorage.getItem(SCALE_KEY);
    if (sc && SCALE_CYCLE.includes(sc)) state.uiScale = sc;
    if (localStorage.getItem(RAIL_KEY) === '1') state.railCollapsed = true;
    if (localStorage.getItem(AUTOSCROLL_KEY) === '0') state.autoScroll = false;
    const rf = localStorage.getItem(FONT_KEY);
    if (rf === 'sans' || rf === 'mono') state.readingFont = rf;
    const cs = localStorage.getItem(CHAT_SIZE_KEY);
    if (cs && CHAT_SIZE_CYCLE.includes(cs)) state.chatSize = cs;
    if (localStorage.getItem(PIXEL_FX_KEY) === '0') state.pixelFxEnabled = false;
    if (localStorage.getItem(AUTOIMG_KEY) === '1') state.autoImg = true;
    if (localStorage.getItem(MEM_COLLAPSED_KEY) === '1') state.memCollapsed = true;
    const msRaw = localStorage.getItem(MEM_SEC_KEY);
    if (msRaw) {
      const parsedMs = JSON.parse(msRaw);
      if (parsedMs && typeof parsedMs === 'object') state.memSecCollapsed = parsedMs;
    }
  } catch (_) {}

  const el = function (id) { return document.getElementById(id); };

  // ---- Hardware micro-FX ----
  // One-shot effects live in data-fx (not a class) because LEDs and pills get their className rewritten on
  // every poll. Each effect's longest keyframe is named "fx-<name>"; its animationend clears the attribute.
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const FX_TIMEOUT_MS = 700;
  const fxStops = new WeakMap();

  function applyPixelFxState() {
    document.body.classList.toggle('no-pixel-fx', !state.pixelFxEnabled);
    document.body.classList.toggle('pixel-fx-force', !!state.pixelFxEnabled);
    const btn = el('btn-pixel-fx-toggle');
    if (btn) {
      btn.textContent = state.pixelFxEnabled ? 'ON' : 'OFF';
      btn.className = 'ctl-btn dip-ctl ' + (state.pixelFxEnabled ? 'ok' : 'neutral');
      btn.title = state.pixelFxEnabled
        ? (reducedMotion.matches ? 'Retro pixel animations ON (overrides Windows reduced-motion)' : 'Toggle retro pixel-art animations')
        : 'Retro pixel animations OFF';
    }
  }

  function flashEepromBar() {
    playFx(el('settings-eeprom-bar'), 'eeprom');
  }

  function setChonkSticky(mood, durationMs) {
    state.chonkStickyMood = mood;
    state.chonkStickyUntil = Date.now() + (durationMs || 1500);
    updateChonkMood();
    setTimeout(function () {
      if (Date.now() >= state.chonkStickyUntil) {
        state.chonkStickyMood = '';
        updateChonkMood();
      }
    }, (durationMs || 1500) + 40);
  }

  function bumpChonkActivity() {
    const wasAsleep = state.chonkAsleep;
    state.chonkAsleep = false;
    clearTimeout(state.chonkSleepTimer);
    state.chonkSleepTimer = setTimeout(function () {
      if (!state.streaming && !state.engineBusy) {
        state.chonkAsleep = true;
        updateChonkMood();
      }
    }, 120000);
    if (wasAsleep) updateChonkMood();
  }

  function updateChonkMood(phaseOverride) {
    const svg = el('hud-chonk');
    if (!svg) return;
    const live = state.engineLive || {};
    const phase = phaseOverride || resolveHudPhase(live);
    let mood = 'idle';
    if (phase === 'offline') mood = 'error';
    else if (phase === 'web') mood = 'web';
    else if (phase === 'prefill') mood = 'prefill';
    else if (phase === 'thinking') mood = state.selectedEffort === 'persist' ? 'persist' : 'think';
    else if (phase === 'decoding') mood = 'decode';
    else if (phase === 'queued') mood = 'prefill';
    else if (state.chonkStickyMood && Date.now() < state.chonkStickyUntil) mood = state.chonkStickyMood;
    else if (state.chonkAsleep) mood = 'sleep';
    if (svg.getAttribute('data-mood') !== mood) svg.setAttribute('data-mood', mood);
  }

  function playFx(node, name) {
    if (!node) return Promise.resolve();
    const stopPrev = fxStops.get(node);
    if (stopPrev) {
      stopPrev();
      void node.getBoundingClientRect(); // flush styles so a re-triggered animation restarts
    }
    if (!state.pixelFxEnabled) return Promise.resolve();
    return new Promise(function (resolve) {
      const stop = function () {
        clearTimeout(timer);
        node.removeEventListener('animationend', onEnd);
        fxStops.delete(node);
        delete node.dataset.fx;
        resolve();
      };
      const onEnd = function (ev) {
        if (ev.animationName === 'fx-' + name) stop();
      };
      // Fallback: nodes re-rendered or hidden mid-animation never fire animationend.
      const timer = setTimeout(stop, 920);
      fxStops.set(node, stop);
      node.addEventListener('animationend', onEnd);
      node.dataset.fx = name;
    });
  }

  function findByData(boxId, sel, key, val) {
    const box = el(boxId);
    if (!box || !val) return null;
    return Array.from(box.querySelectorAll(sel)).find(function (n) { return n.dataset[key] === val; }) || null;
  }

  function projCart(id) { return findByData('proj-list', '.proj-cart', 'projId', id); }
  function chatCart(id) { return findByData('chat-list', '.chat-card', 'chatId', id); }
  function memCard(id) { return findByData('mem-list-body', '.mem-card', 'memId', id); }

  function switchProjectFilter(nextFilter) {
    const prev = state.projectFilter;
    state.projectFilter = nextFilter;
    renderProjects();
    if (prev === nextFilter) return;
    playFx(projCart(prev), 'unseat');
    playFx(projCart(nextFilter), 'slot');
  }

  // Memory-card access lamp + visible data-beam: 'read' = recalled (green), 'write' = saved (amber).
  function memAccess(kind) {
    playFx(el('mc-nav'), 'mem-' + kind);
    playFx(el('mc-bank'), 'mem-' + kind);
    playFx(el('mem-beam-lane'), 'beam-' + kind);
  }

  // ---- UI Scaling (matches web_ui.hpp v4.1 1440p AUTO 135% logic!) ----
  function computeUiScale(pref, vw, vh) {
    let eff = 1.0;
    if (!pref || pref === 'auto') {
      if (vw <= 1600) eff = 1.0;
      else if (vw <= 2050) eff = 1.15;
      else if (vw <= 2600) eff = 1.35;
      else eff = 1.50;
      const maxByH = Math.max(1.0, vh / 880);
      eff = Math.min(eff, maxByH);
    } else {
      const parsed = parseFloat(pref);
      eff = Number.isFinite(parsed) ? Math.min(2.0, Math.max(0.85, parsed)) : 1.0;
    }
    return Math.round(eff * 100) / 100;
  }

  function applyUiScale() {
    const eff = computeUiScale(state.uiScale, window.innerWidth || 1440, window.innerHeight || 900);
    const app = el('app-shell');
    if (app) {
      app.style.zoom = String(eff);
      app.style.width = (100 / eff) + 'vw';
      app.style.height = (100 / eff) + 'vh';
    }
    const pct = Math.round(eff * 100) + '%';
    const btn = el('btn-scale-toggle');
    if (btn) btn.textContent = state.uiScale === 'auto' ? ('AUTO ' + pct) : pct;
  }

  function cycleUiScale() {
    const idx = SCALE_CYCLE.indexOf(state.uiScale);
    state.uiScale = SCALE_CYCLE[(idx + 1) % SCALE_CYCLE.length];
    try { localStorage.setItem(SCALE_KEY, state.uiScale); } catch (_) {}
    applyUiScale();
    const eff = computeUiScale(state.uiScale, window.innerWidth || 1440, window.innerHeight || 900);
    setStatus('UI Scale: ' + (state.uiScale === 'auto' ? 'AUTO ' : '') + Math.round(eff * 100) + '%', false, 3000);
  }

  function setStatus(msg, isErr, holdMs) {
    const now = Date.now();
    if (holdMs && holdMs > 0) state.statusHoldUntil = now + holdMs;
    else if (now < state.statusHoldUntil) return;
    const node = el('status-msg');
    if (!node) return;
    node.textContent = msg;
    node.className = isErr ? 'toast err' : 'toast';
    clearTimeout(state.statusTimer);
    state.statusTimer = null;
    if (holdMs > 0) {
      state.statusTimer = setTimeout(function () {
        node.textContent = '';
        node.className = 'toast';
        state.statusTimer = null;
      }, holdMs);
    }
  }

  function fmtTimeShort(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    const now = new Date();
    if (
      d.getFullYear() === now.getFullYear() &&
      d.getMonth() === now.getMonth() &&
      d.getDate() === now.getDate()
    ) {
      return String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
    }
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    return d.getDate() + ' ' + months[d.getMonth()];
  }

  function fmtK(tokens) {
    const n = Math.max(0, Number(tokens || 0));
    if (n >= 1000) return Math.max(1, Math.round(n / 1000)) + 'K';
    return String(Math.round(n));
  }

  function loadDraftsMap() {
    try {
      const raw = localStorage.getItem(DRAFTS_KEY);
      if (!raw) return {};
      const obj = JSON.parse(raw);
      return (obj && typeof obj === 'object') ? obj : {};
    } catch (_) {
      return {};
    }
  }

  function saveDraftForChat(chatId, content, attachments) {
    if (!chatId) return;
    try {
      const map = loadDraftsMap();
      const txt = String(content || '');
      const atts = Array.isArray(attachments) ? attachments : [];
      if (!txt && atts.length === 0) {
        delete map[chatId];
      } else {
        map[chatId] = { content: txt, attachments: atts };
      }
      localStorage.setItem(DRAFTS_KEY, JSON.stringify(map));
    } catch (_) {}
  }

  function getDraftForChat(chatId) {
    if (!chatId) return null;
    const map = loadDraftsMap();
    const d = map[chatId];
    return (d && typeof d === 'object') ? d : null;
  }

  function clearDraftForChat(chatId) {
    if (!chatId) return;
    saveDraftForChat(chatId, '', []);
  }

  function disarmRewind() {
    if (state.armedRewind && state.armedRewind.timer) {
      clearTimeout(state.armedRewind.timer);
    }
    const prev = state.armedRewind;
    state.armedRewind = null;
    if (prev && prev.msgId) {
      const btn = document.querySelector('button.js-msg-rewind[data-msg-id="' + prev.msgId + '"]');
      if (btn) {
        btn.classList.remove('rewind-armed');
        btn.textContent = '[REWIND]';
        btn.title = 'Rewind to this prompt and edit';
      }
    }
  }

  function formatRewindArmedLabel(preview) {
    const mc = Number(preview.messages || 0);
    const mem = Number(preview.memories || 0);
    const msgWord = mc === 1 ? 'MSG' : 'MSGS';
    const memPart = mem > 0 ? (' + ' + mem + (mem === 1 ? ' MEMORY' : ' MEMORIES')) : '';
    return 'REWIND ' + mc + ' ' + msgWord + memPart + '?';
  }

  function armRewindButton(chatId, msgId, preview) {
    disarmRewind();
    const btn = document.querySelector('button.js-msg-rewind[data-msg-id="' + msgId + '"]');
    if (btn) {
      btn.classList.add('rewind-armed');
      btn.textContent = formatRewindArmedLabel(preview);
      const rest = Number(preview.restored || 0);
      btn.title = rest > 0
        ? ('Click again to rewind (restores ' + rest + (rest === 1 ? ' replaced note)' : ' replaced notes)'))
        : 'Click again to rewind';
    }
    const timer = setTimeout(disarmRewind, 3500);
    state.armedRewind = {
      chatId: chatId,
      msgId: msgId,
      plan: String(preview.plan || ''),
      messages: Number(preview.messages || 0),
      memories: Number(preview.memories || 0),
      restored: Number(preview.restored || 0),
      timer: timer
    };
  }

  function estimateChatTokens() {
    let lastPrompt = 0;
    let totalChars = 0;
    for (const m of state.messages) {
      if (m.prompt_tokens && m.prompt_tokens > lastPrompt) lastPrompt = m.prompt_tokens;
      totalChars += (m.content || '').length + (m.reasoning_content || '').length;
    }
    if (lastPrompt > 0) return lastPrompt;
    return Math.max(0, Math.round(totalChars / 4));
  }

  function updateEngineNavLinks(baseUrl) {
    const clean = String(baseUrl || 'http://127.0.0.1:4481').replace(/\/+$/, '');
    state.engineUrl = clean;
    let portLabel = '';
    try {
      const u = new URL(clean);
      portLabel = u.port ? (':' + u.port) : '';
    } catch (_) {}
    const c = el('nav-console');
    const m2 = el('nav-monitor2');
    const lc = el('nav-living');
    const st = el('nav-settings');
    if (c) { c.href = clean + '/#console'; c.textContent = ''; c.innerHTML = '<span class="tab-pip"></span>CONSOLE' + (portLabel ? ' (' + portLabel + ')' : ''); }
    if (m2) m2.href = clean + '/?mode=monitor2';
    if (lc) lc.href = clean + '/#living';
    if (st) st.href = clean + '/#settings';
  }

  // ---- Auto-scroll ----
  function renderAutoScrollBtn() {
    const b = el('btn-autoscroll');
    if (!b) return;
    const show = !state.autoScroll || state.autoScrollPaused;
    b.hidden = !show;
    if (show) {
      b.className = 'ctl-btn autoscroll-btn paused';
      b.textContent = '↓ LATEST';
    }
  }

  function applyAutoScroll() {
    const scroller = el('chat-scroll');
    if (!scroller || !state.autoScroll || state.autoScrollPaused) return;
    scroller.scrollTop = scroller.scrollHeight;
  }

  function toggleAutoScroll() {
    state.autoScroll = true;
    state.autoScrollPaused = false;
    try { localStorage.setItem(AUTOSCROLL_KEY, '1'); } catch (_) {}
    renderAutoScrollBtn();
    applyAutoScroll();
  }

  function applyReadingFont() {
    const app = el('app-shell');
    if (app) app.classList.toggle('font-sans', state.readingFont === 'sans');
    const btn = el('btn-font-toggle');
    if (btn) btn.textContent = 'FONT: ' + state.readingFont.toUpperCase();
  }

  function applyChatSize() {
    const crt = el('crt-screen');
    if (crt) crt.dataset.chatSize = state.chatSize;
    const btn = el('btn-chat-size');
    if (btn) btn.textContent = 'TEXT: ' + state.chatSize.toUpperCase();
    const seg = el('settings-chat-size-seg');
    if (seg) {
      seg.querySelectorAll('button[data-chat-size-opt]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.chatSizeOpt === state.chatSize);
      });
    }
  }

  function setChatSize(sz, announce) {
    if (!CHAT_SIZE_CYCLE.includes(sz)) return;
    state.chatSize = sz;
    try { localStorage.setItem(CHAT_SIZE_KEY, sz); } catch (_) {}
    applyChatSize();
    if (announce) setStatus('Chat text size: ' + sz.toUpperCase(), false, 1800);
  }

  function estimatePromptTokens(text) {
    const s = String(text || '');
    return s.length ? Math.max(1, Math.floor((s.length + 3) / 4)) : 0;
  }

  function updateSysPromptStats() {
    const gInp = el('sys-global-input');
    const gStats = el('sys-global-stats');
    if (gInp && gStats) {
      const len = gInp.value.length;
      gStats.textContent = '~' + estimatePromptTokens(gInp.value) + ' tokens · ' + len + ' chars';
    }
    const cInp = el('sys-prompt-input');
    const cStats = el('sys-chat-stats');
    if (cInp && cStats) {
      const len = cInp.value.length;
      cStats.textContent = '~' + estimatePromptTokens(cInp.value) + ' tokens · ' + len + ' chars';
    }
  }

  function renderSystemPromptUi() {
    const isCustom = !!(state.sysPromptSettings && state.sysPromptSettings.is_custom);
    const label = isCustom ? 'CUSTOM' : 'DEFAULT';
    const cls = isCustom ? 'mcp-badge warn' : 'mcp-badge';
    const sBadge = el('settings-sys-badge');
    if (sBadge) {
      sBadge.textContent = label;
      sBadge.className = cls;
    }
    const gBadge = el('sys-global-badge');
    if (gBadge) {
      gBadge.textContent = label;
      gBadge.className = cls;
    }
    updateSysPromptStats();
  }

  async function loadSystemPromptSettings(syncTextarea) {
    try {
      const data = await apiJson('/api/settings/system-prompt');
      if (data && typeof data === 'object') {
        state.sysPromptSettings = data;
        const gInp = el('sys-global-input');
        if (gInp && (syncTextarea || gInp !== document.activeElement)) {
          gInp.value = String(data.effective_prompt || data.default_prompt || '');
        }
        renderSystemPromptUi();
      }
    } catch (_) {}
  }

  function switchSysModalTab(tab) {
    const nextTab = tab === 'chat' ? 'chat' : 'global';
    state.sysModalTab = nextTab;
    const modal = el('sys-prompt-modal');
    if (modal) {
      modal.querySelectorAll('button[data-sys-tab]').forEach(function (b) {
        const active = b.dataset.sysTab === nextTab;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', active ? 'true' : 'false');
      });
    }
    const pGlobal = el('sys-tab-global');
    const pChat = el('sys-tab-chat');
    if (pGlobal) pGlobal.hidden = nextTab !== 'global';
    if (pChat) pChat.hidden = nextTab !== 'chat';
    updateSysPromptStats();
    const target = nextTab === 'global' ? el('sys-global-input') : el('sys-prompt-input');
    if (target) target.focus();
  }

  function openSysPromptModal(tab) {
    const modal = el('sys-prompt-modal');
    if (!modal) return;
    const cInp = el('sys-prompt-input');
    if (cInp) cInp.value = (state.activeChat && state.activeChat.system_prompt) || '';
    const gInp = el('sys-global-input');
    if (gInp && state.sysPromptSettings && state.sysPromptSettings.effective_prompt) {
      gInp.value = String(state.sysPromptSettings.effective_prompt);
    }
    modal.hidden = false;
    switchSysModalTab(tab || 'global');
    loadSystemPromptSettings(true);
  }

  function closeSysPromptModal() {
    const modal = el('sys-prompt-modal');
    if (modal) modal.hidden = true;
    const drawer = el('sys-drawer');
    if (drawer) drawer.hidden = true;
  }

  function applyRailState() {
    const main = el('studio-main');
    if (main) {
      main.classList.toggle('rail-collapsed', state.railCollapsed);
      main.classList.toggle('mem-collapsed', state.memCollapsed);
    }
    const btn = el('btn-toggle-rail');
    if (btn) btn.textContent = state.railCollapsed ? '◨ RAIL' : '◧ RAIL';
    renderRuntimeCountdown();
    renderLiveHud();
  }

  function revokeTrackedBlobUrls() {
    for (const u of state.blobUrls) {
      try { URL.revokeObjectURL(u); } catch (_) {}
    }
    state.blobUrls.clear();
    state.lightboxBlobUrl = null;
  }

  function currentMemoryProjectId() {
    if (state.activeChat && state.activeChat.project_id) return state.activeChat.project_id;
    if (state.projectFilter && state.projectFilter !== 'all' && state.projectFilter !== 'free') return state.projectFilter;
    return null;
  }

  async function loadProjects() {
    try {
      const data = await apiJson('/api/projects');
      state.projects = Array.isArray(data.projects) ? data.projects : [];
      renderProjects();
    } catch (_) {}
  }

  function renderProjects() {
    const fbar = el('proj-filter-bar');
    if (fbar) {
      fbar.querySelectorAll('button[data-proj-filter]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.projFilter === state.projectFilter);
      });
    }
    const box = el('proj-list');
    if (!box) return;
    box.innerHTML = state.projects.map(function (p) {
      const isAct = state.projectFilter === p.id;
      const mCnt = Number(p.memory_count || 0);
      const propCnt = Number(p.proposed_count || 0);
      return (
        '<div class="proj-cart' + (isAct ? ' active' : '') + '" data-proj-id="' + R.escHtml(p.id) + '" role="listitem">' +
          '<div class="cart-sheen-clip" aria-hidden="true"><div class="cart-sheen"></div></div>' +
          '<div class="proj-cart-main">' +
            '<span class="cart-latch" aria-hidden="true"></span>' +
            '<span class="proj-cart-name" title="' + R.escHtml(p.name) + '">' + R.escHtml(p.name) + '</span>' +
            '<span class="proj-mem-cnt' + (propCnt > 0 ? ' prop' : '') + '" title="Active / proposed memories">' + mCnt + (propCnt > 0 ? ('+' + propCnt) : '') + '</span>' +
          '</div>' +
          '<button type="button" class="proj-del-btn" data-proj-del="' + R.escHtml(p.id) + '" title="Delete project (keeps chats)">×</button>' +
          '<span class="cart-pcb-pins" aria-hidden="true"></span>' +
          '<span class="cart-spark s1" aria-hidden="true"></span><span class="cart-spark s2" aria-hidden="true"></span>' +
          '<span class="cart-spark s3" aria-hidden="true"></span><span class="cart-spark s4" aria-hidden="true"></span>' +
          '<span class="cart-spark s5" aria-hidden="true"></span><span class="cart-spark s6" aria-hidden="true"></span>' +
          '<span class="cart-spark s7" aria-hidden="true"></span><span class="cart-spark s8" aria-hidden="true"></span>' +
        '</div>'
      );
    }).join('');
  }

  async function loadMemories() {
    const pid = currentMemoryProjectId();
    const scopeLbl = el('mem-scope-lbl');
    if (scopeLbl) {
      if (pid) {
        const p = state.projects.find(function (x) { return x.id === pid; });
        scopeLbl.textContent = p ? p.name : 'Project';
      } else {
        scopeLbl.textContent = 'No project';
      }
    }
    const url = '/api/memories?project_id=' + encodeURIComponent(pid || 'free');
    try {
      const data = await apiJson(url);
      state.memories = Array.isArray(data.memories) ? data.memories : [];
      renderMemories();
    } catch (_) {}
  }

  function tierTooltip(m) {
    const t = String((m && m.tier) || 'C').toUpperCase();
    if (t === 'A') return 'Saved from your instruction or official docs';
    if (t === 'B') return 'Confirmed by two sources';
    if (t === 'D') return 'Blocked: may contain a secret or unsafe instructions';
    return 'Only one source. Please check.';
  }

  function memoryBadgeLabel(m) {
    if (!m) return '';
    if (m.status === 'conflict_review') return 'CONFLICT';
    if (m.status === 'proposed') return 'REVIEW';
    if (m.status === 'stale') return 'STALE';
    if (m.badge && m.badge.indexOf('NEW') >= 0) return 'NEW';
    return '';
  }

  function isMemSectionCollapsed(secKey, count) {
    if (Object.prototype.hasOwnProperty.call(state.memSecCollapsed, secKey)) {
      return !!state.memSecCollapsed[secKey];
    }
    if (secKey === 'web') return count > 5;
    return false;
  }

  function saveMemSectionCollapsed() {
    try { localStorage.setItem(MEM_SEC_KEY, JSON.stringify(state.memSecCollapsed)); } catch (_) {}
  }

  function safeHttpUrl(raw) {
    const u = String(raw || '').trim();
    return /^https?:\/\//i.test(u) ? u : '';
  }

  function renderMemoryCard(m) {
    const isWeb = m.bank === 'web_l4b';
    const isProp = m.status === 'proposed';
    const isConflict = m.status === 'conflict_review';
    const isStale = m.status === 'stale';
    const isReview = isProp || isConflict;
    const isExpanded = state.expandedMemIds.has(m.id);
    const isArmed = state.armedMemDeleteId === m.id;
    const cls = 'mem-card'
      + (m.pinned ? ' pinned' : '')
      + (isWeb ? ' web' : '')
      + (isProp ? ' proposed' : '')
      + (isConflict ? ' conflict' : '')
      + (isStale ? ' stale' : '')
      + (isExpanded ? ' is-expanded' : '');
    const badgeCls = isConflict ? 'conflict' : (isProp ? 'prop' : (isStale ? 'stale' : (m.badge && m.badge.indexOf('NEW') >= 0 ? 'auto' : '')));
    const badgeTxt = memoryBadgeLabel(m);
    const tipTxt = tierTooltip(m) + (m.reason ? (' — ' + m.reason) : '');
    const badgeHtml = badgeTxt
      ? '<span class="mem-badge ' + badgeCls + '" title="' + R.escHtml(tipTxt) + '">' + R.escHtml(badgeTxt) + '</span>'
      : '';

    const metaParts = [];
    const safeSrc = safeHttpUrl(m.source_url);
    if (safeSrc) {
      metaParts.push('<a href="' + R.escHtml(safeSrc) + '" target="_blank" rel="noopener noreferrer">' + R.escHtml(m.source_domain || safeSrc) + '</a>');
    } else if (m.source_domain) {
      metaParts.push(R.escHtml(m.source_domain));
    }
    if (m.ttl_days) metaParts.push('TTL ' + R.escHtml(String(m.ttl_days)) + 'd');
    metaParts.push(R.escHtml(tierTooltip(m)));
    if (m.reason) metaParts.push(R.escHtml(m.reason));
    const metaHtml = '<div class="mem-card-meta">' + metaParts.join(' · ') + '</div>';

    if (isReview) {
      const revBtns = isConflict
        ? '<button type="button" class="cc-btn pin-on" data-mem-act="use-new" data-mem-id="' + R.escHtml(m.id) + '">USE NEW</button>' +
          '<button type="button" class="cc-btn" data-mem-act="keep-old" data-mem-id="' + R.escHtml(m.id) + '">KEEP OLD</button>'
        : '<button type="button" class="cc-btn pin-on" data-mem-act="approve" data-mem-id="' + R.escHtml(m.id) + '">✓ SAVE</button>' +
          '<button type="button" class="cc-btn" data-mem-act="drop" data-mem-id="' + R.escHtml(m.id) + '">× DROP</button>';
      return (
        '<div class="' + cls + '" data-mem-id="' + R.escHtml(m.id) + '" title="Click to expand details">' +
          '<div class="mem-card-top">' +
            '<div class="mem-card-title" title="' + R.escHtml(m.title) + '">' + R.escHtml(m.title) + '</div>' +
            badgeHtml +
          '</div>' +
          '<div class="mem-card-txt">' + R.escHtml(m.content) + '</div>' +
          metaHtml +
          '<div class="mem-card-actions">' + revBtns + '</div>' +
        '</div>'
      );
    }

    const inlineActs = [];
    if (!isWeb) {
      inlineActs.push(
        '<button type="button" class="cc-btn' + (m.pinned ? ' pin-on' : '') + '" data-mem-act="pin" data-mem-id="' + R.escHtml(m.id) + '" title="' + (m.pinned ? 'Unpin memory' : 'Pin memory') + '">' + (m.pinned ? 'UNPIN' : 'PIN') + '</button>'
      );
    }
    if (m.badge && m.badge.indexOf('NEW') >= 0) {
      inlineActs.push(
        '<button type="button" class="cc-btn" data-mem-act="undo" data-mem-id="' + R.escHtml(m.id) + '" title="Undo auto-saved memory">UNDO</button>'
      );
    }
    inlineActs.push(
      '<button type="button" class="cc-btn' + (isArmed ? ' del-armed' : '') + '" data-mem-act="delete" data-mem-id="' + R.escHtml(m.id) + '" title="' + R.escHtml(isArmed ? 'Click again to confirm delete' : 'Delete memory') + '">' + (isArmed ? 'SURE?' : 'DEL') + '</button>'
    );

    return (
      '<div class="' + cls + '" data-mem-id="' + R.escHtml(m.id) + '" title="Click to expand details">' +
        '<div class="mem-card-top">' +
          badgeHtml +
          '<div class="mem-card-title" title="' + R.escHtml(m.title) + '">' + R.escHtml(m.title) + '</div>' +
          '<div class="mem-card-acts-inline">' + inlineActs.join('') + '</div>' +
        '</div>' +
        '<div class="mem-card-txt">' + R.escHtml(m.content) + '</div>' +
        metaHtml +
      '</div>'
    );
  }

  function renderMemSection(secKey, label, extraCls, items, bodyHtml) {
    const collapsed = isMemSectionCollapsed(secKey, items.length);
    return (
      '<div class="mem-section" data-mem-sec="' + secKey + '">' +
        '<button type="button" class="mem-sec-hd ' + extraCls + '" data-mem-sec-toggle="' + secKey + '" aria-expanded="' + (collapsed ? 'false' : 'true') + '">' +
          '<span>' + R.escHtml(label) + ' (' + items.length + ')</span>' +
          '<span class="mem-sec-glyph">' + (collapsed ? '▸' : '▾') + '</span>' +
        '</button>' +
        (collapsed ? '' : bodyHtml) +
      '</div>'
    );
  }

  function renderMemories() {
    const body = el('mem-list-body');
    const navBadge = el('mem-nav-badge');
    const review = state.memories.filter(function (m) { return m.status === 'proposed' || m.status === 'conflict_review'; });
    const pinned = state.memories.filter(function (m) { return m.bank === 'project_l3' && (m.status === 'active' || m.status === 'stale') && !!m.pinned; });
    const l3 = state.memories.filter(function (m) { return m.bank === 'project_l3' && (m.status === 'active' || m.status === 'stale') && !m.pinned; });
    const web = state.memories.filter(function (m) { return m.bank === 'web_l4b' && (m.status === 'active' || m.status === 'stale'); });

    if (navBadge) {
      const totalActive = pinned.length + l3.length + web.length;
      navBadge.textContent = review.length > 0 ? (totalActive + '+' + review.length) : String(totalActive);
      navBadge.className = 'mem-nav-badge' + (review.length > 0 ? ' prop' : '');
    }
    if (!body) return;
    if (review.length === 0 && pinned.length === 0 && l3.length === 0 && web.length === 0) {
      body.innerHTML =
        '<div class="mem-empty">' +
          '<div class="mem-empty-title">No notes yet</div>' +
        '</div>';
      return;
    }

    const sections = [];
    if (review.length > 0) {
      const shown = state.reviewShowAll ? review : review.slice(0, 3);
      const hiddenCount = review.length - shown.length;
      const moreBtn = review.length > 3
        ? '<button type="button" class="mem-more-btn" data-mem-review-more="1">' +
            (state.reviewShowAll ? 'SHOW LESS' : ('+' + hiddenCount + ' MORE')) +
          '</button>'
        : '';
      sections.push(renderMemSection('review', 'REVIEW', 'prop', review, shown.map(renderMemoryCard).join('') + moreBtn));
    }
    if (pinned.length > 0) {
      sections.push(renderMemSection('pinned', 'PINNED', 'pin', pinned, pinned.map(renderMemoryCard).join('')));
    }
    if (l3.length > 0) {
      sections.push(renderMemSection('l3', 'PROJECT · L3', '', l3, l3.map(renderMemoryCard).join('')));
    }
    if (web.length > 0) {
      sections.push(renderMemSection('web', 'WEB DOCS · L4b', 'web', web, web.map(renderMemoryCard).join('')));
    }
    body.innerHTML = sections.join('');
  }

  // ---- API Helpers ----
  async function apiJson(url, opts) {
    const resp = await fetch(url, Object.assign({ cache: 'no-store' }, opts || {}));
    const data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) {
      throw new Error(data.error || ('HTTP ' + resp.status));
    }
    return data;
  }

  // ---- Engine Status (30s idle / boot / turn-end ONLY) & Pure-CPU Live Telemetry HUD (500ms busy / 3s idle) ----
  function fmtHudCount(tokens) {
    const n = Math.max(0, Number(tokens || 0));
    if (n >= 100000) return Math.round(n / 1000) + 'K';
    if (n >= 1000) return (n / 1000).toFixed(1).replace(/\.0$/, '') + 'K';
    return String(Math.round(n));
  }

  function fmtTtft(ms) {
    if (ms === null || ms === undefined || !Number.isFinite(Number(ms)) || Number(ms) < 0) return '—';
    const v = Number(ms);
    if (v < 1000) return Math.round(v) + 'ms';
    return (v / 1000).toFixed(1) + 's';
  }

  function getLastAssistantMsg() {
    for (let i = state.messages.length - 1; i >= 0; i--) {
      const m = state.messages[i];
      if (m && m.role === 'assistant' && !m._streaming) return m;
    }
    return null;
  }

  function hasPriorAssistantMsg() {
    let count = 0;
    for (const m of state.messages) {
      if (m && m.role === 'assistant' && !m._streaming) count++;
    }
    return count > 0;
  }

  function syncHudTickTimer(needsTick) {
    if (needsTick && !state.hudTickTimer) {
      state.hudTickTimer = setInterval(renderLiveHud, 250);
    } else if (!needsTick && state.hudTickTimer) {
      clearInterval(state.hudTickTimer);
      state.hudTickTimer = null;
    }
  }

  function renderEngineStatus() {
    const st = state.engineStatus;
    const live = state.engineLive;
    const pill = el('engine-status-pill');
    const led = el('engine-led');
    const txt = el('engine-pill-txt');
    const abortBtn = el('btn-abort-engine');
    const thinkBtn = el('btn-force-think');

    const isOffline = state.liveFailCount >= 3 || (!state.hasSeenEngineOnline && (!st || !st.online) && (!live || !live.online));
    if (isOffline) {
      if (pill) pill.className = 'sys-pill off';
      if (led) led.className = 'led r';
      if (txt) txt.textContent = 'ENGINE: OFFLINE';
    } else {
      const isAct = !!(state.streaming || state.engineBusy);
      if (pill) pill.className = 'sys-pill live' + (isAct ? ' is-active' : '');
      if (led) led.className = isAct ? 'led a' : 'led g';
      const rawModel = String((st && st.model_id) || 'megaslot');
      const shortModel = (rawModel.length > 22 ? rawModel.slice(0, 22) : rawModel).replace(/[-_\s]+$/, '');
      if (txt) txt.textContent = shortModel;
    }

    if (!isOffline && !state.engineWasOnline) playFx(led, 'led-settle');
    state.engineWasOnline = !isOffline;

    const canCtl = !!state.streaming;
    if (abortBtn) {
      abortBtn.disabled = !canCtl;
      abortBtn.hidden = !canCtl;
    }
    if (thinkBtn) {
      thinkBtn.disabled = !canCtl;
      thinkBtn.hidden = !canCtl;
    }
  }

  function resolveHudPhase(live) {
    const isOffline = state.liveFailCount >= 3 || (!state.hasSeenEngineOnline && live && live.online === false);
    if (isOffline) {
      state.lastHudSeq = null;
      state.lastHudPhaseRank = 0;
      return 'offline';
    }
    if (state.activeToolCount > 0) return 'web';
    if (live && live.own_queued) {
      if (!state.queueWaitStartMs) state.queueWaitStartMs = performance.now();
      return 'queued';
    }
    state.queueWaitStartMs = 0;

    const engBusy = !!(live && live.busy && live.client !== 'megaslot-studio-titler');
    if (!engBusy && !state.streaming) {
      state.lastHudSeq = null;
      state.lastHudPhaseRank = 0;
      return 'idle';
    }

    const rawEngPhase = engBusy ? String(live.phase || 'prefill').toLowerCase() : 'idle';
    const normEngPhase = (rawEngPhase === 'think' || rawEngPhase === 'reasoning')
      ? 'thinking'
      : ((rawEngPhase === 'decode' || rawEngPhase === 'answer' || rawEngPhase === 'streaming') ? 'decoding' : rawEngPhase);
    const engRank = PHASE_RANK[normEngPhase] !== undefined ? PHASE_RANK[normEngPhase] : (engBusy ? PHASE_RANK.prefill : 0);

    if (engBusy && live.seq !== null && live.seq !== undefined) {
      if (state.lastHudSeq !== live.seq) {
        state.lastHudSeq = live.seq;
        state.lastHudPhaseRank = 0;
      }
    }

    const sseRank = (state.streaming && PHASE_RANK[state.ssePhase] !== undefined) ? PHASE_RANK[state.ssePhase] : 0;
    let chosenRank = Math.max(engRank, sseRank);
    if (engBusy && live.seq !== null && live.seq === state.lastHudSeq) {
      chosenRank = Math.max(chosenRank, state.lastHudPhaseRank);
    }
    state.lastHudPhaseRank = chosenRank;

    if (chosenRank >= PHASE_RANK.decoding) return 'decoding';
    if (chosenRank === PHASE_RANK.thinking) return 'thinking';
    if (chosenRank === PHASE_RANK.prefill) return 'prefill';
    if (chosenRank === PHASE_RANK.queued) return 'queued';
    return 'idle';
  }

  function renderLiveHud() {
    const hud = el('live-hud');
    const led = el('hud-led');
    const phaseLbl = el('hud-phase-lbl');
    const heroVal = el('hud-hero-val');
    const heroUnit = el('hud-hero-unit');
    const ttftEl = el('hud-ttft');
    const mtpEl = el('hud-mtp');
    const fillEl = el('hud-phase-fill');
    const metaEl = el('hud-phase-meta');
    const ctxFill = el('hud-ctx-fill');
    const ctxTxt = el('hud-ctx-txt');
    const cacheBadge = el('hud-cache-badge');
    const gpuStrip = el('hud-gpu-strip');
    const miniHud = el('top-mini-hud');

    const live = state.engineLive || {};
    const phase = resolveHudPhase(live);
    syncHudTickTimer(phase === 'web' || phase === 'queued');

    if (hud) hud.classList.toggle('is-dim', state.liveFailCount >= 2 && state.liveFailCount < 3);

    const isOwnTurn = state.streaming || (live.busy && live.client === 'megaslot-studio');
    const liveThinkTok = (state.streaming && state.lastTurnThinkTokens > 0)
      ? Math.max(state.lastTurnThinkTokens, Number(live.think_tokens || 0))
      : Number(live.think_tokens || 0);
    const liveAnsTok = (state.streaming && state.lastTurnAnswerTokens > 0)
      ? Math.max(state.lastTurnAnswerTokens, Number(live.answer_tokens || 0))
      : Number(live.answer_tokens || 0);

    let ledCls = 'led g';
    let lblTxt = 'ENGINE';
    let phaseCls = '';
    let heroTxt = 'READY';
    let heroCls = 'ready';
    let unitTxt = '';
    let fillPct = 0;
    let fillIndet = false;
    let metaTxt = '';
    let miniTxt = 'READY';
    let miniCls = 'sys-pill top-mini-hud';

    if (phase === 'offline') {
      ledCls = 'led r';
      lblTxt = 'OFFLINE';
      phaseCls = 'p-offline';
      heroTxt = '—';
      heroCls = 'p-offline';
      metaTxt = 'NO LINK';
      miniTxt = 'OFFLINE';
      miniCls += ' is-off';
    } else if (phase === 'web') {
      ledCls = 'led b';
      lblTxt = 'WEB SEARCH';
      phaseCls = 'p-web';
      const elapsedS = state.activeToolStartMs > 0 ? ((performance.now() - state.activeToolStartMs) / 1000) : 0;
      heroTxt = elapsedS.toFixed(1) + 's';
      heroCls = 'p-web';
      unitTxt = 'tool';
      fillIndet = true;
      metaTxt = String(state.activeToolProvider || 'WEB').toUpperCase();
      miniTxt = 'WEB SEARCH';
      miniCls += ' is-busy';
    } else if (phase === 'queued') {
      ledCls = 'led a';
      const qDepth = Math.max(1, Number(live.queue_depth || 1));
      lblTxt = 'QUEUED · ' + qDepth + ' WAITING';
      phaseCls = 'p-queued';
      const waitS = state.queueWaitStartMs > 0 ? ((performance.now() - state.queueWaitStartMs) / 1000) : 0;
      heroTxt = waitS.toFixed(1) + 's';
      heroCls = 'p-queued';
      unitTxt = 'wait';
      fillIndet = true;
      const holderCli = live.client ? String(live.client) : '';
      const holderPh = live.phase ? String(live.phase).toUpperCase() : '';
      metaTxt = holderCli && holderPh ? (holderCli + ' · ' + holderPh) : (holderCli || holderPh);
      miniTxt = 'QUEUED · ' + qDepth;
      miniCls += ' is-warn';
    } else if (phase === 'prefill') {
      ledCls = 'led b';
      const pPct = live.prefill_pct !== null && live.prefill_pct !== undefined ? Math.min(99, Math.max(0, Number(live.prefill_pct))) : null;
      lblTxt = pPct !== null ? ('PREFILL ' + Math.round(pPct) + '%') : 'PREFILL';
      phaseCls = 'p-prefill';
      const uncached = live.prefill_total !== null && live.prefill_total !== undefined
        ? Number(live.prefill_total)
        : (live.prompt_tokens !== null && live.prompt_tokens !== undefined
          ? Math.max(0, Number(live.prompt_tokens) - Number(live.prefix_hit || 0))
          : 0);
      const pTps = Number(live.prefill_tps || 0);
      if (uncached >= 512 && pTps > 0) {
        heroTxt = Math.round(pTps).toLocaleString('en-US');
        unitTxt = 'tok/s';
      } else {
        heroTxt = '—';
        unitTxt = '';
      }
      heroCls = 'p-prefill';
      fillPct = pPct !== null ? pPct : 0;
      fillIndet = pPct === null;
      const mBits = [];
      if (live.prefill_done !== null && live.prefill_done !== undefined && Number(live.prefill_total || 0) > 0) {
        mBits.push(fmtHudCount(live.prefill_done) + '/' + fmtHudCount(live.prefill_total));
      }
      if (live.prefill_eta_s !== null && live.prefill_eta_s !== undefined && Number(live.prefill_eta_s) > 0) {
        mBits.push(Number(live.prefill_eta_s).toFixed(1) + 's');
      }
      metaTxt = mBits.join(' · ');
      miniTxt = lblTxt;
      miniCls += ' is-busy';
    } else if (phase === 'thinking') {
      ledCls = 'led a';
      lblTxt = liveThinkTok > 0 ? ('THINKING · ' + liveThinkTok + 't') : 'THINKING';
      phaseCls = 'p-thinking';
      const dTps = Number(live.decode_tps || 0);
      if (dTps > 0) {
        heroTxt = dTps.toFixed(1);
        unitTxt = 'tok/s';
      } else {
        heroTxt = '—';
        unitTxt = '';
      }
      heroCls = 'p-thinking';
      const budget = state.selectedEffort === 'low' ? 768 : 0;
      if (budget > 0 && liveThinkTok > 0) {
        const bPct = Math.min(99, (liveThinkTok / budget) * 100);
        fillPct = bPct;
        metaTxt = liveThinkTok + 't · ' + Math.round(bPct) + '%';
      } else {
        fillIndet = true;
        metaTxt = liveThinkTok > 0 ? (liveThinkTok + 't') : 'Starting…';
      }
      miniTxt = dTps > 0 ? (dTps.toFixed(1) + ' t/s') : lblTxt;
      miniCls += ' is-warn';
    } else if (phase === 'decoding') {
      ledCls = 'led g';
      lblTxt = liveAnsTok > 0 ? ('DECODING · ' + liveAnsTok + 't') : 'DECODING';
      phaseCls = 'p-decoding';
      const dTps = Number(live.decode_tps || 0);
      if (dTps > 0) {
        heroTxt = dTps.toFixed(1);
        unitTxt = 'tok/s';
      } else {
        heroTxt = '—';
        unitTxt = '';
      }
      heroCls = 'p-decoding';
      fillIndet = true;
      metaTxt = liveAnsTok > 0 ? (liveAnsTok + 't') : 'Streaming…';
      miniTxt = dTps > 0 ? (dTps.toFixed(1) + ' t/s') : lblTxt;
      miniCls += ' is-busy';
    }

    if (led) led.className = ledCls;
    if (phaseLbl) {
      phaseLbl.textContent = lblTxt;
      phaseLbl.className = 'hud-phase-lbl' + (phaseCls ? (' ' + phaseCls) : '');
    }
    if (heroVal) {
      heroVal.textContent = heroTxt;
      heroVal.className = 'hud-hero-val' + (heroCls ? (' ' + heroCls) : '');
    }
    if (heroUnit) heroUnit.textContent = unitTxt;
    if (ttftEl) ttftEl.textContent = fmtTtft(state.firstDeltaMs);
    if (mtpEl) {
      mtpEl.textContent = (live.mtp_accept_pct !== null && live.mtp_accept_pct !== undefined)
        ? (Number(live.mtp_accept_pct).toFixed(1) + '%')
        : '—';
    }
    if (fillEl) {
      fillEl.className = 'hud-bar-fill' + (phaseCls ? (' ' + phaseCls) : '') + (fillIndet ? ' indeterminate' : '');
      if (!fillIndet) fillEl.style.width = Math.min(99, Math.max(0, fillPct)).toFixed(1) + '%';
      else fillEl.style.width = '100%';
    }
    if (metaEl) metaEl.textContent = metaTxt;

    // #1 CHONK Mood + #6 Nitro VU-Meter & Speed Tiers (subtle speedlines + afterburner flame!)
    updateChonkMood(phase);
    const liveDecTps = (phase === 'thinking' || phase === 'decoding') ? Number(live.decode_tps || 0) : 0;
    const speedTier = liveDecTps >= 240 ? 'hyper' : (liveDecTps >= 180 ? 'turbo' : (liveDecTps > 0 ? 'cruise' : 'idle'));
    if (hud) hud.setAttribute('data-speed', speedTier);
    const speedBadge = el('hud-speed-tier');
    if (speedBadge) {
      const showTier = speedTier === 'turbo' || speedTier === 'hyper';
      speedBadge.hidden = !showTier;
      if (showTier) speedBadge.textContent = speedTier === 'hyper' ? 'HYPER!' : 'TURBO';
    }
    const barTrack = el('hud-bar-track');
    const vuMeter = el('hud-vu-meter');
    const showVu = (phase === 'decoding' || (phase === 'thinking' && state.selectedEffort !== 'low')) && liveDecTps > 0;
    if (barTrack && vuMeter) {
      barTrack.hidden = showVu;
      vuMeter.hidden = !showVu;
      if (showVu) {
        const lit = Math.min(10, Math.max(1, Math.round((liveDecTps / 300) * 10)));
        if (lit - 1 >= state.vuPeakIdx) state.vuPeakIdx = lit - 1;
        clearTimeout(state.vuPeakTimer);
        if (state.vuPeakIdx > lit - 1) {
          state.vuPeakTimer = setTimeout(function () {
            state.vuPeakIdx = Math.max(lit - 1, state.vuPeakIdx - 1);
            renderLiveHud();
          }, 420);
        }
        vuMeter.querySelectorAll('.vu-seg').forEach(function (seg, idx) {
          seg.classList.toggle('on', idx < lit);
          seg.classList.toggle('peak-hold', idx === state.vuPeakIdx && idx >= lit);
        });
      } else {
        state.vuPeakIdx = -1;
      }
    }

    // Row 4: Context gauge (THIS chat's prompt + think + answer; never 0 on idle when messages exist)
    const lastAsst = getLastAssistantMsg();
    const ctxMax = Number(live.ctx_max || (state.engineStatus && state.engineStatus.ctx_max) || 0);
    let ctxUsed = 0;
    if (isOwnTurn && live.prompt_tokens > 0) {
      ctxUsed = Number(live.prompt_tokens) + liveThinkTok + liveAnsTok;
    } else if (lastAsst && Number(lastAsst.prompt_tokens || 0) > 0) {
      ctxUsed = Number(lastAsst.prompt_tokens || 0) + Number(lastAsst.think_tokens || 0) + Number(lastAsst.answer_tokens || 0);
    } else {
      ctxUsed = estimateChatTokens();
    }
    if (ctxUsed > 0 && ctxMax > 0) {
      const cPct = Math.min(100, (ctxUsed / ctxMax) * 100);
      if (ctxFill) {
        ctxFill.style.width = cPct.toFixed(1) + '%';
        ctxFill.className = 'hud-bar-fill ctx' + (cPct >= 90 ? ' crit' : (cPct >= 75 ? ' warn' : ''));
      }
      if (ctxTxt) ctxTxt.textContent = fmtHudCount(ctxUsed) + ' / ' + fmtHudCount(ctxMax);
    } else if (ctxUsed > 0) {
      if (ctxFill) { ctxFill.style.width = '0%'; ctxFill.className = 'hud-bar-fill ctx'; }
      if (ctxTxt) ctxTxt.textContent = fmtHudCount(ctxUsed);
    } else if (ctxMax > 0) {
      if (ctxFill) { ctxFill.style.width = '0%'; ctxFill.className = 'hud-bar-fill ctx'; }
      if (ctxTxt) ctxTxt.textContent = '— / ' + fmtHudCount(ctxMax);
    } else {
      if (ctxFill) { ctxFill.style.width = '0%'; ctxFill.className = 'hud-bar-fill ctx'; }
      if (ctxTxt) ctxTxt.textContent = '—';
    }

    // Row 5: Prefix cache badge
    let cPctVal = null;
    let cReused = 0;
    let cPrompt = 0;
    if (isOwnTurn && live.prefix_hit_pct !== null && live.prefix_hit_pct !== undefined && Number(live.prompt_tokens || 0) > 0) {
      cPctVal = Number(live.prefix_hit_pct);
      cReused = Number(live.prefix_hit || 0);
      cPrompt = Number(live.prompt_tokens || 0);
    } else if (lastAsst && Number(lastAsst.prompt_tokens || 0) > 0) {
      cPrompt = Number(lastAsst.prompt_tokens || 0);
      cReused = Number(lastAsst.cached_tokens || 0);
      cPctVal = (cReused / cPrompt) * 100;
    } else if (live.prefix_hit_pct !== null && live.prefix_hit_pct !== undefined && Number(live.prompt_tokens || 0) > 0) {
      cPctVal = Number(live.prefix_hit_pct);
      cReused = Number(live.prefix_hit || 0);
      cPrompt = Number(live.prompt_tokens || 0);
    }
    if (cacheBadge) {
      if (cPctVal !== null && cPctVal >= 90) {
        cacheBadge.className = 'hud-cache-badge ok';
        cacheBadge.textContent = cPctVal.toFixed(1) + '% HIT · ' + fmtHudCount(cReused) + ' reused';
      } else if (cPctVal !== null && cPctVal > 0) {
        cacheBadge.className = 'hud-cache-badge warn';
        cacheBadge.textContent = 'PARTIAL · ' + Math.round(cPctVal) + '%';
      } else if (cPctVal === 0 && (hasPriorAssistantMsg() || state.messages.length > 2) && cPrompt > 0) {
        cacheBadge.className = 'hud-cache-badge warn';
        cacheBadge.textContent = 'COLD · re-read ' + fmtHudCount(cPrompt);
      } else {
        cacheBadge.className = 'hud-cache-badge muted';
        cacheBadge.textContent = 'NEW';
      }
    }

    // Row 6: GPU mini-strip (fallback gracefully to VRAM XX.XG when no sensor!)
    if (gpuStrip) {
      const hasUtil = live.gpu_util_pct !== null && live.gpu_util_pct !== undefined;
      const hasPwr = live.gpu_power_w !== null && live.gpu_power_w !== undefined;
      const hasHot = live.gpu_temp_hotspot_c !== null && live.gpu_temp_hotspot_c !== undefined;
      const hasEdge = live.gpu_temp_edge_c !== null && live.gpu_temp_edge_c !== undefined;
      const hasVram = live.vram_used_gib !== null && live.vram_used_gib !== undefined;
      const hasAnySensor = hasUtil || hasPwr || hasHot || hasEdge;
      if (hasAnySensor) {
        const gParts = [];
        if (hasUtil) gParts.push('GPU ' + Math.round(Number(live.gpu_util_pct)) + '%');
        if (hasPwr) gParts.push(Math.round(Number(live.gpu_power_w)) + 'W');
        if (hasHot) {
          const hotC = Math.round(Number(live.gpu_temp_hotspot_c));
          const tCls = hotC >= 105 ? ' crit' : (hotC >= 95 ? ' warn' : '');
          gParts.push('<span class="hud-temp' + tCls + '">HOT ' + hotC + '°</span>');
        } else if (hasEdge) {
          gParts.push('EDGE ' + Math.round(Number(live.gpu_temp_edge_c)) + '°');
        }
        if (hasVram) gParts.push(Number(live.vram_used_gib).toFixed(1) + 'G');
        gpuStrip.innerHTML = gParts.join(' · ');
      } else if (hasVram) {
        gpuStrip.textContent = 'VRAM ' + Number(live.vram_used_gib).toFixed(1) + 'G';
      } else {
        gpuStrip.textContent = 'GPU — · VRAM —';
      }
    }

    // #13 Pixel GPU Fan RPM & Thermal LED
    const gpuRow = el('hud-gpu-row');
    if (gpuRow) {
      const fanPct = Number(live.gpu_fan_pct || 0);
      const utilPct = Number(live.gpu_util_pct || 0);
      const hotC = Number(live.gpu_temp_hotspot_c || 0);
      const effFan = fanPct > 0 ? fanPct : (utilPct >= 65 ? 55 : (utilPct >= 15 ? 30 : 0));
      const rpm = effFan >= 70 ? 'high' : (effFan >= 40 ? 'med' : (effFan > 0 ? 'low' : 'off'));
      gpuRow.setAttribute('data-rpm', rpm);
      gpuRow.classList.toggle('is-hot', hotC >= 85);
      gpuRow.classList.toggle('is-warm', hotC >= 65 && hotC < 85);
    }

    // Turbo LEDs: lit only while draft tokens are verifiably being accepted.
    const turboOn = (phase === 'thinking' || phase === 'decoding') &&
      Number(live.mtp_accept_pct || 0) > 0 && Number(live.decode_tps || 0) > 0;
    const turboLeds = el('turbo-leds');
    if (turboLeds) turboLeds.toggleAttribute('data-turbo', turboOn);
    if (miniHud) miniHud.toggleAttribute('data-turbo', turboOn);

    // Mini HUD pill in top bar: visible ONLY when right rail is collapsed!
    if (miniHud) {
      miniHud.hidden = !state.memCollapsed;
      if (state.memCollapsed) {
        miniHud.textContent = miniTxt;
        miniHud.className = miniCls;
      }
    }
  }

  function scheduleLivePoll(delayMs) {
    if (state.livePollTimer) {
      clearTimeout(state.livePollTimer);
      state.livePollTimer = null;
    }
    const fast = (state.streaming || state.engineBusy || state.engineQueued) && !document.hidden;
    const ms = delayMs !== undefined ? delayMs : (fast ? 500 : 3000);
    state.livePollTimer = setTimeout(pollEngineLive, ms);
  }

  async function pollEngineLive() {
    if (state.livePollInFlight) return;
    state.livePollInFlight = true;
    const myPollGen = state.livePollGen;
    const wasBusy = state.engineBusy;
    let titleEv = null;
    try {
      const data = await apiJson('/api/engine/live');
      if (myPollGen !== state.livePollGen) {
        return;
      }
      state.liveFailCount = 0;
      state.engineLive = data;
      state.engineBusy = !!(data && data.busy && data.client !== 'megaslot-studio-titler');
      state.engineQueued = !!(data && data.own_queued);
      if (data && data.online) state.hasSeenEngineOnline = true;
      if (data && data.title_event && Number(data.title_event.n) > state.lastTitleEventN) {
        titleEv = data.title_event;
      }
    } catch (_) {
      if (myPollGen === state.livePollGen) state.liveFailCount++;
    } finally {
      state.livePollInFlight = false;
    }
    if (myPollGen !== state.livePollGen) {
      scheduleLivePoll(150);
      return;
    }
    if (titleEv) applyTitleEvent(titleEv);
    renderEngineStatus();
    renderLiveHud();
    if (wasBusy && !state.engineBusy && !state.streaming) {
      pollEngineStatus();
    }
    scheduleLivePoll();
  }

  function scheduleStatusPoll(delayMs) {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    state.pollTimer = setTimeout(pollEngineStatus, delayMs !== undefined ? delayMs : 30000);
  }

  async function pollEngineStatus(force) {
    // NEVER call /api/engine/status (/api/ui-snapshot) mid-turn!
    if (!force && (state.streaming || state.engineBusy)) {
      scheduleStatusPoll(30000);
      return;
    }
    if (state.statusPollInFlight) return;
    state.statusPollInFlight = true;
    try {
      const data = await apiJson('/api/engine/status');
      state.engineStatus = data;
      state.visionEnabled = !!data.vision_enabled;
      if (data && data.online) state.hasSeenEngineOnline = true;
      if (data.engine_url && data.engine_url !== state.engineUrl) {
        updateEngineNavLinks(data.engine_url);
      }
      renderPendingAttachments();
    } catch (_) {
      state.engineStatus = { online: false };
    } finally {
      state.statusPollInFlight = false;
    }
    renderEngineStatus();
    renderLiveHud();
    scheduleStatusPoll(30000);
  }

  // ---- Cache-Safe Effort Selector ----
  function renderEffortControls() {
    const hdr = (state.activeChat && state.activeChat.header_effort) || 'high';
    const cur = state.selectedEffort || 'high';
    const prev = state.lastEffortRef || hdr;

    const seg = el('effort-seg');
    if (seg) {
      seg.querySelectorAll('button[data-effort]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.effort === cur);
      });
      seg.classList.toggle('is-persist', cur === 'persist');
      if (cur !== 'max' && cur !== 'persist') seg.classList.remove('do-sweep');
    }
    const pipsBox = el('effort-pips');
    const modeLbl = el('effort-mode-lbl');
    const lvlMap = { none: 1, low: 2, high: 3, max: 4, persist: 5 };
    const lblMap = { none: 'INSTANT', low: 'BRIEF', high: 'BALANCED', max: 'DEEP', persist: '⚡ OVERDRIVE' };
    const lvl = lvlMap[cur] || 3;
    if (pipsBox) {
      pipsBox.title = 'Effort: ' + (lblMap[cur] || cur) + ' (' + lvl + '/5)';
      pipsBox.querySelectorAll('.eff-pip').forEach(function (p, idx) {
        p.className = 'eff-pip' + (idx < lvl ? (' lit-' + cur) : '');
      });
    }
    if (modeLbl) {
      modeLbl.textContent = lblMap[cur] || 'BALANCED';
      modeLbl.className = 'eff-mode-lbl mode-' + cur;
    }

    const hdrChip = el('header-effort-chip');
    if (hdrChip) {
      hdrChip.textContent = '';
      hdrChip.className = 'header-effort-chip';
    }

    const mrSel = el('max-run-select');
    const mrInp = el('input-maxrun-min');
    const MAXRUN_PRESETS = ['0', '300', '900', '1800', '3600', '7200', '14400'];
    const curMrNum = Math.round(Number(state.maxRuntimeS || 0));
    const curMr = String(curMrNum);
    const isPreset = MAXRUN_PRESETS.includes(curMr);
    const showCustom = state.maxRunCustomOpen || !isPreset;
    if (mrSel) {
      mrSel.value = showCustom ? 'custom' : curMr;
    }
    if (mrInp) {
      mrInp.hidden = !showCustom;
      if (showCustom && mrInp !== document.activeElement) {
        mrInp.value = isPreset ? '' : String(Math.max(1, Math.round(curMrNum / 60)));
      }
    }

    const badge = el('cache-badge');
    if (badge) {
      badge.className = 'cache-badge ok';
      badge.textContent = '';
      badge.title = '';
    }
  }

  async function selectEffort(nextEffort, opts) {
    if (!['none', 'low', 'high', 'max', 'persist'].includes(nextEffort)) return;
    const hasExplicitMax = !!(opts && opts.maxRuntimeS !== undefined);
    if (nextEffort === state.selectedEffort && !hasExplicitMax) return;
    state.selectedEffort = nextEffort;
    const patch = { current_effort: nextEffort };
    if (hasExplicitMax) {
      const explicitVal = Math.max(0, Math.min(86400, Number(opts.maxRuntimeS) || 0));
      const MAXRUN_PRESETS = [0, 300, 900, 1800, 3600, 7200, 14400];
      state.maxRunCustomOpen = !MAXRUN_PRESETS.includes(explicitVal);
      state.maxRuntimeS = explicitVal;
      patch.max_runtime_s = explicitVal;
    } else if (nextEffort === 'persist' && Number(state.maxRuntimeS || 0) <= 0) {
      state.maxRunCustomOpen = false;
      state.maxRuntimeS = 1800;
      patch.max_runtime_s = 1800;
    }
    renderEffortControls();
    playFx(document.querySelector('#effort-seg button.active'), 'effort');
    const effSegEl = el('effort-seg');
    if (effSegEl) {
      clearTimeout(state.effSweepTimer);
      effSegEl.classList.remove('do-sweep');
      effSegEl.dataset.sweepTone = nextEffort === 'persist' ? 'persist' : (nextEffort === 'max' ? 'amber' : 'blue');
      if (state.pixelFxEnabled) {
        void effSegEl.offsetWidth;
        effSegEl.classList.add('do-sweep');
        state.effSweepTimer = setTimeout(function () { effSegEl.classList.remove('do-sweep'); }, 400);
      }
    }

    if (state.activeChatId) {
      try {
        const updated = await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId), {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(patch)
        });
        state.activeChat = Object.assign({}, state.activeChat || {}, updated);
      } catch (err) {
        setStatus("Couldn't save. Try again.", true, 4000);
      }
    }
  }

  function setMaxRuntime(seconds, persist) {
    const val = Math.max(0, Math.min(86400, Number(seconds) || 0));
    state.maxRuntimeS = val;
    renderEffortControls();
    if (persist && state.activeChatId) {
      apiJson('/api/chats/' + encodeURIComponent(state.activeChatId), {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ max_runtime_s: val })
      }).then(function (u) {
        state.activeChat = Object.assign({}, state.activeChat || {}, u);
      }).catch(function () {});
    }
  }

  function fmtCountdown(remSec) {
    const s = Math.max(0, Math.ceil(remSec));
    const hh = Math.floor(s / 3600);
    const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
    const ss = String(s % 60).padStart(2, '0');
    return hh > 0 ? (String(hh).padStart(2, '0') + ':' + mm + ':' + ss) : (mm + ':' + ss);
  }

  function renderRuntimeCountdown() {
    const stripPill = el('runtime-countdown-pill');
    const hudRun = el('hud-maxrun');
    const active = state.streaming && state.runtimeDeadlineMs > 0;
    if (!active) {
      if (stripPill) stripPill.hidden = true;
      if (hudRun) {
        hudRun.className = 'hud-maxrun';
        hudRun.textContent = '—';
      }
      return;
    }

    let label = '';
    let level = '';
    if (state.runtimeCapPhase === 'abort') {
      label = 'RUN ABORTING';
      level = 'crit';
    } else if (state.runtimeCapPhase === 'close-think') {
      label = 'RUN CLOSING…';
      level = 'warn';
    } else {
      const rem = (state.runtimeDeadlineMs - Date.now()) / 1000;
      label = 'RUN ' + fmtCountdown(rem);
      level = rem <= 15 ? 'crit' : (rem <= 30 ? 'warn' : 'on');
    }

    if (hudRun) {
      hudRun.textContent = label;
      hudRun.className = 'hud-maxrun ' + level;
    }
    if (stripPill) {
      // Show in bottom status strip ONLY when right rail is collapsed!
      stripPill.hidden = !state.memCollapsed;
      if (state.memCollapsed) {
        stripPill.className = 'runtime-pill' + (level === 'crit' ? ' crit' : (level === 'warn' ? ' warn' : ''));
        stripPill.textContent = 'MAX ' + label;
      }
    }
  }

  function startRuntimeCountdown(maxRuntimeS) {
    stopRuntimeCountdown();
    const s = Number(maxRuntimeS || 0);
    if (s <= 0) return;
    state.runtimeCapPhase = '';
    state.runtimeDeadlineMs = Date.now() + s * 1000;
    renderRuntimeCountdown();
    state.runtimeTimer = setInterval(renderRuntimeCountdown, 250);
  }

  function stopRuntimeCountdown() {
    if (state.runtimeTimer) {
      clearInterval(state.runtimeTimer);
      state.runtimeTimer = null;
    }
    state.runtimeDeadlineMs = 0;
    state.runtimeCapPhase = '';
    renderRuntimeCountdown();
  }

  function setTemperature(val, persist) {
    const clamped = Math.round(Math.max(0.0, Math.min(2.0, Number(val) || 0.0)) * 10) / 10;
    state.temperature = clamped;
    const inp = el('input-temp');
    if (inp) inp.value = clamped.toFixed(1);
    if (persist && state.activeChatId) {
      apiJson('/api/chats/' + encodeURIComponent(state.activeChatId), {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ temperature: clamped })
      }).then(function (u) {
        state.activeChat = Object.assign({}, state.activeChat || {}, u);
      }).catch(function () {});
    }
  }

  function applyTitleEvent(ev) {
    if (!ev || !ev.chat_id || !ev.title) return;
    const n = Number(ev.n || 0);
    if (n > state.lastTitleEventN) state.lastTitleEventN = n;
    const cid = String(ev.chat_id);
    const title = String(ev.title);
    const isRenamingTarget = (state.renamingChatId === cid);
    const localChat = state.chats.find(function (c) { return c.id === cid; });
    if (localChat && !isRenamingTarget) localChat.title = title;
    if (state.searchResults && Array.isArray(state.searchResults.results)) {
      const sHit = state.searchResults.results.find(function (r) { return r.chat_id === cid; });
      if (sHit && !isRenamingTarget) sHit.title = title;
    }
    if (state.activeChatId === cid && state.activeChat && !isRenamingTarget) {
      state.activeChat.title = title;
      updateActiveHeader();
      playFx(el('title-sparkle-star'), 'title-spark');
    }
    if (!isRenamingTarget) {
      const card = chatCart(cid);
      const tEl = card ? card.querySelector('.chat-card-title') : null;
      if (tEl) {
        tEl.textContent = title;
        tEl.title = title;
      }
    }
  }

  function disarmDelete(shouldRender) {
    const had = !!state.armedDeleteId;
    if (state.armedDeleteTimer) {
      clearTimeout(state.armedDeleteTimer);
      state.armedDeleteTimer = null;
    }
    state.armedDeleteId = null;
    state.armedDeleteAt = 0;
    if (had && shouldRender) renderChatList();
  }

  function formatSnippetHtml(raw) {
    return R.escHtml(String(raw || ''))
      .replace(/\u0002/g, '<mark>')
      .replace(/\u0003/g, '</mark>');
  }

  function extractQueryTerms(rawQ) {
    return String(rawQ || '').match(/[0-9A-Za-z_\u00C0-\u024F]{2,}/g) || [];
  }

  function activeSearchProjectId() {
    if (state.projectFilter && state.projectFilter !== 'all' && state.projectFilter !== 'free') {
      return state.projectFilter;
    }
    if (state.activeChat && state.activeChat.project_id) {
      return state.activeChat.project_id;
    }
    return '';
  }

  function renderSearchScopeBar() {
    const bar = el('search-scope-bar');
    if (!bar) return;
    const q = state.searchQuery.trim();
    if (!q || !state.searchResults) {
      bar.hidden = true;
      bar.innerHTML = '';
      return;
    }
    const counts = state.searchResults.scope_counts || { all: 0, project: 0, free: 0 };
    const projId = activeSearchProjectId();
    const curScope = state.searchScope || 'all';
    const pills = [
      { scope: 'all', label: 'ALL ' + (counts.all || 0), active: curScope === 'all' }
    ];
    if (projId || (counts.project || 0) > 0) {
      const pScope = projId || 'all';
      pills.push({
        scope: pScope,
        label: 'PROJECT ' + (counts.project || 0),
        active: curScope !== 'all' && curScope !== 'free'
      });
    }
    pills.push({ scope: 'free', label: 'FREE ' + (counts.free || 0), active: curScope === 'free' });
    bar.innerHTML = pills.map(function (p) {
      return '<button type="button" class="search-scope-pill' + (p.active ? ' active' : '') + '" data-scope="' + R.escHtml(p.scope) + '">' + R.escHtml(p.label) + '</button>';
    }).join('');
    bar.hidden = false;
  }

  // ---- Chat List & Ranked Search ----
  async function loadChats(query) {
    if (query !== undefined && String(query).trim()) {
      return runSearch(String(query), state.searchScope || state.projectFilter || 'all');
    }
    const params = new URLSearchParams();
    if (state.projectFilter && state.projectFilter !== 'all') {
      params.set('project_id', state.projectFilter);
    }
    const qs = params.toString();
    const url = qs ? ('/api/chats?' + qs) : '/api/chats';
    try {
      const data = await apiJson(url);
      state.chats = Array.isArray(data.chats) ? data.chats : [];
      if (!state.searchQuery.trim()) {
        renderChatList();
      }
    } catch (err) {
      setStatus('Failed to load chats: ' + err.message, true, 4000);
    }
  }

  async function runSearch(query, scope) {
    const q = String(query !== undefined ? query : state.searchQuery).trim();
    if (!q) {
      state.searchReqSeq++;
      state.searchResults = null;
      state.searchSelectedIdx = -1;
      renderSearchScopeBar();
      renderChatList();
      return;
    }
    const effScope = scope || state.searchScope || 'all';
    state.searchScope = effScope;
    const mySeq = ++state.searchReqSeq;
    const body = { q: q, scope: effScope, limit: 30 };
    const ap = activeSearchProjectId();
    if (ap) body.active_project_id = ap;
    try {
      const data = await apiJson('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      if (mySeq !== state.searchReqSeq) return;
      if (!state.searchQuery.trim()) return;
      state.searchResults = data;
      state.searchSelectedIdx = -1;
      renderSearchScopeBar();
      renderChatList();
    } catch (err) {
      if (mySeq !== state.searchReqSeq) return;
      setStatus('Search failed: ' + err.message, true, 3000);
    }
  }

  function renderChatCardHtml(c, searchMeta) {
    const isAct = c.id === state.activeChatId;
    const isRenaming = c.id === state.renamingChatId;
    const isArmed = c.id === state.armedDeleteId;
    const isMenuOpen = c.id === state.openMenuChatId;
    const isSelected = !!(searchMeta && searchMeta.selected);
    const knownChat = state.chats.find(function (x) { return x.id === c.id; });
    const isPinned = c.pinned !== undefined ? !!c.pinned : !!(knownChat && knownChat.pinned);
    const pinDot = isPinned ? '<span class="chat-pin-dot" title="Pinned"></span>' : '';
    const titlePart = isRenaming
      ? '<input type="text" class="chat-rename-input" data-rename-id="' + R.escHtml(c.id) + '" value="' + R.escHtml(c.title) + '" maxlength="200">'
      : '<span class="chat-card-title" title="' + R.escHtml(c.title) + '">' + R.escHtml(c.title) + '</span>';
    const showProjTag = (state.projectFilter === 'all' || !!searchMeta) && !!c.project_name;
    const projBadge = showProjTag
      ? '<span class="cc-proj-badge">' + R.escHtml(c.project_name) + '</span>'
      : '';
    const delLabel = isArmed
      ? ((state.streaming && state.activeChatId === c.id) ? 'STOP+DEL?' : 'SURE?')
      : 'DEL';
    const projOpts = ['<option value="">No project</option>'].concat(state.projects.map(function (p) {
      const pid = c.project_id !== undefined ? c.project_id : (knownChat ? knownChat.project_id : null);
      return '<option value="' + R.escHtml(p.id) + '"' + (pid === p.id ? ' selected' : '') + '>' + R.escHtml(p.name) + '</option>';
    })).join('');

    let snippetHtml = '';
    let metaRowHtml = '';
    let focusAttrs = '';
    if (searchMeta) {
      if (searchMeta.focusMsgId) {
        focusAttrs += ' data-focus-msg-id="' + R.escHtml(searchMeta.focusMsgId) + '"';
      }
      if (searchMeta.focusField) {
        focusAttrs += ' data-focus-field="' + R.escHtml(searchMeta.focusField) + '"';
      }
      if (searchMeta.snippet) {
        snippetHtml = '<div class="chat-snippet">' + formatSnippetHtml(searchMeta.snippet) + '</div>';
      }
      const tags = [];
      if (searchMeta.moreHits > 0) tags.push('<span class="search-meta-tag">+' + searchMeta.moreHits + ' more</span>');
      if (searchMeta.branchCopies > 0) tags.push('<span class="search-meta-tag">+' + searchMeta.branchCopies + ' branch</span>');
      if (tags.length > 0) metaRowHtml = '<div class="search-meta-row">' + tags.join('') + '</div>';
    } else if (c.snippet) {
      snippetHtml = '<div class="chat-snippet">' + R.escHtml(c.snippet) + '</div>';
    }

    return (
      '<div class="chat-card' + (isAct ? ' active' : '') + (isMenuOpen ? ' menu-open' : '') + (isSelected ? ' search-selected' : '') + (isArmed ? ' is-armed-del' : '') + '" data-chat-id="' + R.escHtml(c.id) + '"' + focusAttrs + ' role="listitem">' +
        '<div class="chat-card-top">' +
          pinDot +
          titlePart +
        '</div>' +
        snippetHtml +
        metaRowHtml +
        '<div class="chat-card-foot">' +
          '<span class="chat-card-date">' + R.escHtml(fmtTimeShort(c.updated_at)) + '</span>' +
          projBadge +
          '<div class="cc-acts">' +
            '<button type="button" class="cc-btn' + (isPinned ? ' pin-on' : '') + '" data-action="pin" data-id="' + R.escHtml(c.id) + '" aria-pressed="' + (isPinned ? 'true' : 'false') + '" title="' + (isPinned ? 'Unpin chat' : 'Pin chat') + '">PIN</button>' +
            '<button type="button" class="cc-btn' + (isArmed ? ' del-armed' : '') + '" data-action="delete" data-id="' + R.escHtml(c.id) + '">' + delLabel + '</button>' +
            '<button type="button" class="cc-menu-btn" data-action="toggle-menu" data-id="' + R.escHtml(c.id) + '" aria-expanded="' + (isMenuOpen ? 'true' : 'false') + '" aria-label="Chat actions" title="More actions">⋯</button>' +
          '</div>' +
        '</div>' +
        '<div class="chat-card-actions"' + (isMenuOpen ? '' : ' hidden') + '>' +
          '<button type="button" class="cc-btn" data-action="rename" data-id="' + R.escHtml(c.id) + '">RENAME</button>' +
          '<button type="button" class="cc-btn" data-action="retitle" data-id="' + R.escHtml(c.id) + '" title="Regenerate title with AI">RETITLE</button>' +
          '<select class="cc-proj-sel" data-move-chat="' + R.escHtml(c.id) + '" aria-label="Move to project" title="Move to project">' + projOpts + '</select>' +
          '<button type="button" class="cc-btn" data-action="export-md" data-id="' + R.escHtml(c.id) + '">EXPORT MD</button>' +
          '<button type="button" class="cc-btn" data-action="export-json" data-id="' + R.escHtml(c.id) + '">EXPORT JSON</button>' +
          '<button type="button" class="cc-btn" data-action="compact" data-id="' + R.escHtml(c.id) + '">COMPACT</button>' +
        '</div>' +
      '</div>'
    );
  }

  function renderChatList() {
    const listEl = el('chat-list');
    const countEl = el('chat-count-lbl');
    const q = state.searchQuery.trim();
    if (q && state.searchResults) {
      renderSearchScopeBar();
      const sr = state.searchResults;
      const results = Array.isArray(sr.results) ? sr.results : [];
      const memories = Array.isArray(sr.memories) ? sr.memories : [];
      const related = Array.isArray(sr.related) ? sr.related : [];
      const corrections = Array.isArray(sr.corrections) ? sr.corrections : [];
      if (countEl) {
        countEl.textContent = results.length + (results.length === 1 ? ' HIT' : ' HITS');
      }
      if (!listEl) return;
      const parts = [];
      if (corrections.length > 0) {
        parts.push(
          '<div class="search-correction">Corrected: ' +
          corrections.map(function (c) {
            return '<span>' + R.escHtml(c.from) + ' → <strong>' + R.escHtml(c.to) + '</strong></span>';
          }).join(', ') +
          '</div>'
        );
      }
      if (results.length === 0) {
        const allCnt = (sr.scope_counts && sr.scope_counts.all) ? Number(sr.scope_counts.all) : 0;
        if (state.searchScope !== 'all' && allCnt > 0) {
          parts.push(
            '<div class="rail-empty">0 here · ' + allCnt + ' in ALL' +
            '<div><button type="button" class="search-empty-cta" data-scope="all">0 here · ' + allCnt + ' in ALL →</button></div></div>'
          );
        } else {
          parts.push('<div class="rail-empty">Nothing found for \u201c' + R.escHtml(q) + '\u201d</div>');
        }
      } else {
        results.forEach(function (r, idx) {
          const hit = (Array.isArray(r.hits) && r.hits.length > 0) ? r.hits[0] : null;
          parts.push(renderChatCardHtml(
            {
              id: r.chat_id,
              title: r.title,
              project_name: r.project_name,
              updated_at: r.updated_at
            },
            {
              selected: idx === state.searchSelectedIdx,
              focusMsgId: hit ? hit.message_id : '',
              focusField: hit ? hit.field : '',
              snippet: hit ? hit.snippet : '',
              moreHits: Number(r.more_hits || 0),
              branchCopies: Number(r.branch_copies || 0)
            }
          ));
        });
      }
      if (memories.length > 0) {
        parts.push('<div class="search-section-hd">MEMORIES</div>');
        memories.forEach(function (m) {
          parts.push(
            '<div class="search-sub-card search-mem-hit" data-chat-id="' + R.escHtml(m.chat_id || '') + '" data-focus-msg-id="' + R.escHtml(m.message_id || '') + '" role="listitem">' +
              '<div class="search-sub-title">' + R.escHtml(m.title || 'Memory') + '</div>' +
              (m.snippet ? '<div class="chat-snippet">' + formatSnippetHtml(m.snippet) + '</div>' : '') +
            '</div>'
          );
        });
      }
      if (related.length > 0) {
        parts.push('<div class="search-section-hd">RELATED</div>');
        related.forEach(function (rel) {
          parts.push(
            '<div class="search-sub-card search-related-hit" data-chat-id="' + R.escHtml(rel.chat_id) + '" role="listitem">' +
              '<div class="search-sub-title">' + R.escHtml(rel.title) + '</div>' +
              '<div class="search-sub-meta">via ' + R.escHtml(rel.via) + '</div>' +
            '</div>'
          );
        });
      }
      listEl.innerHTML = parts.join('');
      if (state.renamingChatId) {
        const inp = listEl.querySelector('.chat-rename-input');
        if (inp) { inp.focus(); inp.select(); }
      }
      return;
    }

    renderSearchScopeBar();
    if (countEl) {
      countEl.textContent = state.chats.length + (state.chats.length === 1 ? ' CHAT' : ' CHATS');
    }
    if (!listEl) return;

    if (state.chats.length === 0) {
      listEl.innerHTML = q
        ? '<div class="rail-empty">Searching…</div>'
        : '<div class="rail-empty">No chats yet</div>';
      return;
    }

    listEl.innerHTML = state.chats.map(function (c) {
      return renderChatCardHtml(c, null);
    }).join('');

    if (state.renamingChatId) {
      const inp = listEl.querySelector('.chat-rename-input');
      if (inp) {
        inp.focus();
        inp.select();
      }
    }
  }

  async function createNewChat() {
    closeSlashMenu(null);
    state.streamGen++;
    if (state.streaming) stopStream();
    try {
      const targetProj = (state.projectFilter && state.projectFilter !== 'all' && state.projectFilter !== 'free')
        ? state.projectFilter
        : null;
      const chat = await apiJson('/api/chats', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: 'New Chat',
          header_effort: 'high',
          current_effort: 'high',
          temperature: state.temperature,
          max_runtime_s: 0,
          web_mode: (state.mcpStatus && state.mcpStatus.enabled === false) ? 'off' : 'auto',
          project_id: targetProj
        })
      });
      state.activeChatId = chat.id;
      state.activeChat = chat;
      state.messages = [];
      state.openMenuChatId = null;
      state.selectedEffort = chat.current_effort || 'high';
      state.maxRuntimeS = Number(chat.max_runtime_s || 0);
      state.maxRunCustomOpen = false;
      state.webMode = chat.web_mode || 'auto';
      syncWebModeSelect();
      const lastAsst = state.messages.slice().reverse().find(function (m) { return m.role === 'assistant' && m.effort_used; });
      state.lastEffortRef = (lastAsst && lastAsst.effort_used) || chat.header_effort || 'high';
      state.thinkOpenOverride.clear();
      state.thinkFullExpanded.clear();
      state.thinkScrollPaused.clear();
      state.toolGroupOpenOverride.clear();
      state.toolGroupShowAll.clear();
      state.toolGroupWheelScroll.clear();
      state.toolBodyScrollTop.clear();
      state.toolDetailScrollTop.clear();
      state.streamFrozenKeys.clear();
      state.firstDeltaMs = null;
      state.pendingAttachments = [];
      state.compactionInfo = null;
      const cmp = el('composer-input');
      if (cmp) { cmp.value = ''; autoResizeComposer(); }
      renderPendingAttachments();
      updateActiveHeader();
      renderEffortControls();
      renderTranscriptFull();
      renderLiveHud();
      await loadChats();
      playFx(el('btn-new-chat'), 'spawn-btn');
      playFx(chatCart(chat.id), 'card-spawn');
      await loadMemories();
      const inp = el('composer-input');
      if (inp) inp.focus();
      setStatus('Saved', false, 2000);
    } catch (err) {
      setStatus("Couldn't save. Try again.", true, 4000);
    }
  }

  function clearSearchHighlights() {
    try {
      if (window.CSS && window.CSS.highlights) {
        window.CSS.highlights.delete('search-hit');
      }
    } catch (_) {}
  }

  function highlightTermsInNode(root, terms) {
    clearSearchHighlights();
    if (!root || !terms || !terms.length) return;
    if (!(window.CSS && window.CSS.highlights && window.Highlight)) return;
    try {
      const needles = terms.map(function (t) { return String(t || '').toLowerCase(); }).filter(function (t) { return t.length >= 2; });
      if (!needles.length) return;
      const ranges = [];
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const txt = (node.nodeValue || '').toLowerCase();
        if (!txt) continue;
        for (const nd of needles) {
          let from = 0;
          let idx;
          while ((idx = txt.indexOf(nd, from)) !== -1) {
            const rng = new Range();
            rng.setStart(node, idx);
            rng.setEnd(node, idx + nd.length);
            ranges.push(rng);
            from = idx + nd.length;
            if (ranges.length >= 60) break;
          }
          if (ranges.length >= 60) break;
        }
        if (ranges.length >= 60) break;
      }
      if (ranges.length > 0) {
        window.CSS.highlights.set('search-hit', new window.Highlight(...ranges));
      }
    } catch (_) {}
  }

  function jumpToMessage(focusMsgId, opts) {
    if (!focusMsgId) return;
    const art = document.querySelector('article.msg-block[data-msg-id="' + String(focusMsgId).replace(/"/g, '\\"') + '"]');
    if (!art) return;
    state.autoScrollPaused = true;
    renderAutoScrollBtn();
    if (opts && opts.focusField === 'reasoning_content') {
      const msg = state.messages.find(function (m) { return m.id === focusMsgId; });
      if (msg) {
        state.thinkOpenOverride.set(focusMsgId, true);
        patchThinkOnly(art, msg);
      }
    }
    art.scrollIntoView({ block: 'center', behavior: 'auto' });
    art.classList.remove('jump-flash');
    void art.offsetWidth;
    art.classList.add('jump-flash');
    setTimeout(function () { art.classList.remove('jump-flash'); }, 1650);
    if (opts && Array.isArray(opts.terms) && opts.terms.length > 0) {
      highlightTermsInNode(art, opts.terms);
    }
  }

  async function openChat(chatId, opts) {
    closeSlashMenu(null);
    disarmDelete(false);
    if (opts && opts.focusMsgId && chatId === state.activeChatId && state.activeChat) {
      jumpToMessage(opts.focusMsgId, opts);
      return;
    }
    state.streamGen++;
    if (state.streaming) stopStream();
    try {
      const chat = await apiJson('/api/chats/' + encodeURIComponent(chatId));
      const prevChatId = state.activeChatId;
      state.activeChatId = chat.id;
      state.activeChat = chat;
      state.messages = Array.isArray(chat.messages) ? chat.messages : [];
      state.openMenuChatId = null;
      state.selectedEffort = chat.current_effort || 'high';
      const lastAsst = state.messages.slice().reverse().find(function (m) { return m.role === 'assistant' && m.effort_used; });
      state.lastEffortRef = (lastAsst && lastAsst.effort_used) || chat.header_effort || 'high';
      state.temperature = Number(chat.temperature || 0.0);
      state.maxRuntimeS = Number(chat.max_runtime_s || 0);
      state.maxRunCustomOpen = false;
      state.webMode = chat.web_mode || 'auto';
      syncWebModeSelect();
      state.autoScrollPaused = !!(opts && opts.focusMsgId);
      state.thinkScrollPaused.clear();
      state.toolGroupWheelScroll.clear();
      state.toolBodyScrollTop.clear();
      state.toolDetailScrollTop.clear();
      state.firstDeltaMs = null;
      disarmRewind();
      const tInp = el('input-temp');
      if (tInp) tInp.value = state.temperature.toFixed(1);
      const sysInp = el('sys-prompt-input');
      if (sysInp) sysInp.value = chat.system_prompt || '';
      const savedDraft = getDraftForChat(chat.id);
      const cmp = el('composer-input');
      if (cmp) {
        cmp.value = (savedDraft && savedDraft.content) ? String(savedDraft.content) : '';
        autoResizeComposer();
      }
      state.pendingAttachments = (savedDraft && Array.isArray(savedDraft.attachments)) ? savedDraft.attachments.slice() : [];
      renderPendingAttachments();
      updateActiveHeader();
      renderEffortControls();
      renderAutoScrollBtn();
      renderChatList();
      if (prevChatId && prevChatId !== chat.id) {
        playFx(chatCart(prevChatId), 'unseat');
        playFx(chatCart(chat.id), 'slot');
      }
      renderTranscriptFull();
      renderLiveHud();
      if (opts && opts.focusMsgId) {
        jumpToMessage(opts.focusMsgId, opts);
      } else {
        applyAutoScroll();
      }
      loadMemories();
      loadCompactionStatus(chat.id);
    } catch (err) {
      setStatus('Failed to open chat: ' + err.message, true, 4000);
    }
  }

  function renderEpochBadge() {
    const badge = el('epoch-badge');
    if (!badge) return;
    const info = state.compactionInfo;
    const ep = (state.activeChatId && info && info.active_epoch) ? info.active_epoch : null;
    if (!ep) {
      badge.hidden = true;
      badge.textContent = '';
      badge.title = '';
      return;
    }
    const items = Array.isArray(ep.items) ? ep.items.length : (typeof ep.item_count === 'number' ? ep.item_count : 0);
    const overflow = (typeof info.overflow_count === 'number') ? info.overflow_count : Number(ep.overflow_count || 0);
    const cutSeq = Number(ep.cut_seq || 0);
    const taint = (typeof info.ctx_taint === 'number') ? info.ctx_taint : Number(ep.ctx_taint || 0);
    badge.textContent = 'EPOCH · ' + items + (items === 1 ? ' item' : ' items');
    badge.title = 'Compacted at cut_seq=' + cutSeq + ' · ' + overflow + ' recallable via chat_recall · ctx_taint=' + taint;
    badge.hidden = false;
  }

  async function loadCompactionStatus(chatId) {
    if (!chatId) {
      state.compactionInfo = null;
      renderEpochBadge();
      return;
    }
    try {
      const info = await apiJson('/api/chats/' + encodeURIComponent(chatId) + '/compaction');
      if (chatId !== state.activeChatId) return;
      state.compactionInfo = info;
      renderEpochBadge();
    } catch (_) {
      if (chatId === state.activeChatId) {
        state.compactionInfo = null;
        renderEpochBadge();
      }
    }
  }

  function updateActiveHeader() {
    const titleEl = el('active-chat-title');
    if (titleEl) {
      titleEl.textContent = state.activeChat ? state.activeChat.title : 'MEGASLOT STUDIO';
    }
    if (!state.activeChat) {
      state.compactionInfo = null;
    }
    renderEpochBadge();
  }

  function triggerExport(chatId, fmt) {
    const id = chatId || state.activeChatId;
    if (!id) {
      setStatus('Open or create a chat before exporting', true, 2500);
      return;
    }
    const url = '/api/chats/' + encodeURIComponent(id) + '/export?format=' + encodeURIComponent(fmt);
    const a = document.createElement('a');
    a.href = url;
    a.download = '';
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  async function commitRename(chatId, newTitle) {
    state.renamingChatId = null;
    const clean = (newTitle || '').trim();
    const existing = state.chats.find(function (c) { return c.id === chatId; })
      || (state.activeChat && state.activeChat.id === chatId ? state.activeChat : null);
    if (!clean || (existing && String(existing.title || '').trim() === clean)) {
      renderChatList();
      return;
    }
    try {
      const updated = await apiJson('/api/chats/' + encodeURIComponent(chatId), {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: clean })
      });
      if (state.activeChatId === chatId && state.activeChat) {
        state.activeChat.title = updated.title;
        state.activeChat.title_source = updated.title_source || 'user';
        updateActiveHeader();
      }
      if (state.searchResults && Array.isArray(state.searchResults.results)) {
        const srItem = state.searchResults.results.find(function (r) { return r.chat_id === chatId; });
        if (srItem) srItem.title = updated.title;
      }
      await loadChats();
      if (state.searchQuery.trim()) renderChatList();
      setStatus('Saved', false, 2000);
    } catch (err) {
      setStatus("Couldn't save. Try again.", true, 4000);
      renderChatList();
    }
  }

  async function handleDeleteChat(chatId) {
    if (state.armedDeleteId !== chatId) {
      state.armedDeleteId = chatId;
      state.armedDeleteAt = performance.now();
      if (state.armedDeleteTimer) clearTimeout(state.armedDeleteTimer);
      state.armedDeleteTimer = setTimeout(function () {
        disarmDelete(true);
      }, 3500);
      renderChatList();
      return;
    }
    // Guard against accidental double-click deleting immediately (< 400 ms).
    if ((performance.now() - state.armedDeleteAt) < 400) {
      return;
    }
    disarmDelete(false);
    state.openMenuChatId = null;
    if (state.streaming && state.activeChatId === chatId) {
      state.streamGen++;
      stopStream();
    }
    try {
      await apiJson('/api/chats/' + encodeURIComponent(chatId), { method: 'DELETE' });
      await playFx(chatCart(chatId), 'shred');
      if (state.activeChatId === chatId) {
        state.activeChatId = null;
        state.activeChat = null;
        state.messages = [];
        updateActiveHeader();
        renderTranscriptFull();
      }
      if (state.searchResults && Array.isArray(state.searchResults.results)) {
        state.searchResults.results = state.searchResults.results.filter(function (r) { return r.chat_id !== chatId; });
      }
      await loadChats();
      if (state.searchQuery.trim()) renderChatList();
      setStatus('Chat deleted', false, 2000);
    } catch (err) {
      setStatus("Couldn't save. Try again.", true, 4000);
    }
  }

  function fmtDurShort(ms) {
    const n = Math.max(0, Number(ms || 0));
    if (n <= 0) return '';
    if (n < 100) return Math.max(1, Math.round(n)) + 'ms';
    if (n >= 60000) {
      const s = Math.round(n / 1000);
      const m = Math.floor(s / 60);
      const rem = s % 60;
      return m + 'm ' + rem + 's';
    }
    return (n / 1000).toFixed(1) + 's';
  }

  function sanitizeAssistantThinkLeak(msg) {
    if (!msg || msg.role !== 'assistant' || msg._streaming) return;
    const raw = String(msg.content || '');
    if (raw.indexOf('THINK]') === -1) return;
    let out = '';
    const extraThink = [];
    let i = 0;
    while (i < raw.length) {
      const openIdx = raw.indexOf('[THINK]', i);
      const closeIdx = raw.indexOf('[/THINK]', i);
      if (openIdx === -1 && closeIdx === -1) {
        out += raw.slice(i);
        break;
      }
      if (openIdx !== -1 && (closeIdx === -1 || openIdx < closeIdx)) {
        out += raw.slice(i, openIdx);
        const endIdx = raw.indexOf('[/THINK]', openIdx + 7);
        if (endIdx !== -1) {
          const inner = raw.slice(openIdx + 7, endIdx);
          if (inner) extraThink.push(inner);
          i = endIdx + 8;
        } else {
          const inner = raw.slice(openIdx + 7);
          if (inner) extraThink.push(inner);
          i = raw.length;
        }
      } else {
        out += raw.slice(i, closeIdx);
        i = closeIdx + 8;
      }
    }
    if (extraThink.length > 0) {
      const baseRc = String(msg.reasoning_content || '');
      const joined = extraThink.join('\n');
      msg.reasoning_content = baseRc ? (baseRc + (baseRc.endsWith('\n') ? '' : '\n') + joined) : joined;
    }
    msg.content = out.replace(/^[ \t\r\n]+/, '');
  }

  // ---- Incremental Message DOM Construction & Patching ----
  function formatThinkChipLabel(msg) {
    const toks = msg.think_tokens > 0
      ? msg.think_tokens
      : (msg.reasoning_content ? Math.max(1, Math.round(msg.reasoning_content.length / 4)) : 0);
    const secStr = fmtDurShort(msg.think_ms);
    const bits = ['THINK'];
    if (toks > 0) bits.push(toks + 't');
    if (secStr) bits.push(secStr);
    const isOpen = isThinkBoxOpen(msg);
    const glyph = isOpen ? '▾' : '▸';
    return '[' + bits.join(' · ') + ' ' + glyph + ']';
  }

  function isThinkBoxOpen(msg) {
    if (state.thinkOpenOverride.has(msg.id)) {
      return state.thinkOpenOverride.get(msg.id);
    }
    if (msg._thinkingActive) return true;
    return false;
  }

  function countLines(str) {
    return str ? str.split('\n').length : 0;
  }

  function fmtChars(chars) {
    const n = Math.max(0, Number(chars || 0));
    if (n >= 1000) return (n / 1000).toFixed(1).replace(/\.0$/, '') + 'K ch';
    return n + ' ch';
  }

  function fmtBytes(n) {
    const b = Math.max(0, Number(n || 0));
    if (b >= 1024 * 1024) return (b / (1024 * 1024)).toFixed(1) + ' MiB';
    if (b >= 1024) return Math.round(b / 1024) + ' KiB';
    return b + ' B';
  }

  function renderPendingAttachments() {
    const box = el('pending-attachments');
    if (!box) return;
    if (state.pendingAttachments.length === 0) {
      box.hidden = true;
      box.innerHTML = '';
      return;
    }
    box.hidden = false;
    const hasImage = state.pendingAttachments.some(function (a) { return a.kind === 'image'; });
    const chips = state.pendingAttachments.map(function (a) {
      const isImg = a.kind === 'image';
      const sub = isImg
        ? (fmtBytes(a.size_bytes) + (a.width && a.height ? (' · ' + a.width + '×' + a.height) : ''))
        : (fmtBytes(a.size_bytes) + (a.extracted_chars ? (' · ' + fmtChars(a.extracted_chars)) : ' · meta'));
      const thumb = isImg
        ? '<img class="pend-thumb" src="/api/attachments/' + R.escHtml(a.id) + '" alt="' + R.escHtml(a.filename) + '">'
        : '<span aria-hidden="true">📄</span>';
      const warnCls = a.warning ? ' warn' : '';
      const tip = a.warning ? (' title="' + R.escHtml(a.warning) + '"') : '';
      return (
        '<div class="pend-chip' + warnCls + '"' + tip + '>' +
          thumb +
          '<div class="pend-meta">' +
            '<span class="pend-name">' + R.escHtml(a.filename) + '</span>' +
            '<span class="pend-sub">' + R.escHtml(sub) + '</span>' +
          '</div>' +
          '<button type="button" class="pend-rm" data-rm-att="' + R.escHtml(a.id) + '" title="Remove attachment">×</button>' +
        '</div>'
      );
    });
    if (hasImage && !state.visionEnabled) {
      chips.push('<span class="vision-hint-badge">VISION PASSTHROUGH PENDING · image saved in chat</span>');
    }
    box.innerHTML = chips.join('');
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    for (const file of files) {
      if (state.pendingAttachments.length >= 8) {
        setStatus('Max 8 attachments per message', true, 3500);
        break;
      }
      setStatus('Uploading ' + file.name + '…');
      try {
        const fd = new FormData();
        fd.append('file', file, file.name);
        const resp = await fetch('/api/attachments', {
          method: 'POST',
          body: fd
        });
        const data = await resp.json().catch(function () { return {}; });
        if (!resp.ok) {
          throw new Error(data.error || ('HTTP ' + resp.status));
        }
        state.pendingAttachments.push(data);
        renderPendingAttachments();
        saveDraftForChat(state.activeChatId, (el('composer-input') && el('composer-input').value) || '', state.pendingAttachments);
        if (data.warning) setStatus(file.name + ': ' + data.warning, true, 5000);
        else setStatus('Attached ' + data.filename, false, 2200);
      } catch (err) {
        setStatus('Attach failed (' + file.name + '): ' + err.message, true, 4500);
      }
    }
  }

  async function removePendingAttachment(attId) {
    state.pendingAttachments = state.pendingAttachments.filter(function (a) { return a.id !== attId; });
    renderPendingAttachments();
    saveDraftForChat(state.activeChatId, (el('composer-input') && el('composer-input').value) || '', state.pendingAttachments);
    try {
      await fetch('/api/attachments/' + encodeURIComponent(attId), { method: 'DELETE' });
    } catch (_) {}
  }

  function openLightbox(src, title, revokeOnClose) {
    const lb = el('img-lightbox');
    const img = el('lightbox-img');
    const tt = el('lightbox-title');
    if (!lb || !img) return;
    if (state.lightboxBlobUrl && state.lightboxBlobUrl !== src) {
      try { URL.revokeObjectURL(state.lightboxBlobUrl); } catch (_) {}
      state.blobUrls.delete(state.lightboxBlobUrl);
      state.lightboxBlobUrl = null;
    }
    if (revokeOnClose) {
      state.lightboxBlobUrl = src;
      state.blobUrls.add(src);
    }
    img.src = src;
    img.alt = title || 'Attached image';
    if (tt) tt.textContent = title || 'IMAGE PREVIEW';
    lb.hidden = false;
  }

  function closeLightbox() {
    const lb = el('img-lightbox');
    const img = el('lightbox-img');
    if (lb) lb.hidden = true;
    if (img) img.removeAttribute('src');
    if (state.lightboxBlobUrl) {
      try { URL.revokeObjectURL(state.lightboxBlobUrl); } catch (_) {}
      state.blobUrls.delete(state.lightboxBlobUrl);
      state.lightboxBlobUrl = null;
    }
  }

  function createMessageNode(msg) {
    const node = document.createElement('article');
    node.className = 'msg-block';
    node.dataset.msgId = msg.id;

    if (msg.role === 'user') {
      const isTmp = String(msg.id || '').startsWith('tmp-');
      const head = document.createElement('div');
      head.className = 'msg-head';
      head.innerHTML =
        '<span class="msg-role-user">YOU</span>' +
        (msg.effort_used ? '<span class="msg-effort-tag">' + R.escHtml(msg.effort_used.toUpperCase()) + '</span>' : '') +
        '<span>' + fmtTimeShort(msg.created_at) + '</span>' +
        '<div class="msg-acts">' +
          '<button type="button" class="msg-act-btn js-msg-rewind" data-action="rewind" data-msg-id="' + R.escHtml(msg.id) + '"' + (isTmp ? ' hidden' : '') + (state.streaming ? ' disabled' : '') + ' title="Rewind to this prompt and edit">[REWIND]</button>' +
          '<button type="button" class="msg-copy-btn js-user-copy" data-copy-msg="user" data-msg-id="' + R.escHtml(msg.id) + '" title="Copy raw message">[COPY]</button>' +
        '</div>';
      const body = document.createElement('div');
      body.className = 'msg-body user-body';
      const atts = Array.isArray(msg.attachments) ? msg.attachments : [];
      if (atts.length > 0) {
        const attWrap = document.createElement('div');
        attWrap.className = 'msg-attachments';
        const imgRow = document.createElement('div');
        imgRow.className = 'msg-att-row';
        let hasImg = false;
        const docs = [];
        for (const a of atts) {
          if (a.kind === 'image') {
            hasImg = true;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'att-thumb-btn';
            btn.dataset.lightboxSrc = '/api/attachments/' + a.id;
            btn.dataset.lightboxTitle = a.filename;
            btn.innerHTML =
              '<img class="att-thumb-img" src="/api/attachments/' + R.escHtml(a.id) + '" alt="' + R.escHtml(a.filename) + '">' +
              '<span class="att-thumb-cap">' + R.escHtml(a.filename) + '</span>';
            imgRow.appendChild(btn);
          } else {
            docs.push(a);
          }
        }
        if (hasImg) attWrap.appendChild(imgRow);
        for (const d of docs) {
          const dw = document.createElement('div');
          dw.className = 'att-doc-wrap';
          const chCount = Number(d.extracted_chars || (d.extracted_text ? d.extracted_text.length : 0));
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'att-doc-chip';
          btn.dataset.docPreviewId = d.id;
          btn.dataset.docName = d.filename;
          btn.dataset.docChars = String(chCount);
          btn.textContent = '[📄 ' + d.filename + (chCount > 0 ? (' · ' + fmtChars(chCount)) : '') + ' ▸]';
          const pre = document.createElement('pre');
          pre.className = 'att-doc-preview';
          pre.hidden = true;
          dw.appendChild(btn);
          dw.appendChild(pre);
          attWrap.appendChild(dw);
        }
        body.appendChild(attWrap);
      }
      if (msg.content) {
        const txtDiv = document.createElement('div');
        txtDiv.textContent = msg.content;
        body.appendChild(txtDiv);
      }
      node.appendChild(head);
      node.appendChild(body);
      return node;
    }

    // Assistant message:
    //   1. msg-head
    //   2. SEPARATE .think-row OUTSIDE .msg-bubble!
    //   3. .msg-bubble containing ONLY Rich-Text answer & error note
    //   4. msg-footer
    sanitizeAssistantThinkLeak(msg);
    const isAsstTmp = String(msg.id || '').startsWith('tmp-');
    const head = document.createElement('div');
    head.className = 'msg-head';
    head.innerHTML =
      '<span class="msg-role-assistant">MEGASLOT</span>' +
      '<span class="msg-effort-tag js-effort"></span>' +
      '<span class="js-time"></span>';

    const thinkRow = document.createElement('div');
    thinkRow.className = 'think-row js-think-row';
    thinkRow.hidden = true;

    const thinkChipBar = document.createElement('div');
    thinkChipBar.className = 'think-chip-bar';

    const thinkChip = document.createElement('button');
    thinkChip.type = 'button';
    thinkChip.className = 'think-chip js-think-chip';
    thinkChip.dataset.msgId = msg.id;
    thinkChip.dataset.action = 'toggle-think';

    const thinkChipCopy = document.createElement('button');
    thinkChipCopy.type = 'button';
    thinkChipCopy.className = 'think-hd-btn js-think-copy';
    thinkChipCopy.dataset.copyMsg = 'think';
    thinkChipCopy.dataset.msgId = msg.id;
    thinkChipCopy.title = 'Copy full raw [THINK] trace';
    thinkChipCopy.textContent = '[COPY]';

    thinkChipBar.appendChild(thinkChip);
    thinkChipBar.appendChild(thinkChipCopy);

    const thinkBox = document.createElement('div');
    thinkBox.className = 'think-box js-think-box';
    thinkBox.hidden = true;
    thinkBox.innerHTML =
      '<div class="think-box-hd">' +
        '<span class="js-think-hd-lbl">[THINK]</span>' +
        '<div class="think-hd-actions">' +
          '<button type="button" class="think-hd-btn js-think-copy" data-copy-msg="think" data-msg-id="' + R.escHtml(msg.id) + '" title="Copy full raw [THINK] trace">[COPY]</button>' +
          '<button type="button" class="think-hd-btn js-think-expand" data-msg-id="' + R.escHtml(msg.id) + '" data-action="expand-think">[+ EXPAND]</button>' +
          '<button type="button" class="think-hd-btn js-think-collapse" data-msg-id="' + R.escHtml(msg.id) + '" data-action="toggle-think">[- HIDE]</button>' +
        '</div>' +
      '</div>' +
      '<div class="think-tail js-think-tail"></div>';

    thinkRow.appendChild(thinkChipBar);
    thinkRow.appendChild(thinkBox);

    const toolRow = document.createElement('div');
    toolRow.className = 'tool-row js-tool-row';
    toolRow.hidden = true;

    const ansActs = document.createElement('div');
    ansActs.className = 'ans-acts-bar js-ans-acts';
    ansActs.hidden = true;
    ansActs.innerHTML =
      '<button type="button" class="msg-act-btn js-msg-branch" data-action="branch" data-msg-id="' + R.escHtml(msg.id) + '"' + (isAsstTmp ? ' hidden' : '') + (state.streaming ? ' disabled' : '') + ' title="Fork into a new chat including this answer">[FORK]</button>' +
      '<button type="button" class="msg-copy-btn js-asst-copy" data-copy-msg="assistant" data-msg-id="' + R.escHtml(msg.id) + '" title="Copy answer (Markdown)">[COPY]</button>';

    const bubble = document.createElement('div');
    bubble.className = 'msg-body msg-bubble js-msg-bubble';

    const ansEl = document.createElement('div');
    ansEl.className = 'md-body js-ans';
    const frozenBox = document.createElement('div');
    frozenBox.className = 'js-frozen-blocks';
    const tailBox = document.createElement('div');
    tailBox.className = 'js-tail-block';
    ansEl.appendChild(frozenBox);
    ansEl.appendChild(tailBox);

    const errEl = document.createElement('div');
    errEl.className = 'msg-error-note js-err';
    errEl.hidden = true;

    bubble.appendChild(ansEl);
    bubble.appendChild(errEl);

    const waitLine = document.createElement('div');
    waitLine.className = 'stream-wait-line js-wait-line';
    waitLine.hidden = true;
    waitLine.innerHTML = '<span class="ans-waiting">Reading…</span><span class="stream-cursor"></span>';

    const footer = document.createElement('div');
    footer.className = 'msg-footer js-footer';

    node.appendChild(head);
    node.appendChild(thinkRow);
    node.appendChild(toolRow);
    node.appendChild(ansActs);
    node.appendChild(bubble);
    node.appendChild(waitLine);
    node.appendChild(footer);
    patchAssistantNode(node, msg);
    return node;
  }

  function appendInlineCursor(container) {
    if (!container) return;
    const old = container.querySelector('.stream-cursor');
    if (old) old.remove();
    const cur = document.createElement('span');
    cur.className = 'stream-cursor';
    // Attach cursor inline inside last text-bearing block instead of on its own line.
    const candidates = container.querySelectorAll('p, li, h1, h2, h3, h4, h5, h6, blockquote');
    if (candidates.length > 0) {
      candidates[candidates.length - 1].appendChild(cur);
    } else {
      container.appendChild(cur);
    }
  }

  function patchWaitLine(node, msg) {
    if (!node || !msg) return;
    const waitEl = node.querySelector('.js-wait-line');
    if (!waitEl) return;
    const hasThink = !!(msg.reasoning_content && msg.reasoning_content.length > 0);
    const hasTools = Array.isArray(msg.tool_records) && msg.tool_records.length > 0;
    const show = !!msg._streaming && !msg.content && !msg._error && !hasThink && !hasTools;
    waitEl.hidden = !show;
    if (!show) return;
    const mode = state.selectedEffort === 'persist' ? 'persist' : 'prefill';
    if (waitEl.dataset.waitMode !== mode) {
      waitEl.dataset.waitMode = mode;
      const svg = mode === 'persist'
        ? '<svg class="px" width="18" height="12" viewBox="0 0 20 14" aria-hidden="true"><rect class="osc-bar" x="1" y="2" width="2" height="11" fill="#ff7b29"/><rect class="osc-bar" x="5" y="2" width="2" height="11" fill="#ffd97d"/><rect class="osc-bar" x="9" y="2" width="2" height="11" fill="#ff7b29"/><rect class="osc-bar" x="13" y="2" width="2" height="11" fill="#ffd97d"/><rect class="osc-bar" x="17" y="2" width="2" height="11" fill="#ef5350"/></svg>'
        : '<svg class="px act-icon-prefill" width="20" height="10" viewBox="0 0 20 10" aria-hidden="true"><rect x="0" y="0" width="20" height="10" fill="#1e2733"/><rect x="1" y="1" width="18" height="8" fill="#0d1218"/><g class="reel-dot"><rect x="3" y="3" width="4" height="4" fill="#61a5ff"/><rect x="4" y="4" width="2" height="2" fill="#0d1218"/><rect x="4" y="2" width="2" height="1" fill="#b7d4ff"/></g><g class="reel-dot2"><rect x="13" y="3" width="4" height="4" fill="#61a5ff"/><rect x="14" y="4" width="2" height="2" fill="#0d1218"/><rect x="14" y="2" width="2" height="1" fill="#b7d4ff"/></g><rect x="8" y="4" width="4" height="2" fill="#39d353"/></svg>';
      const lbl = mode === 'persist' ? 'PERSIST · Reading…' : 'Reading…';
      waitEl.innerHTML = '<span class="wait-activity-strip" data-mode="' + mode + '">' + svg + '<span>' + lbl + '</span></span>';
    }
  }

  function isToolGroupOpen(msg) {
    if (state.toolGroupOpenOverride.has(msg.id)) {
      return state.toolGroupOpenOverride.get(msg.id);
    }
    return !!msg._streaming && !msg.content;
  }

  function isRecallTool(tr) {
    return !!(tr && (tr.name === 'chat_recall' || tr.name === 'memory_recall'));
  }

  function getRecallQueryText(tr) {
    const args = tr && tr.arguments;
    if (!args || typeof args !== 'object') return '';
    if (typeof args.query === 'string' && args.query.trim()) return args.query.trim();
    if (Array.isArray(args.queries) && args.queries.length > 0) {
      return args.queries.map(function (q) { return String(q || '').trim(); }).filter(Boolean).join(', ');
    }
    return '';
  }

  function classifyToolGroupKind(recs) {
    let hasRecall = false;
    let hasOther = false;
    for (const r of recs) {
      if (isRecallTool(r)) hasRecall = true;
      else hasOther = true;
    }
    if (hasRecall && hasOther) return 'mixed';
    if (hasRecall) return 'recall';
    return 'web';
  }

  function formatToolSummaryLabel(recs) {
    const n = recs.length;
    const kind = classifyToolGroupKind(recs);
    const prefix = kind === 'recall' ? '🧠 RECALL' : (kind === 'mixed' ? '🔧 TOOLS' : '🌐 WEB');
    let sumMs = 0;
    for (const r of recs) sumMs += Math.max(0, Number((r && r.duration_ms) || 0));
    const durPart = sumMs > 0 ? (' · ' + fmtDurShort(sumMs)) : '';
    if (n === 1) {
      const r = recs[0];
      if (r.ok === false) return '[' + prefix + ' · 1 call (1 err)' + durPart + ' ▸]';
      if ((r.name === 'web_search' || isRecallTool(r)) && r.count > 0) {
        return '[' + prefix + ' · 1 call · ' + r.count + (r.count === 1 ? ' hit' : ' hits') + durPart + ' ▸]';
      }
      return '[' + prefix + ' · 1 call' + durPart + ' ▸]';
    }
    let okCnt = 0;
    let errCnt = 0;
    for (const r of recs) {
      if (r.ok === false) errCnt++;
      else okCnt++;
    }
    if (errCnt > 0) return '[' + prefix + ' · ' + n + ' calls (' + okCnt + ' ok, ' + errCnt + ' err)' + durPart + ' ▸]';
    return '[' + prefix + ' · ' + n + ' calls' + durPart + ' ▸]';
  }

  function patchThinkOnly(node, msg) {
    patchWaitLine(node, msg);
    const thinkRow = node.querySelector('.js-think-row');
    const thinkChipBar = node.querySelector('.think-chip-bar');
    const thinkChip = node.querySelector('.js-think-chip');
    const thinkBox = node.querySelector('.js-think-box');
    const thinkTail = node.querySelector('.js-think-tail');
    const thinkHdLbl = node.querySelector('.js-think-hd-lbl');
    const thinkExpBtn = node.querySelector('.js-think-expand');
    if (!thinkRow || !thinkChip || !thinkBox || !thinkTail) return;

    const hasThink = !!(msg.reasoning_content && msg.reasoning_content.length > 0);
    thinkRow.hidden = !hasThink;
    if (!hasThink) return;

    const isOpen = isThinkBoxOpen(msg);
    const isFullExp = state.thinkFullExpanded.has(msg.id);
    const lines = countLines(msg.reasoning_content);

    if (thinkChipBar) thinkChipBar.hidden = isOpen;
    thinkChip.hidden = false;
    thinkChip.textContent = formatThinkChipLabel(msg);
    thinkChip.classList.toggle('active', !!msg._thinkingActive);
    thinkChip.setAttribute('aria-expanded', isOpen ? 'true' : 'false');

    thinkBox.hidden = !isOpen;
    thinkBox.classList.toggle('is-live', !!msg._thinkingActive);
    if (thinkHdLbl) {
      const toks = msg.think_tokens > 0 ? msg.think_tokens : Math.max(1, Math.round(msg.reasoning_content.length / 4));
      thinkHdLbl.textContent = (msg._thinkingActive ? '● [THINK LIVE] · ' : '[THINK] · ') + toks + 't';
    }
    if (thinkExpBtn) {
      thinkExpBtn.classList.toggle('expanded', isFullExp);
      thinkExpBtn.textContent = isFullExp ? '[- 3L]' : (lines > 3 ? '[+ EXPAND · ' + lines + 'L]' : '[+ EXPAND]');
    }
    if (isOpen) {
      const paused = state.thinkScrollPaused.has(msg.id);
      const prevTop = thinkTail.scrollTop;
      if (thinkTail.textContent !== msg.reasoning_content) {
        thinkTail.textContent = msg.reasoning_content;
      }
      thinkTail.classList.toggle('expanded', isFullExp);
      if (!isFullExp) {
        if (paused) thinkTail.scrollTop = prevTop;
        else thinkTail.scrollTop = thinkTail.scrollHeight;
      }
    }
  }

  function patchAnswerBlocks(ansEl, msg) {
    if (!ansEl) return;
    const bubble = ansEl.closest('.js-msg-bubble');
    const art = ansEl.closest('article.msg-block');
    if (bubble) {
      bubble.hidden = !msg.content && !msg._error;
      const ansActsBar = art && art.querySelector('.js-ans-acts');
      if (ansActsBar) ansActsBar.hidden = bubble.hidden;
    }
    if (art) patchWaitLine(art, msg);
    let frozenBox = ansEl.querySelector('.js-frozen-blocks');
    let tailBox = ansEl.querySelector('.js-tail-block');
    if (!frozenBox || !tailBox) {
      ansEl.innerHTML = '';
      frozenBox = document.createElement('div');
      frozenBox.className = 'js-frozen-blocks';
      tailBox = document.createElement('div');
      tailBox.className = 'js-tail-block';
      ansEl.appendChild(frozenBox);
      ansEl.appendChild(tailBox);
    }

    if (!msg.content) {
      frozenBox.innerHTML = '';
      tailBox.innerHTML = '';
      return;
    }

    const vOpts = { preserveVerified: Array.isArray(msg.tool_records) && msg.tool_records.length > 0 };
    if (!msg._streaming) {
      // Finalized message: keep any already-frozen blocks intact and finalize tail once.
      const prevFrozen = state.streamFrozenKeys.get(msg.id);
      if (prevFrozen && frozenBox.children.length > 0) {
        const parts = R.splitStableBlocks(msg.content, vOpts);
        for (let i = frozenBox.children.length; i < parts.frozen.length; i++) {
          const blk = document.createElement('div');
          blk.className = 'md-blk';
          blk.dataset.blkKey = parts.frozen[i].key;
          R.renderInto(blk, parts.frozen[i].text, { finalize: true, preserveVerified: vOpts.preserveVerified });
          frozenBox.appendChild(blk);
        }
        R.renderInto(tailBox, parts.tail, { finalize: true, preserveVerified: vOpts.preserveVerified });
        R.finalizeContainer(ansEl);
        state.streamFrozenKeys.delete(msg.id);
      } else {
        frozenBox.innerHTML = '';
        R.renderInto(tailBox, msg.content, { finalize: true, preserveVerified: vOpts.preserveVerified });
      }
      return;
    }

    // Active streaming: freeze completed top-level blocks permanently; patch ONLY trailing block!
    const parts = R.splitStableBlocks(msg.content, vOpts);
    let frozenKeys = state.streamFrozenKeys.get(msg.id);
    if (!frozenKeys) {
      frozenKeys = [];
      state.streamFrozenKeys.set(msg.id, frozenKeys);
    }
    for (let i = frozenKeys.length; i < parts.frozen.length; i++) {
      const f = parts.frozen[i];
      const blk = document.createElement('div');
      blk.className = 'md-blk';
      blk.dataset.blkKey = f.key;
      R.renderInto(blk, f.text, { finalize: true, preserveVerified: vOpts.preserveVerified });
      frozenBox.appendChild(blk);
      frozenKeys.push(f.key);
    }
    const stableTail = R.stabilizeStreamingTail(parts.tail);
    R.renderInto(tailBox, stableTail, { finalize: false, preserveVerified: vOpts.preserveVerified });
    appendInlineCursor(tailBox);
  }

  function patchAssistantMeta(node, msg) {
    const effortEl = node.querySelector('.js-effort');
    if (effortEl) {
      const eff = String(msg.effort_used || '').toUpperCase();
      effortEl.textContent = eff;
      effortEl.hidden = !eff;
    }
    const timeEl = node.querySelector('.js-time');
    if (timeEl) timeEl.textContent = fmtTimeShort(msg.created_at);

    const errEl = node.querySelector('.js-err');
    if (errEl) {
      if (msg._error) {
        errEl.hidden = false;
        errEl.textContent = msg._error;
        const b = errEl.closest('.js-msg-bubble');
        if (b) b.hidden = false;
        const aBar = node.querySelector('.js-ans-acts');
        if (aBar) aBar.hidden = false;
      } else {
        errEl.hidden = true;
        errEl.textContent = '';
      }
    }
    patchWaitLine(node, msg);

    const footer = node.querySelector('.js-footer');
    if (footer) {
      const parts = [];
      if (msg.decode_tps > 0) parts.push('<strong>' + Math.round(Number(msg.decode_tps)) + ' tok/s</strong>');
      const totalMs = Number(msg.total_ms || 0);
      const thinkMs = Number(msg.think_ms || 0);
      let toolMs = Number(msg.tool_ms || 0);
      if (toolMs <= 0 && Array.isArray(msg.tool_records)) {
        for (const tr of msg.tool_records) toolMs += Math.max(0, Number((tr && tr.duration_ms) || 0));
      }
      if (totalMs > 0) parts.push('<span>' + fmtDurShort(totalMs) + ' total</span>');
      if (thinkMs > 0) parts.push('<span>' + fmtDurShort(thinkMs) + ' think</span>');
      if (toolMs > 0) {
        const tKind = Array.isArray(msg.tool_records) && msg.tool_records.length > 0
          ? classifyToolGroupKind(msg.tool_records)
          : 'tools';
        const tLbl = tKind === 'web' ? 'web' : (tKind === 'recall' ? 'recall' : 'tools');
        parts.push('<span>' + fmtDurShort(toolMs) + ' ' + tLbl + '</span>');
      }
      footer.innerHTML = parts.join('<span>·</span>');
      const tipParts = [];
      if (msg.prompt_tokens > 0) tipParts.push('Prompt ' + msg.prompt_tokens);
      if (msg.think_tokens > 0) tipParts.push('Think ' + msg.think_tokens);
      if (msg.answer_tokens > 0) tipParts.push('Answer ' + msg.answer_tokens);
      if (msg.cached_tokens > 0) tipParts.push('Cache Hit ' + msg.cached_tokens);
      if (totalMs > 0) tipParts.push('Total ' + fmtDurShort(totalMs));
      if (thinkMs > 0) tipParts.push('Think ' + fmtDurShort(thinkMs));
      if (toolMs > 0) tipParts.push('Tools ' + fmtDurShort(toolMs));
      footer.title = tipParts.join(' · ');
      footer.hidden = parts.length === 0;
    }
  }

  function syncWebModeSelect() {
    const sel = el('web-mode-select');
    if (sel) sel.value = state.webMode || 'off';
  }

  function renderAutoImgBtn() {
    const b = el('btn-auto-img-toggle');
    if (!b) return;
    b.textContent = state.autoImg ? 'ON' : 'CLICK TO LOAD';
    b.className = 'ctl-btn ' + (state.autoImg ? 'ok' : 'neutral');
  }

  function renderCtxPrefsUi() {
    const toggleBtn = el('btn-ctx-loc-toggle');
    const locInp = el('mcp-ctx-location');
    const autoCmpBtn = el('btn-auto-compact-toggle');
    const on = state.ctxPrefs ? state.ctxPrefs.inject_date_location !== false : true;
    const autoCmpOn = state.ctxPrefs ? state.ctxPrefs.auto_compaction !== false : true;
    if (toggleBtn) {
      toggleBtn.textContent = on ? 'ON' : 'OFF';
      toggleBtn.className = 'ctl-btn ' + (on ? 'ok' : 'neutral');
    }
    if (autoCmpBtn) {
      autoCmpBtn.textContent = autoCmpOn ? 'ON' : 'OFF';
      autoCmpBtn.className = 'ctl-btn ' + (autoCmpOn ? 'ok' : 'neutral');
    }
    if (locInp && locInp !== document.activeElement) {
      locInp.value = (state.ctxPrefs && state.ctxPrefs.location) ? state.ctxPrefs.location : '';
      locInp.placeholder = state.inferredLocation ? ('Auto: ' + state.inferredLocation) : 'e.g. Austria or Lower Austria, Austria';
    }
  }

  async function loadMcpStatus() {
    try {
      const data = await apiJson('/api/mcp/status');
      state.mcpStatus = data;
      if (data && data.context_prefs && typeof data.context_prefs === 'object') {
        state.ctxPrefs = {
          inject_date_location: data.context_prefs.inject_date_location !== false,
          location: String(data.context_prefs.location || ''),
          timezone: String(data.context_prefs.timezone || ''),
          auto_compaction: data.context_prefs.auto_compaction !== false
        };
      }
      renderMcpModal();
    } catch (_) {}
  }

  function renderMcpModal() {
    renderAutoImgBtn();
    renderCtxPrefsUi();
    const box = el('mcp-status-list');
    if (!box) return;
    const st = state.mcpStatus;
    if (!st) {
      box.textContent = 'MCP status unavailable.';
      return;
    }
    if (!st.enabled) {
      box.innerHTML = '<div class="mcp-prov-row"><span>MCP Hub</span><span class="mcp-badge off">DISABLED (--no-mcp)</span></div>';
      return;
    }
    const provs = st.providers || {};
    const rows = Object.keys(provs).map(function (k) {
      const p = provs[k];
      const cls = p.ready ? 'mcp-badge' : (k === 'tinyfish' ? 'mcp-badge warn' : 'mcp-badge off');
      const txt = p.ready ? ('READY' + (p.source === 'env' ? ' (ENV)' : (p.source === 'config' ? ' (KEY)' : ''))) : (k === 'tinyfish' ? 'KEY NEEDED' : 'UNCONFIGURED');
      return '<div class="mcp-prov-row"><span>' + R.escHtml(p.label || k) + '</span><span class="' + cls + '">' + R.escHtml(txt) + '</span></div>';
    });
    box.innerHTML = rows.join('');
  }

  async function loadImageViaProxy(btn, userClicked) {
    if (!btn) return;
    const url = btn.dataset.loadImgUrl || '';
    const alt = btn.dataset.loadImgAlt || 'image';
    if (!/^https?:\/\//i.test(url)) return;
    btn.disabled = true;
    btn.textContent = '[...]';
    try {
      const resp = await fetch('/api/image-proxy?url=' + encodeURIComponent(url) + '&clicked=' + (userClicked ? '1' : '0'));
      if (!resp.ok) {
        const err = await resp.json().catch(function () { return {}; });
        throw new Error(err.error || ('HTTP ' + resp.status));
      }
      const blob = await resp.blob();
      const objUrl = URL.createObjectURL(blob);
      state.blobUrls.add(objUrl);
      const wrap = btn.closest('.img-chip-wrap');
      if (wrap) {
        const tbtn = document.createElement('button');
        tbtn.type = 'button';
        tbtn.className = 'att-thumb-btn';
        tbtn.dataset.lightboxSrc = objUrl;
        tbtn.dataset.lightboxTitle = alt;
        tbtn.innerHTML =
          '<img class="att-thumb-img" src="' + objUrl + '" alt="' + R.escHtml(alt) + '">' +
          '<span class="att-thumb-cap">' + R.escHtml(alt) + '</span>';
        wrap.replaceWith(tbtn);
      }
    } catch (err) {
      btn.disabled = false;
      btn.classList.add('err');
      btn.textContent = '[BLOCKED]';
      btn.title = String(err.message || err);
    }
  }

  function maybeAutoLoadSearchImages(ansEl) {
    if (!state.autoImg || !ansEl) return;
    const allowed = new Set();
    for (const m of state.messages) {
      for (const tr of (m.tool_records || [])) {
        for (const u of (tr.urls || [])) {
          if (typeof u === 'string' && !u.includes('?')) allowed.add(u);
        }
      }
    }
    if (allowed.size === 0) return;
    ansEl.querySelectorAll('button[data-load-img-url]').forEach(function (btn) {
      const u = btn.dataset.loadImgUrl || '';
      if (allowed.has(u) && !u.includes('?')) loadImageViaProxy(btn, false);
    });
  }

  function patchToolsOnly(node, msg) {
    patchWaitLine(node, msg);
    const toolRow = node.querySelector('.js-tool-row');
    if (!toolRow) return;
    const recs = Array.isArray(msg.tool_records) ? msg.tool_records : [];
    toolRow.hidden = recs.length === 0;
    if (recs.length === 0) {
      toolRow.innerHTML = '';
      return;
    }
    const isOpen = isToolGroupOpen(msg);
    const groupKind = classifyToolGroupKind(recs);
    const anyRunning = !!msg._streaming && recs.some(function (r) { return r.content === 'Running…' || r.ok === undefined; });
    const modemHtml = anyRunning
      ? '<span class="web-modem-fx is-live" aria-hidden="true"><span class="web-rxtx"><i class="tx"></i><i class="rx"></i></span><span class="web-pkt-lane"><span class="web-pkt-dot"></span><span class="web-pkt-dot p2"></span></span></span>'
      : '';
    if (!isOpen) {
      const hasErr = recs.some(function (r) { return r.ok === false; });
      toolRow.innerHTML =
        '<div class="tool-chip-bar">' +
          '<button type="button" class="tool-summary-chip' + (groupKind === 'recall' ? ' recall' : '') + (hasErr ? ' has-err' : '') + '" data-action="toggle-tools" data-msg-id="' + R.escHtml(msg.id) + '" aria-expanded="false">' +
            R.escHtml(formatToolSummaryLabel(recs)) + modemHtml +
          '</button>' +
        '</div>';
      return;
    }

    const prevBody = toolRow.querySelector('.tool-group-body');
    const prevBodyTop = prevBody ? prevBody.scrollTop : null;
    const prevBodyAtBottom = prevBody
      ? ((prevBody.scrollHeight - prevBody.scrollTop - prevBody.clientHeight) <= 10)
      : true;
    toolRow.querySelectorAll('.tool-detail-box[data-tool-id]').forEach(function (d) {
      if (!d.hidden) state.toolDetailScrollTop.set(d.dataset.toolId, d.scrollTop);
    });

    const showAll = state.toolGroupShowAll.has(msg.id);
    const wheelScroll = showAll && state.toolGroupWheelScroll.has(msg.id);
    const visible = (!showAll && recs.length > 3) ? recs.slice(-3) : recs;
    const skipped = recs.length - visible.length;
    const hdTag = groupKind === 'recall' ? 'RECALL' : (groupKind === 'mixed' ? 'TOOLS' : 'WEB');
    const hdLbl = (msg._streaming ? ('● [' + hdTag + ' LIVE] · ') : ('[' + hdTag + '] · ')) + recs.length + (recs.length === 1 ? ' call' : ' calls');
    const expandBtn = recs.length > 3
      ? '<button type="button" class="tool-hd-btn' + (showAll ? ' expanded' : '') + '" data-action="expand-tools" data-msg-id="' + R.escHtml(msg.id) + '">' + (showAll ? '[- 3]' : '[+ ALL (' + recs.length + ')]') + '</button>'
      : '';
    const earlierHtml = skipped > 0
      ? '<div class="tool-earlier-note">… +' + skipped + ' earlier ' + (skipped === 1 ? 'call' : 'calls') + ' (↑ scroll)</div>'
      : '';

    const itemsHtml = visible.map(function (tr) {
      const isItemOpen = state.openToolIds.has(tr.id);
      const isRec = isRecallTool(tr);
      const qOrU = isRec ? getRecallQueryText(tr) : ((tr.arguments && (tr.arguments.query || tr.arguments.url)) || '');
      const shortArg = qOrU.length > 42 ? (qOrU.slice(0, 41) + '…') : qOrU;
      const hitsTxt = (tr.name === 'web_search' || isRec) && tr.count > 0 ? (' · ' + tr.count + (tr.count === 1 ? ' hit' : ' hits')) : '';
      const statusTxt = tr.ok === false ? (' · ERR') : '';
      const glyph = isItemOpen ? '▾' : '▸';
      const label = isRec
        ? ('[🧠 RECALL · ' + tr.name + (shortArg ? (' · "' + shortArg + '"') : '') + hitsTxt + statusTxt + ' ' + glyph + ']')
        : ('[🌐 WEB · ' + (tr.provider_label || tr.provider || 'web') + (shortArg ? (' · "' + shortArg + '"') : '') + hitsTxt + statusTxt + ' ' + glyph + ']');
      const detail = tr.ok === false ? (tr.error || tr.content || 'error') : (tr.content || '');
      const saveBtn = (!isRec && tr.ok !== false && tr.content && tr.content !== 'Running…')
        ? '<button type="button" class="tool-save-btn" data-save-tool-mem="' + R.escHtml(tr.id) + '" data-msg-id="' + R.escHtml(msg.id) + '" title="Save to Memory Bank">💾 SAVE</button>'
        : '';
      return (
        '<div class="tool-item-wrap">' +
          '<div class="tool-item-bar">' +
            '<button type="button" class="tool-chip' + (isRec ? ' recall' : '') + (tr.ok === false ? ' err' : '') + '" data-toggle-tool="' + R.escHtml(tr.id) + '" data-msg-id="' + R.escHtml(msg.id) + '">' + R.escHtml(label) + '</button>' +
            saveBtn +
          '</div>' +
          '<pre class="tool-detail-box" data-tool-id="' + R.escHtml(tr.id) + '"' + (isItemOpen ? '' : ' hidden') + '>' + R.escHtml(detail) + '</pre>' +
        '</div>'
      );
    }).join('');

    toolRow.innerHTML =
      '<div class="tool-group-box" data-msg-id="' + R.escHtml(msg.id) + '" data-skipped="' + skipped + '">' +
        '<div class="tool-group-hd">' +
          '<span>' + R.escHtml(hdLbl) + modemHtml + '</span>' +
          '<div class="tool-hd-actions">' +
            expandBtn +
            '<button type="button" class="tool-hd-btn" data-action="toggle-tools" data-msg-id="' + R.escHtml(msg.id) + '">[- HIDE]</button>' +
          '</div>' +
        '</div>' +
        '<div class="tool-group-body' + (wheelScroll ? ' wheel-scroll' : '') + '" data-msg-id="' + R.escHtml(msg.id) + '">' +
          earlierHtml +
          itemsHtml +
        '</div>' +
      '</div>';

    const nextBody = toolRow.querySelector('.tool-group-body.wheel-scroll');
    if (nextBody) {
      const savedTop = state.toolBodyScrollTop.has(msg.id) ? state.toolBodyScrollTop.get(msg.id) : prevBodyTop;
      if (savedTop !== null && savedTop !== undefined && !prevBodyAtBottom) {
        nextBody.scrollTop = savedTop;
      } else if (state.toolBodyScrollTop.has(msg.id)) {
        nextBody.scrollTop = state.toolBodyScrollTop.get(msg.id);
      } else {
        nextBody.scrollTop = nextBody.scrollHeight;
      }
    }
    toolRow.querySelectorAll('.tool-detail-box[data-tool-id]').forEach(function (d) {
      if (!d.hidden && state.toolDetailScrollTop.has(d.dataset.toolId)) {
        d.scrollTop = state.toolDetailScrollTop.get(d.dataset.toolId);
      }
    });
  }

  function patchAssistantNode(node, msg, opts) {
    const o = opts || {};
    if (o.meta !== false) patchAssistantMeta(node, msg);
    if (o.think !== false) patchThinkOnly(node, msg);
    if (o.tools !== false) patchToolsOnly(node, msg);
    if (o.answer !== false) {
      const ansEl = node.querySelector('.js-ans');
      patchAnswerBlocks(ansEl, msg);
      if (!msg._streaming) maybeAutoLoadSearchImages(ansEl);
    }
  }

  function renderTranscriptFull() {
    revokeTrackedBlobUrls();
    const empty = el('empty-state');
    const list = el('msg-list');
    if (!list) return;
    list.innerHTML = '';
    if (state.messages.length === 0) {
      if (empty) empty.hidden = false;
      return;
    }
    if (empty) empty.hidden = true;
    const frag = document.createDocumentFragment();
    for (const msg of state.messages) {
      frag.appendChild(createMessageNode(msg));
    }
    list.appendChild(frag);
  }

  function appendMessageNode(msg) {
    const empty = el('empty-state');
    const list = el('msg-list');
    if (empty) empty.hidden = true;
    if (!list) return null;
    const node = createMessageNode(msg);
    list.appendChild(node);
    return node;
  }

  function schedulePatchAssistant(msg, myGen) {
    // Throttle streaming DOM patches to <= once every 50 ms.
    const now = Date.now();
    const elapsed = now - state.streamLastPatchMs;
    const run = function () {
      state.streamPatchTimer = null;
      if (myGen !== undefined && myGen !== state.streamGen) return;
      state.streamLastPatchMs = Date.now();
      const list = el('msg-list');
      if (!list) return;
      const node = list.querySelector('article[data-msg-id="' + msg.id + '"]');
      if (node) {
        patchAssistantNode(node, msg, { meta: false, think: !!msg._thinkingActive, answer: !msg._thinkingActive });
      } else {
        appendMessageNode(msg);
      }
      applyAutoScroll();
    };
    if (elapsed >= 50 && state.streamPatchTimer === null) {
      run();
    } else if (state.streamPatchTimer === null) {
      state.streamPatchTimer = setTimeout(run, Math.max(10, 50 - elapsed));
    }
  }

  function patchAssistantNow(msg, opts) {
    if (state.streamPatchTimer !== null) {
      clearTimeout(state.streamPatchTimer);
      state.streamPatchTimer = null;
    }
    state.streamLastPatchMs = Date.now();
    const list = el('msg-list');
    if (!list) return;
    const node = list.querySelector('article[data-msg-id="' + msg.id + '"]');
    if (node) patchAssistantNode(node, msg, opts);
    else appendMessageNode(msg);
    applyAutoScroll();
  }

  // ---- Streaming SSE Send ----
  function setStreamingUi(on) {
    state.streaming = on;
    el('app-shell').toggleAttribute('data-streaming', on);
    const sendBtn = el('btn-send');
    const stopBtn = el('btn-stop');
    const crtLed = el('crt-led');
    if (sendBtn) sendBtn.hidden = on;
    if (stopBtn) stopBtn.hidden = !on;
    if (crtLed) crtLed.className = on ? 'led a' : 'led g';
    document.querySelectorAll('button.js-msg-rewind, button.js-msg-branch').forEach(function (b) {
      b.disabled = on;
    });
    if (on) disarmRewind();
    renderEngineStatus();
  }

  function stopStream() {
    state.streamGen++;
    if (state.streamPatchTimer !== null) {
      clearTimeout(state.streamPatchTimer);
      state.streamPatchTimer = null;
    }
    if (state.streamAbort) {
      try { state.streamAbort.abort(); } catch (_) {}
      state.streamAbort = null;
    }
    stopRuntimeCountdown();
    setStreamingUi(false);
  }

  function autoResizeComposer() {
    const ta = el('composer-input');
    if (!ta) return;
    ta.style.height = 'auto';
    const next = Math.min(180, Math.max(36, ta.scrollHeight));
    ta.style.height = next + 'px';
  }

  async function setWebMode(nextMode, persist) {
    const clean = String(nextMode || 'off').trim().toLowerCase();
    if (!['off', 'auto', 'tinyfish', 'ddg'].includes(clean)) return false;
    state.webMode = clean;
    const webSel = el('web-mode-select');
    if (webSel) webSel.value = clean;
    if (persist && state.activeChatId) {
      try {
        const u = await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId), {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ web_mode: state.webMode })
        });
        state.activeChat = Object.assign({}, state.activeChat || {}, u);
      } catch (err) {
        setStatus('Web mode update failed: ' + err.message, true, 3000);
        return false;
      }
    }
    setStatus('Web mode: ' + state.webMode.toUpperCase(), false, 2000);
    return true;
  }

  function openSettingsModal() {
    const mcpModal = el('mcp-modal');
    if (!mcpModal) return;
    mcpModal.hidden = false;
    applyChatSize();
    loadMcpStatus();
    loadSystemPromptSettings(false);
  }

  async function compactChatById(chatId) {
    const id = chatId || state.activeChatId;
    if (!id) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    const pressWrap = el('compact-press-wrap');
    const pressSvg = el('compact-press-svg');
    if (pressWrap && pressSvg && id === state.activeChatId) {
      pressWrap.hidden = false;
      pressSvg.classList.remove('done');
      pressSvg.classList.add('running');
    }
    setStatus('Compacting…', false, 4000);
    try {
      const resp = await fetch('/api/chats/' + encodeURIComponent(id) + '/compact', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sync: true })
      });
      const res = await resp.json().catch(function () { return {}; });
      if (resp.status === 409 || res.status === 'busy') {
        if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
        setStatus('Compaction already running', true, 3000);
      } else if (res.status === 'done') {
        setStatus('Compacted', false, 2500);
        if (id === state.activeChatId) {
          await loadCompactionStatus(id);
          playFx(el('epoch-badge'), 'recall');
          if (pressWrap && pressSvg) {
            pressSvg.classList.remove('running');
            pressSvg.classList.add('done');
            setTimeout(function () { pressSvg.classList.remove('done'); pressWrap.hidden = true; }, 1100);
          }
        }
      } else if (res.status === 'noop') {
        if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
        setStatus('Nothing to compact yet', false, 2500);
      } else if (res.status === 'disabled') {
        if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
        setStatus('Compaction disabled', false, 2500);
      } else {
        if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
        setStatus('Compact failed: ' + (res.reason || res.error || ('HTTP ' + resp.status)), true, 4000);
      }
    } catch (err) {
      if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
      setStatus('Compact failed: ' + err.message, true, 4000);
    }
  }

  async function retitleChatById(chatId) {
    const id = chatId || state.activeChatId;
    if (!id) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    setStatus('Retitling…', false, 3000);
    try {
      const res = await apiJson('/api/chats/' + encodeURIComponent(id) + '/retitle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ force: true })
      });
      if (res && res.scheduled) {
        setStatus('Retitling in background…', false, 2500);
        scheduleLivePoll(700);
      } else {
        setStatus('Need at least 1 reply to retitle.', true, 3000);
      }
    } catch (err) {
      setStatus('Retitle failed: ' + err.message, true, 3500);
    }
  }

  function parseDurationToSeconds(raw) {
    const s = String(raw || '').trim().toLowerCase();
    if (!s) return null;
    if (s === 'off' || s === 'none' || s === '0' || s === 'unlimited') return 0;
    const m = /^(\d+(?:\.\d+)?)\s*(s|sec|m|min|h|hr)?$/.exec(s);
    if (!m) return null;
    const num = Number(m[1]);
    if (!Number.isFinite(num) || num < 0) return null;
    const unit = m[2] || 'm';
    let secs = num * 60;
    if (unit === 's' || unit === 'sec') secs = num;
    else if (unit === 'h' || unit === 'hr') secs = num * 3600;
    return Math.max(0, Math.min(86400, Math.round(secs)));
  }

  function fmtMaxRunLabel(secs) {
    const v = Number(secs || 0);
    if (v <= 0) return 'No limit';
    if (v % 3600 === 0) return (v / 3600) + 'h';
    if (v % 60 === 0) return (v / 60) + 'm';
    return v + 's';
  }

  // ---- Extensible Slash-Command Registry & Upward Popover ----
  const SLASH_MAX_VISIBLE = 5;
  const SLASH_COMMANDS = [];

  function registerSlashCommand(def) {
    if (!def || !def.name) return;
    const norm = Object.assign({
      name: String(def.name).trim().toLowerCase().replace(/^\/+/, ''),
      usage: '',
      cat: 'CHAT',
      desc: '',
      aliases: [],
      priority: 50,
      requiresArg: false,
      allowWhileStreaming: false,
      argOptions: null,
      run: null
    }, def);
    norm.name = String(norm.name).trim().toLowerCase().replace(/^\/+/, '');
    norm.aliases = Array.isArray(norm.aliases)
      ? norm.aliases.map(function (a) { return String(a).trim().toLowerCase(); }).filter(Boolean)
      : [];
    const idx = SLASH_COMMANDS.findIndex(function (c) { return c.name === norm.name; });
    if (idx >= 0) SLASH_COMMANDS[idx] = norm;
    else SLASH_COMMANDS.push(norm);
  }

  registerSlashCommand({
    name: 'compact',
    cat: 'CHAT',
    priority: 1,
    desc: 'Compact older turns into a lossless epoch',
    aliases: ['compaction', 'komprimieren', 'epoch'],
    run: function () { return compactChatById(state.activeChatId); }
  });
  registerSlashCommand({
    name: 'effort',
    usage: '<level>',
    cat: 'EFFORT',
    priority: 2,
    desc: 'Set reasoning effort (none/low/high/max/persist)',
    aliases: ['reasoning', 'think-level', 'denkzeit', 'mode'],
    requiresArg: true,
    allowWhileStreaming: true,
    argOptions: function () {
      return [
        { value: 'none', desc: 'Answer right away (0 think)', active: state.selectedEffort === 'none' },
        { value: 'low', desc: 'Think briefly (768t cap)', active: state.selectedEffort === 'low' },
        { value: 'high', desc: 'Think it through (default)', active: state.selectedEffort === 'high' },
        { value: 'max', desc: 'Deepest reasoning', active: state.selectedEffort === 'max' },
        { value: 'persist', desc: 'Keep working on hard problems', active: state.selectedEffort === 'persist' }
      ];
    },
    run: async function (arg) {
      const val = String(arg || '').trim().toLowerCase();
      if (!['none', 'low', 'high', 'max', 'persist'].includes(val)) {
        setStatus('Usage: /effort none | low | high | max | persist', true, 3000);
        return;
      }
      await selectEffort(val);
      setStatus('Effort: ' + val.toUpperCase(), false, 2000);
    }
  });
  registerSlashCommand({
    name: 'persist',
    usage: '[limit]',
    cat: 'EFFORT',
    priority: 3,
    desc: 'Switch to PERSIST mode (optional max run, e.g. 30m)',
    aliases: ['persistent', 'deep', 'marathon'],
    allowWhileStreaming: true,
    argOptions: function () {
      return [
        { value: '15m', desc: 'Persist with 15m max run', active: state.selectedEffort === 'persist' && Number(state.maxRuntimeS) === 900 },
        { value: '30m', desc: 'Persist with 30m max run', active: state.selectedEffort === 'persist' && Number(state.maxRuntimeS) === 1800 },
        { value: '1h', desc: 'Persist with 1h max run', active: state.selectedEffort === 'persist' && Number(state.maxRuntimeS) === 3600 },
        { value: '2h', desc: 'Persist with 2h max run', active: state.selectedEffort === 'persist' && Number(state.maxRuntimeS) === 7200 },
        { value: 'off', desc: 'Persist with no time limit', active: state.selectedEffort === 'persist' && Number(state.maxRuntimeS) === 0 }
      ];
    },
    run: async function (arg) {
      const raw = String(arg || '').trim();
      if (raw) {
        const secs = parseDurationToSeconds(raw);
        if (secs === null) {
          setStatus('Invalid duration: ' + raw + ' (use e.g. 15m, 30m, 2h, off)', true, 3000);
          return;
        }
        await selectEffort('persist', { maxRuntimeS: secs });
        setStatus('PERSIST · MAX RUN ' + fmtMaxRunLabel(secs), false, 2200);
      } else {
        await selectEffort('persist');
        setStatus('Effort: PERSIST (' + fmtMaxRunLabel(state.maxRuntimeS) + ')', false, 2200);
      }
    }
  });
  registerSlashCommand({
    name: 'web',
    usage: '<mode>',
    cat: 'TOOLS',
    priority: 4,
    desc: 'Set Web & MCP search mode (auto/off/tinyfish/ddg)',
    aliases: ['mcp', 'internet', 'search-web', 'tinyfish', 'ddg'],
    requiresArg: true,
    allowWhileStreaming: true,
    argOptions: function () {
      return [
        { value: 'auto', desc: 'TinyFish when configured, DDG fallback', active: state.webMode === 'auto' },
        { value: 'off', desc: 'Disable web search tools', active: state.webMode === 'off' },
        { value: 'tinyfish', desc: 'Force TinyFish MCP provider', active: state.webMode === 'tinyfish' },
        { value: 'ddg', desc: 'Force DuckDuckGo built-in search', active: state.webMode === 'ddg' }
      ];
    },
    run: function (arg) {
      const val = String(arg || '').trim().toLowerCase();
      if (!['auto', 'off', 'tinyfish', 'ddg'].includes(val)) {
        setStatus('Usage: /web auto | off | tinyfish | ddg', true, 3000);
        return;
      }
      return setWebMode(val, true);
    }
  });
  async function forkChatAtMessage(msgId) {
    if (state.streaming || !state.activeChatId || !msgId) return false;
    const cid = state.activeChatId;
    try {
      const res = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/branch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message_id: msgId })
      });
      if (!res || !res.chat || !res.chat.id) return false;
      if (res.draft) {
        saveDraftForChat(res.chat.id, res.draft.content || '', Array.isArray(res.draft.attachments) ? res.draft.attachments : []);
      }
      await loadChats();
      await openChat(res.chat.id);
      playFx(el('tape-glyph'), 'branch');
      setStatus('Forked chat', false, 2000);
      if (el('composer-input')) el('composer-input').focus();
      return true;
    } catch (_) {
      setStatus("Couldn't save. Try again.", true, 4000);
      return false;
    }
  }

  async function executeRollbackToMessage(cid, msgId, planTok, touchesMemories) {
    const resp = await fetch('/api/chats/' + encodeURIComponent(cid) + '/rollback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message_id: msgId, plan: planTok })
    });
    const data = await resp.json().catch(function () { return {}; });
    if (resp.status === 409) {
      if (data.error === 'changed' && data.plan) {
        armRewindButton(cid, msgId, data);
        setStatus('History changed — click again to rewind', true, 3000);
      } else {
        setStatus('Wait for reply to finish', true, 3000);
      }
      return false;
    }
    if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));
    const cmp = el('composer-input');
    const existingTxt = cmp ? cmp.value : '';
    const draftTxt = (data.draft && data.draft.content) ? String(data.draft.content) : '';
    const mergedTxt = draftTxt
      ? (existingTxt ? (draftTxt + '\n\n' + existingTxt) : draftTxt)
      : existingTxt;
    const mergedAtts = state.pendingAttachments.slice();
    const seenIds = new Set(mergedAtts.map(function (a) { return a.id; }));
    for (const a of ((data.draft && Array.isArray(data.draft.attachments)) ? data.draft.attachments : [])) {
      if (!seenIds.has(a.id)) {
        mergedAtts.push(a);
        seenIds.add(a.id);
      }
    }
    saveDraftForChat(cid, mergedTxt, mergedAtts);
    await openChat(cid);
    playFx(el('tape-glyph'), 'rewind');
    if (touchesMemories) memAccess('write');
    await loadMemories();
    await loadProjects();
    await loadChats();
    if (cmp) cmp.focus();
    return true;
  }

  async function rewindChatToMessageImmediate(msgId) {
    if (state.streaming || !state.activeChatId || !msgId) return false;
    const cid = state.activeChatId;
    try {
      const preview = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/rollback?message_id=' + encodeURIComponent(msgId));
      if (!preview || !preview.plan) {
        setStatus('Nothing to rewind.', true, 2500);
        return false;
      }
      const touchesMem = Number(preview.memories_affected || 0) > 0 || Number(preview.memories_restored || 0) > 0;
      const ok = await executeRollbackToMessage(cid, msgId, preview.plan, touchesMem);
      if (ok) setStatus('Rewound prompt to composer', false, 2000);
      return ok;
    } catch (_) {
      setStatus("Couldn't rewind. Try again.", true, 3500);
      return false;
    }
  }

  function _persistedMessagesByRole(role) {
    return (Array.isArray(state.messages) ? state.messages : []).filter(function (m) {
      return m && m.id && !String(m.id).startsWith('tmp-') && (!role || m.role === role);
    });
  }

  function _clipSlashPreview(text, maxLen) {
    const clean = String(text || '').replace(/\s+/g, ' ').trim();
    if (!clean) return '(empty)';
    return clean.length > maxLen ? (clean.slice(0, maxLen - 1) + '…') : clean;
  }

  registerSlashCommand({
    name: 'fork',
    usage: '[turn]',
    cat: 'CHAT',
    priority: 5,
    desc: 'Fork chat into a new copy (default: latest reply)',
    aliases: ['branch', 'abzweigen', 'clone', 'dup'],
    argOptions: function () {
      const assts = _persistedMessagesByRole('assistant');
      if (!assts.length) return [];
      const out = [];
      for (let i = assts.length - 1; i >= 0; i--) {
        const m = assts[i];
        const turnNum = i + 1;
        out.push({
          value: String(turnNum),
          desc: 'Turn ' + turnNum + ': ' + _clipSlashPreview(m.content, 44),
          active: i === assts.length - 1,
          tag: i === assts.length - 1 ? 'LATEST' : ('T' + turnNum)
        });
      }
      return out;
    },
    run: async function (arg) {
      if (!state.activeChatId) {
        setStatus('Open a chat first.', true, 2500);
        return;
      }
      const assts = _persistedMessagesByRole('assistant');
      const allMsgs = _persistedMessagesByRole(null);
      if (!allMsgs.length) {
        setStatus('Nothing to fork yet.', true, 2500);
        return;
      }
      const raw = String(arg || '').trim().toLowerCase();
      let target = assts.length ? assts[assts.length - 1] : allMsgs[allMsgs.length - 1];
      if (raw && raw !== 'last' && raw !== 'latest') {
        const idx = parseInt(raw, 10);
        if (!Number.isInteger(idx) || idx < 1 || idx > assts.length) {
          setStatus('Usage: /fork [1–' + Math.max(1, assts.length) + ']', true, 3000);
          return;
        }
        target = assts[idx - 1];
      }
      await forkChatAtMessage(target.id);
    }
  });
  registerSlashCommand({
    name: 'rewind',
    usage: '[turn]',
    cat: 'CHAT',
    priority: 6,
    desc: 'Rewind to a prompt and edit it (default: last prompt)',
    aliases: ['rollback', 'undo', 'zurück', 'edit-last'],
    argOptions: function () {
      const users = _persistedMessagesByRole('user');
      const allMsgs = _persistedMessagesByRole(null);
      if (!users.length) return [];
      const out = [];
      for (let i = users.length - 1; i >= 0; i--) {
        const m = users[i];
        const turnNum = i + 1;
        const pos = allMsgs.findIndex(function (x) { return x.id === m.id; });
        const dropCnt = pos >= 0 ? (allMsgs.length - pos) : 1;
        out.push({
          value: String(turnNum),
          desc: 'Turn ' + turnNum + ': ' + _clipSlashPreview(m.content, 44),
          active: i === users.length - 1,
          tag: dropCnt + (dropCnt === 1 ? ' MSG' : ' MSGS')
        });
      }
      return out;
    },
    run: async function (arg) {
      if (!state.activeChatId) {
        setStatus('Open a chat first.', true, 2500);
        return;
      }
      const users = _persistedMessagesByRole('user');
      if (!users.length) {
        setStatus('Nothing to rewind yet.', true, 2500);
        return;
      }
      const raw = String(arg || '').trim().toLowerCase();
      let target = users[users.length - 1];
      if (raw && raw !== 'last' && raw !== 'latest') {
        const idx = parseInt(raw, 10);
        if (!Number.isInteger(idx) || idx < 1 || idx > users.length) {
          setStatus('Usage: /rewind [1–' + users.length + ']', true, 3000);
          return;
        }
        target = users[idx - 1];
      }
      await rewindChatToMessageImmediate(target.id);
    }
  });
  registerSlashCommand({
    name: 'new',
    cat: 'CHAT',
    priority: 7,
    desc: 'Start a new chat',
    aliases: ['new-chat', 'neu', 'clear'],
    run: async function () {
      await createNewChat();
      const cmp = el('composer-input');
      if (cmp) cmp.focus();
    }
  });
  registerSlashCommand({
    name: 'stop-think',
    cat: 'LIVE',
    priority: 8,
    desc: 'Close [THINK] and answer now',
    aliases: ['think', 'close-think', 'answer', 'answer-now', 'force-think'],
    allowWhileStreaming: true,
    run: function () { return sendEngineControl('close-think'); }
  });
  registerSlashCommand({
    name: 'abort',
    cat: 'LIVE',
    priority: 9,
    desc: 'Abort active generation immediately',
    aliases: ['stop', 'cancel', 'abbrechen', 'kill'],
    allowWhileStreaming: true,
    run: function () { return sendEngineControl('abort'); }
  });
  registerSlashCommand({
    name: 'maxrun',
    usage: '<limit>',
    cat: 'EFFORT',
    priority: 10,
    desc: 'Set MAX RUN time limit (off/5m/15m/30m/1h/2h/4h)',
    aliases: ['timeout', 'limit', 'runtime', 'timer', 'max-run'],
    requiresArg: true,
    allowWhileStreaming: true,
    argOptions: function () {
      const cur = Number(state.maxRuntimeS || 0);
      return [
        { value: 'off', desc: 'No runtime limit', active: cur === 0 },
        { value: '5m', desc: '5 minutes', active: cur === 300 },
        { value: '15m', desc: '15 minutes', active: cur === 900 },
        { value: '30m', desc: '30 minutes', active: cur === 1800 },
        { value: '1h', desc: '1 hour', active: cur === 3600 },
        { value: '2h', desc: '2 hours', active: cur === 7200 },
        { value: '4h', desc: '4 hours', active: cur === 14400 }
      ];
    },
    run: function (arg) {
      const secs = parseDurationToSeconds(arg);
      if (secs === null) {
        setStatus('Usage: /maxrun off | 5m | 15m | 30m | 1h | 2h | 4h', true, 3000);
        return;
      }
      const MAXRUN_PRESETS = [0, 300, 900, 1800, 3600, 7200, 14400];
      state.maxRunCustomOpen = !MAXRUN_PRESETS.includes(secs);
      setMaxRuntime(secs, true);
      setStatus('MAX RUN: ' + fmtMaxRunLabel(secs), false, 2000);
    }
  });
  registerSlashCommand({
    name: 'temp',
    usage: '<0.0-2.0>',
    cat: 'EFFORT',
    priority: 9,
    desc: 'Set sampling temperature',
    aliases: ['temperature', 'temperatur'],
    requiresArg: true,
    allowWhileStreaming: true,
    argOptions: function () {
      const cur = Number(state.temperature).toFixed(1);
      return [
        { value: '0.0', desc: 'Deterministic / greedy', active: cur === '0.0' },
        { value: '0.2', desc: 'Focused & factual', active: cur === '0.2' },
        { value: '0.6', desc: 'Balanced default', active: cur === '0.6' },
        { value: '0.8', desc: 'More varied phrasing', active: cur === '0.8' },
        { value: '1.0', desc: 'Creative sampling', active: cur === '1.0' }
      ];
    },
    run: function (arg) {
      const num = Number(String(arg || '').trim().replace(',', '.'));
      if (!Number.isFinite(num) || num < 0 || num > 2) {
        setStatus('Usage: /temp 0.0 – 2.0', true, 3000);
        return;
      }
      setTemperature(num, true);
      setStatus('TEMP: ' + state.temperature.toFixed(1), false, 2000);
    }
  });
  registerSlashCommand({
    name: 'retitle',
    cat: 'CHAT',
    priority: 10,
    desc: 'Regenerate active chat title with AI',
    aliases: ['title', 'titel', 'rename'],
    allowWhileStreaming: true,
    run: function () { return retitleChatById(state.activeChatId); }
  });
  registerSlashCommand({
    name: 'sys',
    cat: 'UI',
    priority: 11,
    desc: 'Open System Prompt Editor',
    aliases: ['system', 'prompt', 'system-prompt'],
    allowWhileStreaming: true,
    run: function () { openSysPromptModal('global'); }
  });
  registerSlashCommand({
    name: 'settings',
    cat: 'UI',
    priority: 12,
    desc: 'Open Studio & MCP Settings',
    aliases: ['config', 'einstellungen', 'mcp-settings', 'mcp'],
    allowWhileStreaming: true,
    run: function () { openSettingsModal(); }
  });

  window.MegaSlotSlash = {
    register: registerSlashCommand,
    list: function () { return SLASH_COMMANDS.slice(); }
  };

  function findExactSlashCommand(token) {
    const t = String(token || '').trim().toLowerCase();
    if (!t) return null;
    for (let i = 0; i < SLASH_COMMANDS.length; i++) {
      if (SLASH_COMMANDS[i].name === t) return SLASH_COMMANDS[i];
    }
    for (let i = 0; i < SLASH_COMMANDS.length; i++) {
      if (SLASH_COMMANDS[i].aliases.includes(t)) return SLASH_COMMANDS[i];
    }
    return null;
  }

  function effectiveSlashPriority(cmd) {
    const liveActive = !!(state.streaming || state.engineBusy);
    if (liveActive && cmd.cat === 'LIVE') {
      return cmd.priority - 100;
    }
    return cmd.priority;
  }

  function matchSlashCommands(query) {
    const q = String(query || '').trim().toLowerCase();
    const scored = [];
    for (let i = 0; i < SLASH_COMMANDS.length; i++) {
      const cmd = SLASH_COMMANDS[i];
      if (!q) {
        scored.push({ cmd: cmd, score: 100, prio: effectiveSlashPriority(cmd) });
        continue;
      }
      let score = 0;
      if (cmd.name === q) score = 100;
      else if (cmd.name.startsWith(q)) score = 85;
      else if (cmd.aliases.some(function (a) { return a === q; })) score = 78;
      else if (cmd.aliases.some(function (a) { return a.startsWith(q); })) score = 68;
      else if (cmd.name.includes(q)) score = 55;
      else if (cmd.aliases.some(function (a) { return a.includes(q); })) score = 45;
      else if (cmd.desc.toLowerCase().includes(q)) score = 25;
      if (score > 0) {
        scored.push({ cmd: cmd, score: score, prio: effectiveSlashPriority(cmd) });
      }
    }
    scored.sort(function (a, b) {
      if (b.score !== a.score) return b.score - a.score;
      return a.prio - b.prio;
    });
    return scored.map(function (s) { return s.cmd; });
  }

  function closeSlashMenu(dismissValue) {
    state.slashOpen = false;
    state.slashItems = [];
    state.slashActiveIdx = 0;
    if (dismissValue !== undefined) state.slashDismissedVal = dismissValue;
    const menu = el('slash-menu');
    if (menu) {
      menu.hidden = true;
      menu.innerHTML = '';
    }
    const ta = el('composer-input');
    if (ta) {
      ta.setAttribute('aria-expanded', 'false');
      ta.removeAttribute('aria-activedescendant');
    }
  }

  function formatSlashMeta(total, activeIdx, mode) {
    if (total > SLASH_MAX_VISIBLE) {
      return (activeIdx + 1) + ' / ' + total + ' · ↑↓ · ENTER';
    }
    if (mode === 'arg') {
      return total + (total === 1 ? ' OPTION' : ' OPTIONS') + ' · ENTER';
    }
    return total + (total === 1 ? ' MATCH' : ' MATCHES') + ' · ENTER';
  }

  function syncSlashActiveRow(scrollIntoView) {
    const menu = el('slash-menu');
    const ta = el('composer-input');
    if (!menu || !state.slashItems.length) return;
    const activeIdx = state.slashActiveIdx;
    let activeBtn = null;
    menu.querySelectorAll('.slash-item').forEach(function (btn, idx) {
      const act = idx === activeIdx;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-selected', act ? 'true' : 'false');
      if (act) activeBtn = btn;
    });
    const metaEl = menu.querySelector('.slash-menu-meta');
    if (metaEl) {
      metaEl.textContent = formatSlashMeta(state.slashItems.length, activeIdx, state.slashMode);
    }
    if (ta) ta.setAttribute('aria-activedescendant', 'slash-opt-' + activeIdx);
    if (scrollIntoView && activeBtn) {
      const listEl = menu.querySelector('.slash-menu-list');
      if (listEl) {
        const top = activeBtn.offsetTop;
        const bottom = top + activeBtn.offsetHeight;
        if (top < listEl.scrollTop) {
          listEl.scrollTop = top;
        } else if (bottom > listEl.scrollTop + listEl.clientHeight) {
          listEl.scrollTop = bottom - listEl.clientHeight;
        }
      }
    }
  }

  function renderSlashMenu(headerTitle) {
    const menu = el('slash-menu');
    const ta = el('composer-input');
    if (!menu || !state.slashItems.length) {
      closeSlashMenu();
      return;
    }
    if (state.slashActiveIdx < 0 || state.slashActiveIdx >= state.slashItems.length) {
      state.slashActiveIdx = 0;
    }
    const metaText = formatSlashMeta(state.slashItems.length, state.slashActiveIdx, state.slashMode);
    const rows = state.slashItems.map(function (item, idx) {
      const isAct = idx === state.slashActiveIdx;
      const optId = 'slash-opt-' + idx;
      const usageHtml = item.usage ? '<span class="slash-usage">' + R.escHtml(item.usage) + '</span>' : '';
      const tagClass = item.tagActive ? 'slash-tag is-on' : 'slash-tag';
      return (
        '<button type="button" class="slash-item' + (isAct ? ' active' : '') + '"' +
        ' id="' + optId + '"' +
        ' role="option"' +
        ' aria-selected="' + (isAct ? 'true' : 'false') + '"' +
        ' data-slash-idx="' + idx + '"' +
        ' data-cat="' + R.escHtml(item.cat || 'CHAT') + '">' +
          '<span class="slash-item-main">' +
            '<span class="slash-cmd">' + R.escHtml(item.label) + '</span>' +
            usageHtml +
            '<span class="slash-desc">' + R.escHtml(item.desc) + '</span>' +
          '</span>' +
          '<span class="' + tagClass + '">' + R.escHtml(item.tag) + '</span>' +
        '</button>'
      );
    }).join('');
    menu.innerHTML =
      '<div class="slash-menu-hd">' +
        '<span>' + R.escHtml(headerTitle) + '</span>' +
        '<span class="slash-menu-meta">' + R.escHtml(metaText) + '</span>' +
      '</div>' +
      '<div class="slash-menu-list">' + rows + '</div>';
    menu.hidden = false;
    state.slashOpen = true;
    const listEl = menu.querySelector('.slash-menu-list');
    if (listEl) listEl.scrollTop = 0;
    if (ta) {
      ta.setAttribute('aria-expanded', 'true');
      ta.setAttribute('aria-activedescendant', 'slash-opt-' + state.slashActiveIdx);
    }
  }

  function updateSlashMenu() {
    const ta = el('composer-input');
    if (!ta) return;
    const raw = ta.value || '';
    if (!raw.startsWith('/') || raw.includes('\n')) {
      state.slashDismissedVal = null;
      closeSlashMenu();
      return;
    }
    if (state.slashDismissedVal !== null && state.slashDismissedVal === raw) {
      closeSlashMenu(raw);
      return;
    }
    state.slashDismissedVal = null;

    // Argument mode: `/cmd <argQuery>`
    const argMatch = /^\/([^\s]+)\s+(.*)$/.exec(raw);
    if (argMatch) {
      const cmd = findExactSlashCommand(argMatch[1]);
      if (!cmd || typeof cmd.argOptions !== 'function') {
        closeSlashMenu();
        return;
      }
      const qArg = argMatch[2].trim().toLowerCase();
      const allOpts = cmd.argOptions() || [];
      const scoredOpts = [];
      for (let i = 0; i < allOpts.length; i++) {
        const opt = allOpts[i];
        const vLow = String(opt.value || '').toLowerCase();
        const dLow = String(opt.desc || '').toLowerCase();
        let sc = 0;
        if (!qArg) sc = 100;
        else if (vLow === qArg) sc = 100;
        else if (vLow.startsWith(qArg)) sc = 85;
        else if (vLow.includes(qArg)) sc = 60;
        else if (qArg.length >= 2 && dLow.includes(qArg)) sc = 25;
        if (sc > 0) scoredOpts.push({ opt: opt, sc: sc, idx: i });
      }
      scoredOpts.sort(function (a, b) {
        if (b.sc !== a.sc) return b.sc - a.sc;
        return a.idx - b.idx;
      });
      const filtered = scoredOpts.map(function (x) { return x.opt; });
      if (!filtered.length) {
        closeSlashMenu();
        return;
      }
      state.slashMode = 'arg';
      state.slashItems = filtered.map(function (opt) {
        return {
          mode: 'arg',
          cmd: cmd,
          argValue: opt.value,
          label: '/' + cmd.name + ' ' + opt.value,
          usage: '',
          desc: opt.desc || '',
          cat: cmd.cat,
          tag: opt.tag || (opt.active ? 'ACTIVE' : cmd.cat),
          tagActive: !!opt.active
        };
      });
      state.slashActiveIdx = 0;
      renderSlashMenu('/' + cmd.name.toUpperCase() + ' OPTIONS');
      return;
    }

    // Command search mode: `/query`
    const cmdMatch = /^\/([^\s]*)$/.exec(raw);
    if (!cmdMatch) {
      closeSlashMenu();
      return;
    }
    const qCmd = cmdMatch[1];
    const allMatches = matchSlashCommands(qCmd);
    if (!allMatches.length) {
      closeSlashMenu();
      return;
    }
    state.slashMode = 'cmd';
    state.slashItems = allMatches.map(function (cmd) {
      return {
        mode: 'cmd',
        cmd: cmd,
        argValue: '',
        label: '/' + cmd.name,
        usage: cmd.usage || '',
        desc: cmd.desc || '',
        cat: cmd.cat,
        tag: cmd.cat,
        tagActive: false
      };
    });
    state.slashActiveIdx = 0;
    renderSlashMenu('COMMANDS');
  }

  function clearComposerSlashText() {
    const ta = el('composer-input');
    if (ta) {
      ta.value = '';
      autoResizeComposer();
      saveDraftForChat(state.activeChatId, '', state.pendingAttachments);
    }
    closeSlashMenu();
  }

  async function executeSlashCommand(cmd, arg) {
    if (!cmd || typeof cmd.run !== 'function') return;
    if (state.streaming && !cmd.allowWhileStreaming) {
      setStatus('Wait for active turn to finish (or /abort)', true, 3000);
      return;
    }
    clearComposerSlashText();
    await cmd.run(arg);
  }

  function applySlashSelection(item, viaTab) {
    const ta = el('composer-input');
    if (!item || !ta) return;
    if (item.mode === 'arg') {
      if (viaTab) {
        ta.value = '/' + item.cmd.name + ' ' + item.argValue;
        autoResizeComposer();
        updateSlashMenu();
      } else {
        executeSlashCommand(item.cmd, item.argValue);
      }
      return;
    }
    // Command mode
    if (viaTab) {
      ta.value = '/' + item.cmd.name + (typeof item.cmd.argOptions === 'function' ? ' ' : '');
      autoResizeComposer();
      updateSlashMenu();
      return;
    }
    if (item.cmd.requiresArg) {
      ta.value = '/' + item.cmd.name + ' ';
      autoResizeComposer();
      updateSlashMenu();
      ta.focus();
      return;
    }
    executeSlashCommand(item.cmd, '');
  }

  function tryExecuteSlashInput(rawText) {
    const trimmed = String(rawText || '').trim();
    if (!trimmed.startsWith('/') || trimmed.includes('\n')) return false;
    const m = /^\/([^\s]+)(?:\s+(.*))?$/.exec(trimmed);
    if (!m) return false;
    const cmd = findExactSlashCommand(m[1]);
    if (!cmd) return false;
    const arg = (m[2] || '').trim();
    if (cmd.requiresArg && !arg) {
      const ta = el('composer-input');
      if (ta) {
        ta.value = '/' + cmd.name + ' ';
        autoResizeComposer();
        state.slashDismissedVal = null;
        updateSlashMenu();
        ta.focus();
      }
      return true;
    }
    executeSlashCommand(cmd, arg);
    return true;
  }

  function moveSlashSelection(delta) {
    if (!state.slashOpen || !state.slashItems.length) return;
    const n = state.slashItems.length;
    state.slashActiveIdx = (state.slashActiveIdx + delta + n) % n;
    syncSlashActiveRow(true);
  }

  async function sendMessage() {
    const ta = el('composer-input');
    const content = (ta && ta.value || '').trim();
    const sentAtts = state.pendingAttachments.slice();
    if (content && tryExecuteSlashInput(content)) return;
    if ((!content && sentAtts.length === 0) || state.streaming) return;

    if (!state.activeChatId) {
      await createNewChat();
      if (!state.activeChatId) return;
    }

    ta.value = '';
    clearDraftForChat(state.activeChatId);
    state.pendingAttachments = [];
    renderPendingAttachments();
    autoResizeComposer();
    state.autoScrollPaused = false;
    renderAutoScrollBtn();

    const chatId = state.activeChatId;
    const tempUserId = 'tmp-user-' + Date.now();
    const userMsg = {
      id: tempUserId,
      role: 'user',
      content: content,
      attachments: sentAtts,
      effort_used: state.selectedEffort,
      created_at: Date.now() / 1000
    };
    state.messages.push(userMsg);
    const userNode = appendMessageNode(userMsg);
    playFx(el('btn-send'), 'send-launch');
    playFx(el('send-spark-trail'), 'send-burst');
    playFx(userNode, 'msg-in');

    const placeholderAsstId = 'tmp-asst-' + Date.now();
    const asstMsg = {
      id: placeholderAsstId,
      role: 'assistant',
      content: '',
      reasoning_content: '',
      effort_used: state.selectedEffort,
      think_tokens: 0,
      answer_tokens: 0,
      think_ms: 0,
      decode_tps: 0,
      prompt_tokens: 0,
      cached_tokens: 0,
      created_at: Date.now() / 1000,
      _streaming: true,
      _thinkingActive: false,
      _error: ''
    };
    state.messages.push(asstMsg);
    state.activeStreamMsgId = asstMsg.id;
    let asstNode = appendMessageNode(asstMsg);
    applyAutoScroll();

    setStreamingUi(true);
    state.sendStartMs = performance.now();
    state.firstDeltaMs = null;
    state.ssePhase = 'prefill';
    state.lastTurnThinkTokens = 0;
    state.lastTurnAnswerTokens = 0;
    state.activeToolCount = 0;
    state.activeToolStartMs = 0;
    state.activeToolProvider = '';
    state.lastHudSeq = null;
    state.lastHudPhaseRank = PHASE_RANK.prefill;
    renderLiveHud();
    scheduleLivePoll(100);
    const myGen = ++state.streamGen;
    const myAbort = new AbortController();
    state.streamAbort = myAbort;

    const body = {
      content: content,
      effort: state.selectedEffort,
      temperature: state.temperature,
      max_runtime_s: Number(state.maxRuntimeS || 0),
      web_mode: state.webMode || 'off',
      attachment_ids: sentAtts.map(function (a) { return a.id; }),
      client_timezone: (state.ctxPrefs && state.ctxPrefs.timezone) || state.inferredTz || '',
      client_location: (state.ctxPrefs && state.ctxPrefs.location) || state.inferredLocation || ''
    };
    if (body.max_runtime_s > 0) startRuntimeCountdown(body.max_runtime_s);

    try {
      const resp = await fetch('/api/chats/' + encodeURIComponent(chatId) + '/messages', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify(body),
        signal: myAbort.signal
      });
      if (myGen !== state.streamGen) return;
      if (!resp.ok || !resp.body) {
        const errJson = await resp.json().catch(function () { return {}; });
        throw new Error(errJson.error || ('HTTP ' + resp.status));
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';

      while (true) {
        const res = await reader.read();
        if (myGen !== state.streamGen) {
          try { await reader.cancel(); } catch (_) {}
          return;
        }
        if (res.done) break;
        buf += dec.decode(res.value, { stream: true }).replace(/\r\n/g, '\n');

        let splitIdx;
        while ((splitIdx = buf.indexOf('\n\n')) >= 0) {
          if (myGen !== state.streamGen) return;
          const frame = buf.slice(0, splitIdx);
          buf = buf.slice(splitIdx + 2);
          let evtName = 'message';
          const dataLines = [];
          for (const line of frame.split('\n')) {
            if (line.startsWith('event:')) evtName = line.slice(6).trim();
            else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
          }
          if (dataLines.length === 0) continue;
          let payload;
          try { payload = JSON.parse(dataLines.join('\n')); } catch (_) { continue; }

          if (evtName === 'meta') {
            if (payload.user_message && userNode) {
              userMsg.id = payload.user_message.id;
              userNode.dataset.msgId = userMsg.id;
              userNode.querySelectorAll('[data-msg-id]').forEach(function (n) {
                n.dataset.msgId = userMsg.id;
              });
              userNode.querySelectorAll('.js-msg-rewind').forEach(function (n) {
                n.hidden = false;
              });
            }
            if (payload.assistant_message_id) {
              asstMsg.id = payload.assistant_message_id;
              state.activeStreamMsgId = asstMsg.id;
              if (asstNode) {
                asstNode.dataset.msgId = asstMsg.id;
                asstNode.querySelectorAll('[data-msg-id]').forEach(function (n) {
                  n.dataset.msgId = asstMsg.id;
                });
                asstNode.querySelectorAll('.js-msg-branch').forEach(function (n) {
                  n.hidden = false;
                });
              }
            }
            if (payload.title && state.activeChat) {
              state.activeChat.title = payload.title;
              updateActiveHeader();
            }
            if (typeof payload.max_runtime_s === 'number' && payload.max_runtime_s > 0) {
              startRuntimeCountdown(payload.max_runtime_s);
            }
            state.lastEffortRef = payload.effort_used || state.selectedEffort;
            renderEffortControls();
            if (Array.isArray(payload.injected_memory_ids) && payload.injected_memory_ids.length > 0) {
              memAccess('read');
              payload.injected_memory_ids.forEach(function (id) { playFx(memCard(id), 'recall'); });
            }
          } else if (evtName === 'memory_saved') {
            memAccess('write');
            loadMemories().then(function () {
              if (payload.memory) playFx(memCard(payload.memory.id), 'slot');
            });
            loadProjects();
            if (payload.memory) {
              setStatus('Saved', false, 2000);
            }
          } else if (evtName === 'runtime_cap') {
            state.runtimeCapPhase = payload.phase || 'close-think';
            renderRuntimeCountdown();
            setStatus(payload.message || 'MAX RUN reached', true, 5000);
          } else if (evtName === 'tool_call') {
            state.activeToolCount++;
            if (!state.activeToolStartMs) state.activeToolStartMs = performance.now();
            state.activeToolProvider = (payload.name === 'chat_recall' || payload.name === 'memory_recall') ? 'RECALL' : (payload.provider_label || payload.provider || 'WEB');
            renderLiveHud();
            if (!Array.isArray(asstMsg.tool_records)) asstMsg.tool_records = [];
            asstMsg.tool_records.push({
              id: payload.id,
              name: payload.name,
              arguments: payload.arguments || {},
              provider: payload.provider,
              provider_label: payload.provider_label,
              ok: true,
              content: 'Running…',
              count: 0,
              urls: []
            });
            patchAssistantNow(asstMsg, { meta: false, think: false, tools: true, answer: false });
          } else if (evtName === 'tool_result') {
            state.activeToolCount = Math.max(0, state.activeToolCount - 1);
            if (state.activeToolCount === 0) state.activeToolStartMs = 0;
            renderLiveHud();
            if (!Array.isArray(asstMsg.tool_records)) asstMsg.tool_records = [];
            const idxT = asstMsg.tool_records.findIndex(function (x) { return x.id === payload.id; });
            if (idxT >= 0) asstMsg.tool_records[idxT] = payload;
            else asstMsg.tool_records.push(payload);
            patchAssistantNow(asstMsg, { meta: false, think: false, tools: true, answer: false });
          } else if (evtName === 'think_delta') {
            if (state.firstDeltaMs === null && state.sendStartMs > 0) {
              state.firstDeltaMs = performance.now() - state.sendStartMs;
            }
            state.ssePhase = 'thinking';
            if (!asstMsg._thinkingActive) {
              asstMsg._thinkingActive = true;
            }
            asstMsg.reasoning_content += String(payload.delta || '');
            state.lastTurnThinkTokens = Math.max(1, Math.round(asstMsg.reasoning_content.length / 4));
            renderLiveHud();
            schedulePatchAssistant(asstMsg, myGen);
          } else if (evtName === 'think_done') {
            asstMsg._thinkingActive = false;
            if (typeof payload.think_tokens === 'number') {
              asstMsg.think_tokens = payload.think_tokens;
              state.lastTurnThinkTokens = payload.think_tokens;
            }
            if (typeof payload.think_ms === 'number') asstMsg.think_ms = payload.think_ms;
            renderLiveHud();
            patchAssistantNow(asstMsg);
          } else if (evtName === 'content_delta') {
            if (state.firstDeltaMs === null && state.sendStartMs > 0) {
              state.firstDeltaMs = performance.now() - state.sendStartMs;
            }
            state.ssePhase = 'decoding';
            const wasEmpty = !asstMsg.content;
            const wasThinking = !!asstMsg._thinkingActive;
            asstMsg.content += String(payload.delta || '');
            state.lastTurnAnswerTokens = Math.max(1, Math.round(asstMsg.content.length / 4));
            renderLiveHud();
            if (wasThinking || wasEmpty) {
              asstMsg._thinkingActive = false;
              patchAssistantNow(asstMsg, { meta: false, think: wasThinking, tools: wasEmpty, answer: true });
            } else {
              schedulePatchAssistant(asstMsg, myGen);
            }
          } else if (evtName === 'done') {
            asstMsg._thinkingActive = false;
            asstMsg._streaming = false;
            if (payload.message) {
              Object.assign(asstMsg, payload.message);
            }
            if (payload.chat) {
              state.activeChat = Object.assign({}, state.activeChat || {}, payload.chat);
              updateActiveHeader();
            }
            patchAssistantNow(asstMsg);
            if (asstNode) playFx(asstNode.querySelector('.msg-foot'), 'done-flash');
            renderEffortControls();
            setChonkSticky('done', 1400);
            setStatus('Done', false, 2000);
          } else if (evtName === 'error') {
            asstMsg._thinkingActive = false;
            asstMsg._streaming = false;
            asstMsg._error = payload.message || 'Upstream error';
            if (payload.saved_message) {
              Object.assign(asstMsg, payload.saved_message);
            }
            patchAssistantNow(asstMsg);
            setChonkSticky('error', 1500);
            setStatus('Error: ' + asstMsg._error, true, 5000);
          }
        }
      }
    } catch (err) {
      if (myGen !== state.streamGen) return;
      asstMsg._thinkingActive = false;
      asstMsg._streaming = false;
      if (err.name === 'AbortError') {
        asstMsg._error = asstMsg.content || asstMsg.reasoning_content ? 'Stopped (partial output saved).' : 'Stopped.';
        setChonkSticky('error', 1200);
        setStatus('Stopped', false, 2000);
      } else {
        asstMsg._error = String(err.message || err);
        setChonkSticky('error', 1500);
        setStatus('Error: ' + asstMsg._error, true, 5000);
      }
      patchAssistantNow(asstMsg);
    } finally {
      if (myGen === state.streamGen) {
        asstMsg._streaming = false;
        asstMsg._thinkingActive = false;
        state.livePollGen++;
        state.ssePhase = 'idle';
        state.engineBusy = false;
        state.engineQueued = false;
        state.lastHudSeq = null;
        state.lastHudPhaseRank = 0;
        if (state.engineLive && state.engineLive.busy && (!state.engineLive.client || state.engineLive.client === 'megaslot-studio')) {
          state.engineLive = Object.assign({}, state.engineLive, {
            busy: false,
            seq: null,
            client: null,
            phase: 'idle',
            prefill_tps: null,
            prefill_pct: null,
            prefill_eta_s: null,
            prefill_done: null,
            prefill_total: null,
            decode_tps: null,
            think_tokens: null,
            answer_tokens: null,
            prompt_tokens: null,
            prefix_hit: null,
            prefix_hit_pct: null
          });
        }
        state.activeToolCount = 0;
        state.activeToolStartMs = 0;
        state.queueWaitStartMs = 0;
        state.activeStreamMsgId = null;
        state.streamAbort = null;
        stopRuntimeCountdown();
        setStreamingUi(false);
        renderLiveHud();
        if (!state.engineBusy) pollEngineStatus();
        scheduleLivePoll(150);
        loadChats();
        if (state.activeChatId) loadCompactionStatus(state.activeChatId);
      }
    }
  }

  async function sendEngineControl(action) {
    try {
      const payload = {};
      if (state.engineLive && state.engineLive.busy && state.engineLive.seq > 0) {
        payload.turn_seq = state.engineLive.seq;
      }
      await apiJson('/api/engine/' + action, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      setStatus(action === 'abort' ? 'Stopped' : 'Answering now…', false, 2000);
    } catch (err) {
      setStatus('Engine control (' + action + '): ' + err.message, true, 4000);
    }
    if (action === 'abort' && state.streaming) {
      stopStream();
    }
  }

  // ---- Event Delegation & Boot ----
  function bindEvents() {
    window.addEventListener('resize', applyUiScale);
    window.addEventListener('beforeunload', revokeTrackedBlobUrls);
    el('btn-scale-toggle').addEventListener('click', cycleUiScale);
    el('btn-new-chat').addEventListener('click', function () {
      playFx(el('btn-new-chat'), 'press');
      createNewChat();
    });
    el('btn-font-toggle').addEventListener('click', function () {
      state.readingFont = state.readingFont === 'mono' ? 'sans' : 'mono';
      try { localStorage.setItem(FONT_KEY, state.readingFont); } catch (_) {}
      applyReadingFont();
      setStatus('Reading font: ' + state.readingFont.toUpperCase(), false, 2000);
    });
    const chatSizeBtn = el('btn-chat-size');
    if (chatSizeBtn) {
      chatSizeBtn.addEventListener('click', function () {
        const idx = CHAT_SIZE_CYCLE.indexOf(state.chatSize);
        const next = CHAT_SIZE_CYCLE[(idx + 1) % CHAT_SIZE_CYCLE.length];
        setChatSize(next, true);
      });
    }
    const chatSizeSeg = el('settings-chat-size-seg');
    if (chatSizeSeg) {
      chatSizeSeg.addEventListener('click', function (ev) {
        const b = ev.target.closest('button[data-chat-size-opt]');
        if (!b) return;
        setChatSize(b.dataset.chatSizeOpt, true);
      });
    }
    el('btn-toggle-rail').addEventListener('click', function () {
      state.railCollapsed = !state.railCollapsed;
      try { localStorage.setItem(RAIL_KEY, state.railCollapsed ? '1' : '0'); } catch (_) {}
      applyRailState();
      if (!state.railCollapsed) playFx(el('history-rail'), 'reveal');
    });

    // Projects controls
    const projForm = el('proj-new-form');
    const projInp = el('proj-name-input');
    el('btn-new-project').addEventListener('click', function () {
      projForm.hidden = !projForm.hidden;
      if (!projForm.hidden && projInp) { projInp.value = ''; projInp.focus(); }
    });
    el('btn-proj-cancel').addEventListener('click', function () { projForm.hidden = true; });
    const createProj = async function () {
      const name = (projInp && projInp.value || '').trim();
      if (!name) return;
      try {
        const proj = await apiJson('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: name })
        });
        projForm.hidden = true;
        state.projectFilter = proj.id;
        await loadProjects();
        playFx(projCart(proj.id), 'slot');
        playFx(el('proj-list'), 'shelf-slam');
        await loadChats();
        await loadMemories();
        setStatus('Created project: ' + proj.name, false, 2500);
      } catch (err) {
        setStatus('Create project failed: ' + err.message, true, 3500);
      }
    };
    el('btn-proj-create').addEventListener('click', createProj);
    projInp.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter') { ev.preventDefault(); createProj(); }
      else if (ev.key === 'Escape') { projForm.hidden = true; }
    });
    el('proj-filter-bar').addEventListener('click', async function (ev) {
      const b = ev.target.closest('button[data-proj-filter]');
      if (!b) return;
      switchProjectFilter(b.dataset.projFilter);
      await loadChats();
      await loadMemories();
    });
    el('proj-list').addEventListener('click', async function (ev) {
      const del = ev.target.closest('button[data-proj-del]');
      if (del) {
        ev.stopPropagation();
        const pid = del.dataset.projDel;
        try {
          await apiJson('/api/projects/' + encodeURIComponent(pid), { method: 'DELETE' });
          await playFx(projCart(pid), 'eject');
          if (state.projectFilter === pid) state.projectFilter = 'all';
          if (state.activeChat && state.activeChat.project_id === pid) state.activeChat.project_id = null;
          await loadProjects();
          await loadChats();
          await loadMemories();
          setStatus('Project deleted', false, 2000);
        } catch (err) {
          setStatus('Delete project failed: ' + err.message, true, 3500);
        }
        return;
      }
      const cart = ev.target.closest('.proj-cart[data-proj-id]');
      if (cart) {
        switchProjectFilter(cart.dataset.projId);
        await loadChats();
        await loadMemories();
      }
    });

    // Memory Drawer controls
    const toggleMem = function () {
      state.memCollapsed = !state.memCollapsed;
      try { localStorage.setItem(MEM_COLLAPSED_KEY, state.memCollapsed ? '1' : '0'); } catch (_) {}
      applyRailState();
      if (!state.memCollapsed) playFx(el('memory-drawer'), 'reveal');
    };
    el('btn-toggle-mem').addEventListener('click', toggleMem);
    el('btn-mem-close').addEventListener('click', toggleMem);
    const miniHudBtn = el('top-mini-hud');
    if (miniHudBtn) {
      miniHudBtn.addEventListener('click', function () {
        if (state.memCollapsed) toggleMem();
      });
    }
    document.addEventListener('visibilitychange', function () {
      if (!document.hidden && (state.streaming || state.engineBusy || state.engineQueued)) {
        scheduleLivePoll(50);
      }
    });
    const memForm = el('mem-add-form');
    el('btn-mem-add-toggle').addEventListener('click', function () {
      memForm.hidden = !memForm.hidden;
      if (!memForm.hidden) el('mem-add-title').focus();
    });
    el('btn-mem-cancel').addEventListener('click', function () { memForm.hidden = true; });
    memForm.addEventListener('submit', async function (ev) {
      ev.preventDefault();
      const title = (el('mem-add-title').value || '').trim();
      const content = (el('mem-add-content').value || '').trim();
      const srcUrl = (el('mem-add-url').value || '').trim();
      if (!content) return;
      try {
        const res = await apiJson('/api/memories', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project_id: currentMemoryProjectId(),
            title: title,
            content: content,
            source_url: srcUrl,
            origin: srcUrl ? 'tool_manual' : 'user_explicit'
          })
        });
        el('mem-add-title').value = '';
        el('mem-add-content').value = '';
        el('mem-add-url').value = '';
        memForm.hidden = true;
        memAccess('write');
        await loadMemories();
        if (res && res.memory) playFx(memCard(res.memory.id), 'slot');
        await loadProjects();
        setStatus('Saved', false, 2000);
      } catch (err) {
        setStatus(err.message, true, 4500);
      }
    });
    el('mem-list-body').addEventListener('click', async function (ev) {
      if (ev.target.closest('a[href]')) return;
      const emptyAdd = ev.target.closest('button[data-mem-empty-add]');
      if (emptyAdd) {
        memForm.hidden = false;
        el('mem-add-title').focus();
        return;
      }
      const secToggle = ev.target.closest('button[data-mem-sec-toggle]');
      if (secToggle) {
        const key = secToggle.dataset.memSecToggle;
        const curCollapsed = secToggle.getAttribute('aria-expanded') === 'false';
        state.memSecCollapsed[key] = !curCollapsed;
        saveMemSectionCollapsed();
        renderMemories();
        return;
      }
      const moreBtn = ev.target.closest('button[data-mem-review-more]');
      if (moreBtn) {
        state.reviewShowAll = !state.reviewShowAll;
        renderMemories();
        return;
      }
      const b = ev.target.closest('button[data-mem-act]');
      if (b) {
        ev.stopPropagation();
        const act = b.dataset.memAct;
        const mid = b.dataset.memId;
        if (act === 'delete') {
          if (state.armedMemDeleteId !== mid) {
            state.armedMemDeleteId = mid;
            if (state.armedMemDeleteTimer) clearTimeout(state.armedMemDeleteTimer);
            state.armedMemDeleteTimer = setTimeout(function () {
              state.armedMemDeleteId = null;
              renderMemories();
            }, 2500);
            renderMemories();
            return;
          }
          if (state.armedMemDeleteTimer) clearTimeout(state.armedMemDeleteTimer);
          state.armedMemDeleteId = null;
        }
        try {
          if (act === 'pin') {
            const cur = state.memories.find(function (x) { return x.id === mid; });
            if (!cur) return;
            await apiJson('/api/memories/' + encodeURIComponent(mid), {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ pinned: !cur.pinned })
            });
          } else if (act === 'approve' || act === 'use-new') {
            await apiJson('/api/memories/' + encodeURIComponent(mid) + '/approve', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ resolution: 'use_new' })
            });
          } else if (act === 'keep-old' || act === 'drop') {
            await apiJson('/api/memories/' + encodeURIComponent(mid) + '/approve', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ resolution: 'keep_old' })
            });
          } else if (act === 'undo') {
            await apiJson('/api/memories/' + encodeURIComponent(mid) + '/undo', { method: 'POST' });
          } else if (act === 'delete') {
            state.expandedMemIds.delete(mid);
            await apiJson('/api/memories/' + encodeURIComponent(mid), { method: 'DELETE' });
          }
          memAccess('write');
          if (act === 'undo' || act === 'delete' || act === 'drop') await playFx(memCard(mid), 'eject');
          await loadMemories();
          await loadProjects();
        } catch (err) {
          setStatus('Memory action failed: ' + err.message, true, 3500);
        }
        return;
      }
      const card = ev.target.closest('.mem-card[data-mem-id]');
      if (card) {
        const mid = card.dataset.memId;
        if (state.expandedMemIds.has(mid)) state.expandedMemIds.delete(mid);
        else state.expandedMemIds.add(mid);
        card.classList.toggle('is-expanded', state.expandedMemIds.has(mid));
      }
    });

    el('btn-autoscroll').addEventListener('click', toggleAutoScroll);
    el('btn-abort-engine').addEventListener('click', function () { sendEngineControl('abort'); });
    el('btn-force-think').addEventListener('click', function () { sendEngineControl('close-think'); });

    el('btn-sys-prompt').addEventListener('click', function () {
      openSysPromptModal('global');
    });
    const openSysFromSettings = el('btn-open-sys-prompt');
    if (openSysFromSettings) {
      openSysFromSettings.addEventListener('click', function () {
        openSysPromptModal('global');
      });
    }
    const sysModal = el('sys-prompt-modal');
    const sysModalClose = el('btn-sys-modal-close');
    if (sysModalClose) sysModalClose.addEventListener('click', closeSysPromptModal);
    if (sysModal) {
      sysModal.addEventListener('click', function (ev) {
        if (ev.target === sysModal) closeSysPromptModal();
        const tabBtn = ev.target.closest('button[data-sys-tab]');
        if (tabBtn) switchSysModalTab(tabBtn.dataset.sysTab);
      });
    }
    const sysGlobalInp = el('sys-global-input');
    if (sysGlobalInp) sysGlobalInp.addEventListener('input', updateSysPromptStats);
    const sysChatInp = el('sys-prompt-input');
    if (sysChatInp) sysChatInp.addEventListener('input', updateSysPromptStats);
    const sysGlobalReset = el('btn-sys-global-reset');
    if (sysGlobalReset) {
      sysGlobalReset.addEventListener('click', async function () {
        try {
          const data = await apiJson('/api/settings/system-prompt', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reset: true })
          });
          state.sysPromptSettings = data;
          if (sysGlobalInp) sysGlobalInp.value = String(data.effective_prompt || data.default_prompt || '');
          renderSystemPromptUi();
          setStatus('Reset to default prompt', false, 2200);
        } catch (err) {
          setStatus("Couldn't reset prompt. Try again.", true, 4000);
        }
      });
    }
    const sysGlobalSave = el('btn-sys-global-save');
    if (sysGlobalSave) {
      sysGlobalSave.addEventListener('click', async function () {
        const val = sysGlobalInp ? sysGlobalInp.value : '';
        try {
          const data = await apiJson('/api/settings/system-prompt', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ custom_prompt: val })
          });
          state.sysPromptSettings = data;
          if (sysGlobalInp) sysGlobalInp.value = String(data.effective_prompt || data.default_prompt || '');
          renderSystemPromptUi();
          setStatus(data.is_custom ? 'Saved custom global prompt' : 'Using default global prompt', false, 2200);
        } catch (err) {
          setStatus("Couldn't save prompt. Try again.", true, 4000);
        }
      });
    }
    el('btn-sys-close').addEventListener('click', closeSysPromptModal);
    el('btn-sys-save').addEventListener('click', async function () {
      if (!state.activeChatId) {
        await createNewChat();
        if (!state.activeChatId) return;
      }
      const val = el('sys-prompt-input').value;
      try {
        const updated = await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId), {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ system_prompt: val })
        });
        state.activeChat = Object.assign({}, state.activeChat || {}, updated);
        updateSysPromptStats();
        closeSysPromptModal();
        setStatus('Saved', false, 2000);
      } catch (err) {
        setStatus("Couldn't save. Try again.", true, 4000);
      }
    });

    // Ranked FTS5 + vocab expansion search
    const searchInp = el('search-input');
    const clearBtn = el('btn-search-clear');
    const scopeBar = el('search-scope-bar');
    searchInp.addEventListener('input', function () {
      const wasEmpty = !state.searchQuery.trim();
      state.searchQuery = searchInp.value;
      clearBtn.hidden = !state.searchQuery;
      if (state.searchTimer) clearTimeout(state.searchTimer);
      if (!state.searchQuery.trim()) {
        state.searchReqSeq++;
        state.searchResults = null;
        state.searchSelectedIdx = -1;
        clearSearchHighlights();
        renderSearchScopeBar();
        renderChatList();
        return;
      }
      if (wasEmpty) {
        state.searchScope = state.projectFilter || 'all';
      }
      state.searchTimer = setTimeout(function () { runSearch(state.searchQuery, state.searchScope); }, 140);
    });
    searchInp.addEventListener('keydown', function (ev) {
      if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
        const sr = state.searchResults;
        const results = (sr && Array.isArray(sr.results)) ? sr.results : [];
        if (results.length === 0) return;
        ev.preventDefault();
        if (ev.key === 'ArrowDown') {
          state.searchSelectedIdx = (state.searchSelectedIdx + 1) % results.length;
        } else {
          state.searchSelectedIdx = state.searchSelectedIdx <= 0 ? (results.length - 1) : (state.searchSelectedIdx - 1);
        }
        renderChatList();
        const selCard = el('chat-list') && el('chat-list').querySelector('.chat-card.search-selected');
        if (selCard && selCard.scrollIntoView) selCard.scrollIntoView({ block: 'nearest' });
      } else if (ev.key === 'Enter') {
        const q = state.searchQuery.trim();
        if (!q || !state.searchResults) return;
        const results = Array.isArray(state.searchResults.results) ? state.searchResults.results : [];
        if (results.length === 0) return;
        ev.preventDefault();
        const idx = state.searchSelectedIdx >= 0 && state.searchSelectedIdx < results.length ? state.searchSelectedIdx : 0;
        const chosen = results[idx];
        const hit = (Array.isArray(chosen.hits) && chosen.hits.length > 0) ? chosen.hits[0] : null;
        openChat(chosen.chat_id, {
          focusMsgId: hit ? hit.message_id : '',
          focusField: hit ? hit.field : '',
          terms: extractQueryTerms(q)
        });
      } else if (ev.key === 'Escape') {
        ev.preventDefault();
        if (state.searchQuery || searchInp.value) {
          searchInp.value = '';
          state.searchQuery = '';
          state.searchReqSeq++;
          state.searchResults = null;
          state.searchSelectedIdx = -1;
          clearBtn.hidden = true;
          clearSearchHighlights();
          renderSearchScopeBar();
          renderChatList();
        } else {
          const cmp = el('composer-input');
          if (cmp) cmp.focus();
        }
      }
    });
    clearBtn.addEventListener('click', function () {
      searchInp.value = '';
      state.searchQuery = '';
      state.searchReqSeq++;
      state.searchResults = null;
      state.searchSelectedIdx = -1;
      clearBtn.hidden = true;
      clearSearchHighlights();
      renderSearchScopeBar();
      renderChatList();
      searchInp.focus();
    });
    if (scopeBar) {
      scopeBar.addEventListener('click', function (ev) {
        const pill = ev.target.closest('button[data-scope]');
        if (!pill) return;
        runSearch(state.searchQuery, pill.dataset.scope || 'all');
      });
    }

    // Chat list delegation
    const chatList = el('chat-list');
    chatList.addEventListener('scroll', function () {
      if (state.armedDeleteId) disarmDelete(true);
    }, { passive: true });
    chatList.addEventListener('change', async function (ev) {
      const sel = ev.target.closest('select[data-move-chat]');
      if (!sel) return;
      ev.stopPropagation();
      const cid = sel.dataset.moveChat;
      const pid = sel.value || null;
      try {
        const updated = await apiJson('/api/chats/' + encodeURIComponent(cid), {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ project_id: pid })
        });
        if (state.activeChatId === cid && state.activeChat) {
          state.activeChat = Object.assign({}, state.activeChat, updated);
          await loadMemories();
        }
        await loadProjects();
        await loadChats();
        setStatus(pid ? 'Moved to project' : 'Moved to No project', false, 2000);
      } catch (err) {
        setStatus("Couldn't save. Try again.", true, 4000);
      }
    });
    chatList.addEventListener('click', async function (ev) {
      if (ev.target.closest('.chat-rename-input') || ev.target.closest('.cc-proj-sel')) return;
      const scopeCta = ev.target.closest('button[data-scope]');
      if (scopeCta) {
        ev.stopPropagation();
        runSearch(state.searchQuery, scopeCta.dataset.scope || 'all');
        return;
      }
      const btn = ev.target.closest('button[data-action]');
      if (btn) {
        ev.stopPropagation();
        const act = btn.dataset.action;
        const id = btn.dataset.id;
        if (act === 'toggle-menu') {
          state.openMenuChatId = (state.openMenuChatId === id) ? null : id;
          if (state.armedDeleteId && state.armedDeleteId !== state.openMenuChatId) {
            disarmDelete(false);
          }
          renderChatList();
        } else if (act === 'pin') {
          state.openMenuChatId = null;
          let target = state.chats.find(function (c) { return c.id === id; });
          let nextPinned = target ? !target.pinned : true;
          try {
            if (!target) {
              const fetched = await apiJson('/api/chats/' + encodeURIComponent(id));
              nextPinned = !fetched.pinned;
            }
            await apiJson('/api/chats/' + encodeURIComponent(id), {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ pinned: nextPinned })
            });
            await loadChats();
            if (state.searchQuery.trim()) renderChatList();
            playFx(chatCart(id), 'pin-snap');
          } catch (err) {
            setStatus("Couldn't save. Try again.", true, 4000);
          }
        } else if (act === 'rename') {
          state.openMenuChatId = null;
          state.renamingChatId = id;
          renderChatList();
        } else if (act === 'retitle') {
          state.openMenuChatId = null;
          renderChatList();
          await retitleChatById(id);
        } else if (act === 'export-md') {
          state.openMenuChatId = null;
          renderChatList();
          triggerExport(id, 'md');
        } else if (act === 'export-json') {
          state.openMenuChatId = null;
          renderChatList();
          triggerExport(id, 'json');
        } else if (act === 'compact') {
          state.openMenuChatId = null;
          renderChatList();
          await compactChatById(id);
        } else if (act === 'delete') {
          await handleDeleteChat(id);
        }
        return;
      }
      const subCard = ev.target.closest('.search-sub-card[data-chat-id]');
      if (subCard && subCard.dataset.chatId) {
        openChat(subCard.dataset.chatId, {
          focusMsgId: subCard.dataset.focusMsgId || '',
          terms: extractQueryTerms(state.searchQuery)
        });
        return;
      }
      const card = ev.target.closest('.chat-card[data-chat-id]');
      if (card) {
        const cid = card.dataset.chatId;
        const focusMsgId = card.dataset.focusMsgId || '';
        const focusField = card.dataset.focusField || '';
        if (focusMsgId) {
          openChat(cid, {
            focusMsgId: focusMsgId,
            focusField: focusField,
            terms: extractQueryTerms(state.searchQuery)
          });
        } else if (cid !== state.activeChatId) {
          openChat(cid);
        }
      }
    });

    chatList.addEventListener('keydown', function (ev) {
      const inp = ev.target.closest('.chat-rename-input');
      if (!inp) return;
      if (ev.key === 'Enter') {
        ev.preventDefault();
        commitRename(inp.dataset.renameId, inp.value);
      } else if (ev.key === 'Escape') {
        ev.preventDefault();
        state.renamingChatId = null;
        renderChatList();
      }
    });
    chatList.addEventListener('focusout', function (ev) {
      const inp = ev.target.closest('.chat-rename-input');
      if (!inp) return;
      if (state.renamingChatId === inp.dataset.renameId) {
        commitRename(inp.dataset.renameId, inp.value);
      }
    });

    // Helper: clipboard write with truthful [COPIED] / [ERR] feedback
    function copyWithFeedback(btn, text, origLabel) {
      const reset = function () {
        setTimeout(function () {
          btn.textContent = origLabel;
          btn.classList.remove('copied', 'err');
        }, 1600);
      };
      if (!navigator.clipboard || !navigator.clipboard.writeText) {
        btn.textContent = '[ERR]';
        btn.classList.add('err');
        reset();
        return;
      }
      navigator.clipboard.writeText(text).then(function () {
        btn.textContent = '[COPIED]';
        btn.classList.add('copied');
        playFx(btn, 'stamp');
        reset();
      }).catch(function () {
        btn.textContent = '[ERR]';
        btn.classList.add('err');
        reset();
      });
    }

    // ---- Offline High-DPI PNG Export (Diagrams, Charts & Markdown Tables) ----
    const btnFlashTimers = new WeakMap();

    function flashExportBtn(btn, label, cls, origLabel) {
      if (!btn) return;
      const prev = btnFlashTimers.get(btn);
      if (prev) clearTimeout(prev);
      btn.textContent = label;
      btn.classList.remove('copied', 'err');
      if (cls) btn.classList.add(cls);
      if (cls === 'copied') {
        playFx(btn, 'stamp');
        if (origLabel === '[PNG]') {
          const card = btn.closest('.diagram-card, .md-table-wrap');
          if (card) playFx(card, 'shutter');
        }
      }
      const timer = setTimeout(function () {
        btn.textContent = origLabel;
        btn.classList.remove('copied', 'err');
        btnFlashTimers.delete(btn);
      }, 1600);
      btnFlashTimers.set(btn, timer);
    }

    function fmtExportTimestamp() {
      const d = new Date();
      return String(d.getFullYear())
        + String(d.getMonth() + 1).padStart(2, '0')
        + String(d.getDate()).padStart(2, '0')
        + '-'
        + String(d.getHours()).padStart(2, '0')
        + String(d.getMinutes()).padStart(2, '0')
        + String(d.getSeconds()).padStart(2, '0');
    }

    function exportSlug(raw, fallback) {
      const s = String(raw || '')
        .replace(/ß/g, 'ss')
        .toLowerCase()
        .normalize('NFKD')
        .replace(/[\u0300-\u036f]/g, '')
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 48);
      return s || fallback;
    }

    function dataUrlToBlob(dataUrl) {
      const parts = String(dataUrl || '').split(',');
      if (parts.length < 2) throw new Error('Invalid PNG data URL');
      const mimeMatch = parts[0].match(/:([^;]+);/);
      const mime = mimeMatch ? mimeMatch[1] : 'image/png';
      const bin = atob(parts[1]);
      const arr = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      return new Blob([arr], { type: mime });
    }

    function canvasToPngBlob(canvas) {
      return new Promise(function (resolve, reject) {
        try {
          if (typeof canvas.toBlob === 'function') {
            canvas.toBlob(function (blob) {
              if (blob && blob.size > 0) {
                resolve(blob);
                return;
              }
              try {
                resolve(dataUrlToBlob(canvas.toDataURL('image/png')));
              } catch (err) {
                reject(err);
              }
            }, 'image/png');
            return;
          }
          resolve(dataUrlToBlob(canvas.toDataURL('image/png')));
        } catch (err) {
          reject(err);
        }
      });
    }

    function triggerPngDownload(blob, filename) {
      const dlUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = dlUrl;
      a.download = filename;
      a.rel = 'noopener';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function () {
        try { URL.revokeObjectURL(dlUrl); } catch (_) {}
      }, 1500);
    }

    function getDiagramSvgDims(svgEl) {
      const vb = (svgEl.getAttribute('viewBox') || '').trim().split(/[\s,]+/).map(Number);
      if (vb.length === 4 && Number.isFinite(vb[2]) && Number.isFinite(vb[3]) && vb[2] > 0 && vb[3] > 0) {
        return { w: vb[2], h: vb[3] };
      }
      const wAttr = String(svgEl.getAttribute('width') || '').trim();
      const hAttr = String(svgEl.getAttribute('height') || '').trim();
      if (wAttr && hAttr && !wAttr.includes('%') && !hAttr.includes('%')) {
        const pw = parseFloat(wAttr);
        const ph = parseFloat(hAttr);
        if (Number.isFinite(pw) && Number.isFinite(ph) && pw > 0 && ph > 0) {
          return { w: pw, h: ph };
        }
      }
      const rect = svgEl.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0) {
        return { w: rect.width, h: rect.height };
      }
      return { w: 680, h: 400 };
    }

    function loadSvgBlobIntoImage(svgXml) {
      return new Promise(function (resolve, reject) {
        const blob = new Blob([svgXml], { type: 'image/svg+xml;charset=utf-8' });
        const objUrl = URL.createObjectURL(blob);
        const img = new Image();
        let settled = false;
        const finish = function (err) {
          if (settled) return;
          settled = true;
          try { URL.revokeObjectURL(objUrl); } catch (_) {}
          if (err) reject(err);
          else resolve(img);
        };
        img.onload = function () { finish(null); };
        img.onerror = function () { finish(new Error('SVG image decode failed')); };
        img.src = objUrl;
      });
    }

    async function exportDiagramPng(card, btn) {
      const svgEl = card ? card.querySelector('.diagram-preview svg') : null;
      if (!svgEl) {
        flashExportBtn(btn, '[ERR]', 'err', '[PNG]');
        return;
      }
      try {
        const isChart = card.classList.contains('chart-card') || card.dataset.diagramKind === 'chart';
        const preview = card.querySelector('.diagram-preview');
        let bgColor = isChart ? '#0d1116' : '#12161b';
        if (preview) {
          const compBg = getComputedStyle(preview).backgroundColor;
          if (compBg && compBg !== 'transparent' && compBg !== 'rgba(0, 0, 0, 0)') {
            bgColor = compBg;
          }
        }
        const dims = getDiagramSvgDims(svgEl);
        const pad = 24;
        const totalW = dims.w + pad * 2;
        const totalH = dims.h + pad * 2;
        let scale = 3;
        if (totalW * scale < 1200) scale = 1200 / totalW;
        const maxDim = Math.max(totalW, totalH) * scale;
        if (maxDim > 4096) scale *= 4096 / maxDim;

        const canvasW = Math.max(1, Math.min(4096, Math.round(totalW * scale)));
        const canvasH = Math.max(1, Math.min(4096, Math.round(totalH * scale)));
        const padPx = Math.round(pad * scale);
        const drawW = Math.max(1, Math.min(canvasW - 2, Math.round(dims.w * scale)));
        const drawH = Math.max(1, Math.min(canvasH - 2, Math.round(dims.h * scale)));
        const offsetX = Math.max(padPx > 0 ? 1 : 0, Math.round((canvasW - drawW) / 2));
        const offsetY = Math.max(padPx > 0 ? 1 : 0, Math.round((canvasH - drawH) / 2));

        const clone = svgEl.cloneNode(true);
        clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
        clone.setAttribute('width', String(drawW));
        clone.setAttribute('height', String(drawH));
        if (!clone.getAttribute('viewBox')) {
          clone.setAttribute('viewBox', '0 0 ' + dims.w + ' ' + dims.h);
        }
        if (clone.style) {
          clone.style.maxWidth = 'none';
          clone.style.width = drawW + 'px';
          clone.style.height = drawH + 'px';
          clone.style.display = 'block';
          clone.style.margin = '0';
          clone.style.backgroundColor = bgColor;
        }
        const svgXml = new XMLSerializer().serializeToString(clone);
        const img = await loadSvgBlobIntoImage(svgXml);

        const canvas = document.createElement('canvas');
        canvas.width = canvasW;
        canvas.height = canvasH;
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas 2D unavailable');

        ctx.fillStyle = bgColor;
        ctx.fillRect(0, 0, canvasW, canvasH);
        ctx.drawImage(img, offsetX, offsetY, drawW, drawH);

        const frameW = Math.max(1, Math.round(scale));
        ctx.strokeStyle = '#33404f';
        ctx.lineWidth = frameW;
        const half = frameW / 2;
        ctx.strokeRect(half, half, canvasW - frameW, canvasH - frameW);

        const pngBlob = await canvasToPngBlob(canvas);
        const titleEl = svgEl.querySelector('title');
        const rawTitle = svgEl.getAttribute('aria-label') || (titleEl ? titleEl.textContent : '') || '';
        const slug = exportSlug(rawTitle, fmtExportTimestamp());
        const filename = (isChart ? 'megaslot-chart-' : 'megaslot-diagram-') + slug + '.png';
        triggerPngDownload(pngBlob, filename);
        flashExportBtn(btn, '[SAVED]', 'copied', '[PNG]');
      } catch (_) {
        flashExportBtn(btn, '[ERR]', 'err', '[PNG]');
      }
    }

    function extractTableCellText(cellEl) {
      if (!cellEl) return '';
      const clone = cellEl.cloneNode(true);
      clone.querySelectorAll('br').forEach(function (br) {
        br.replaceWith('\n');
      });
      return String(clone.textContent || '')
        .replace(/\r\n/g, '\n')
        .split('\n')
        .map(function (ln) { return ln.replace(/\s+/g, ' ').trim(); })
        .filter(function (ln) { return ln.length > 0; })
        .join('\n');
    }

    function wrapCanvasText(ctx, text, maxW) {
      const paras = String(text == null ? '' : text).split('\n');
      const lines = [];
      for (const para of paras) {
        if (!para) {
          lines.push('');
          continue;
        }
        const words = para.split(' ');
        let cur = '';
        for (const word of words) {
          const cand = cur ? (cur + ' ' + word) : word;
          if (!cur || ctx.measureText(cand).width <= maxW) {
            if (ctx.measureText(cand).width <= maxW) {
              cur = cand;
            } else {
              // Single unbroken token wider than maxW: split cleanly by character.
              let chunk = '';
              for (const ch of word) {
                const next = chunk + ch;
                if (chunk && ctx.measureText(next).width > maxW) {
                  lines.push(chunk);
                  chunk = ch;
                } else {
                  chunk = next;
                }
              }
              cur = chunk;
            }
          } else {
            lines.push(cur);
            if (ctx.measureText(word).width <= maxW) {
              cur = word;
            } else {
              let chunk = '';
              for (const ch of word) {
                const next = chunk + ch;
                if (chunk && ctx.measureText(next).width > maxW) {
                  lines.push(chunk);
                  chunk = ch;
                } else {
                  chunk = next;
                }
              }
              cur = chunk;
            }
          }
        }
        if (cur) lines.push(cur);
      }
      return lines.length > 0 ? lines : [''];
    }

    function isNumericCellValue(txt) {
      const t = String(txt || '').trim();
      if (!t || t.includes('\n')) return false;
      return /^[+-]?(?:\d{1,3}(?:[.,\s]\d{3})*|\d+)(?:[.,]\d+)?\s*(?:%|ms|s|GB|MB|KB|GiB|MiB|KiB|W|°C|€|\$|tok\/s)?$/i.test(t);
    }

    async function exportTablePng(card, btn) {
      const tableEl = card ? card.querySelector('table') : null;
      if (!tableEl) {
        flashExportBtn(btn, '[ERR]', 'err', '[PNG]');
        return;
      }
      try {
        let headTrs = Array.from(tableEl.querySelectorAll('thead tr'));
        let bodyTrs = Array.from(tableEl.querySelectorAll('tbody tr'));
        if (headTrs.length === 0 && bodyTrs.length === 0) {
          const allTrs = Array.from(tableEl.querySelectorAll('tr'));
          if (allTrs.length > 0 && allTrs[0].querySelector('th')) {
            headTrs = [allTrs[0]];
            bodyTrs = allTrs.slice(1);
          } else {
            bodyTrs = allTrs;
          }
        }
        const parseRow = function (tr) {
          return Array.from(tr.querySelectorAll('th, td')).map(function (cell) {
            let align = '';
            if (cell.classList.contains('align-right')) align = 'right';
            else if (cell.classList.contains('align-center')) align = 'center';
            else {
              const ta = (getComputedStyle(cell).textAlign || '').toLowerCase();
              if (ta === 'right' || ta === 'end') align = 'right';
              else if (ta === 'center') align = 'center';
            }
            return { text: extractTableCellText(cell), align: align };
          });
        };
        const headRows = headTrs.map(parseRow);
        const bodyRows = bodyTrs.map(parseRow);
        const allRows = headRows.concat(bodyRows);
        let colCount = 0;
        for (const r of allRows) {
          if (r.length > colCount) colCount = r.length;
        }
        if (colCount === 0 || allRows.length === 0) {
          flashExportBtn(btn, '[ERR]', 'err', '[PNG]');
          return;
        }

        // Detect numeric-only columns when no explicit alignment was set.
        const colNumeric = new Array(colCount).fill(false);
        for (let c = 0; c < colCount; c++) {
          let nonEmpty = 0;
          let allNum = true;
          for (const r of bodyRows) {
            const cell = r[c];
            if (!cell || !cell.text) continue;
            nonEmpty++;
            if (!isNumericCellValue(cell.text)) {
              allNum = false;
              break;
            }
          }
          colNumeric[c] = nonEmpty > 0 && allNum;
        }

        const margin = 16;
        const cellPadX = 12;
        const cellPadY = 7;
        const lineH = 17;
        const minColTextW = 44;
        const maxColTextW = 320;
        const fontFamily = 'ui-monospace, "Cascadia Mono", Consolas, "Liberation Mono", monospace';
        const bodyFont = '12px ' + fontFamily;
        const headFont = '700 12px ' + fontFamily;

        const mCanvas = document.createElement('canvas');
        const mCtx = mCanvas.getContext('2d');
        if (!mCtx) throw new Error('Canvas 2D unavailable');

        const colTextW = new Array(colCount).fill(minColTextW);
        const measureRows = function (rows, font) {
          mCtx.font = font;
          for (const r of rows) {
            for (let c = 0; c < colCount; c++) {
              const txt = r[c] ? r[c].text : '';
              for (const ln of txt.split('\n')) {
                const w = mCtx.measureText(ln).width;
                if (w > colTextW[c]) colTextW[c] = w;
              }
            }
          }
        };
        measureRows(headRows, headFont);
        measureRows(bodyRows, bodyFont);

        const colWidths = colTextW.map(function (w) {
          const clamped = Math.min(maxColTextW, Math.max(minColTextW, Math.ceil(w)));
          return clamped + cellPadX * 2;
        });

        const layoutRows = function (rows, font, isHead) {
          mCtx.font = font;
          return rows.map(function (r) {
            const cells = [];
            let maxLines = 1;
            for (let c = 0; c < colCount; c++) {
              const rawCell = r[c] || { text: '', align: '' };
              const wrapMax = colWidths[c] - cellPadX * 2;
              const lines = wrapCanvasText(mCtx, rawCell.text, wrapMax);
              if (lines.length > maxLines) maxLines = lines.length;
              const align = rawCell.align || (!isHead && colNumeric[c] ? 'right' : 'left');
              cells.push({ lines: lines, align: align });
            }
            return { cells: cells, h: maxLines * lineH + cellPadY * 2, isHead: isHead };
          });
        };

        const laidRows = layoutRows(headRows, headFont, true).concat(layoutRows(bodyRows, bodyFont, false));
        const tableW = colWidths.reduce(function (a, b) { return a + b; }, 0);
        const tableH = laidRows.reduce(function (a, r) { return a + r.h; }, 0);
        const logicalW = tableW + margin * 2;
        const logicalH = tableH + margin * 2;

        let dpr = 3;
        const maxSide = 8192;
        const maxPixels = 64000000;
        if (Math.max(logicalW, logicalH) * dpr > maxSide) {
          dpr = maxSide / Math.max(logicalW, logicalH);
        }
        if (logicalW * logicalH * dpr * dpr > maxPixels) {
          dpr = Math.sqrt(maxPixels / (logicalW * logicalH));
        }

        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(logicalW * dpr));
        canvas.height = Math.max(1, Math.round(logicalH * dpr));
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas 2D unavailable');

        ctx.scale(canvas.width / logicalW, canvas.height / logicalH);

        // Dark CRT card backdrop
        ctx.fillStyle = '#0d1116';
        ctx.fillRect(0, 0, logicalW, logicalH);

        let curY = margin;
        let bodyIdx = 0;
        ctx.textBaseline = 'middle';
        for (const row of laidRows) {
          const rowFill = row.isHead ? '#1a212a' : (bodyIdx % 2 === 0 ? '#0f141a' : '#131922');
          if (!row.isHead) bodyIdx++;
          ctx.font = row.isHead ? headFont : bodyFont;
          const textColor = row.isHead ? '#9cc6ff' : '#dfe9e5';

          let curX = margin;
          for (let c = 0; c < colCount; c++) {
            const cw = colWidths[c];
            const cell = row.cells[c];
            ctx.fillStyle = rowFill;
            ctx.fillRect(curX, curY, cw, row.h);

            ctx.strokeStyle = '#263240';
            ctx.lineWidth = 1;
            ctx.strokeRect(curX + 0.5, curY + 0.5, cw - 1, row.h - 1);

            ctx.fillStyle = textColor;
            ctx.textAlign = cell.align === 'right' ? 'right' : (cell.align === 'center' ? 'center' : 'left');
            const tx = cell.align === 'right'
              ? (curX + cw - cellPadX)
              : (cell.align === 'center' ? (curX + cw / 2) : (curX + cellPadX));
            const totalTextH = cell.lines.length * lineH;
            const startY = curY + (row.h - totalTextH) / 2 + lineH / 2;
            for (let li = 0; li < cell.lines.length; li++) {
              ctx.fillText(cell.lines[li], tx, startY + li * lineH);
            }
            curX += cw;
          }
          curY += row.h;
        }

        // Crisp table frame & outer card border
        ctx.strokeStyle = '#33404f';
        ctx.lineWidth = 1;
        ctx.strokeRect(margin + 0.5, margin + 0.5, tableW - 1, tableH - 1);
        ctx.strokeRect(0.5, 0.5, logicalW - 1, logicalH - 1);

        const pngBlob = await canvasToPngBlob(canvas);
        triggerPngDownload(pngBlob, 'megaslot-table-' + fmtExportTimestamp() + '.png');
        flashExportBtn(btn, '[SAVED]', 'copied', '[PNG]');
      } catch (_) {
        flashExportBtn(btn, '[ERR]', 'err', '[PNG]');
      }
    }

    // Transcript delegation: [THINK] toggle/expand (NEVER re-parses Markdown!), message/code/math/table controls
    el('msg-list').addEventListener('click', function (ev) {
      const msgCopyBtn = ev.target.closest('button[data-copy-msg]');
      if (msgCopyBtn) {
        const kind = msgCopyBtn.dataset.copyMsg;
        const mid = msgCopyBtn.dataset.msgId;
        const msgObj = state.messages.find(function (m) { return m.id === mid; });
        if (!msgObj) return;
        if (kind === 'think') {
          copyWithFeedback(msgCopyBtn, String(msgObj.reasoning_content || ''), '[COPY]');
        } else if (kind === 'assistant') {
          copyWithFeedback(msgCopyBtn, String(msgObj.content || ''), '[COPY]');
        } else {
          copyWithFeedback(msgCopyBtn, String(msgObj.content || ''), '[COPY]');
        }
        return;
      }
      const copyDiagBtn = ev.target.closest('button[data-copy-diagram]');
      if (copyDiagBtn) {
        const card = copyDiagBtn.closest('.diagram-card');
        const codeEl = card ? card.querySelector('.diagram-code pre code') : null;
        copyWithFeedback(copyDiagBtn, codeEl ? codeEl.textContent : '', '[COPY]');
        return;
      }
      const modeDiagBtn = ev.target.closest('button[data-diagram-mode]');
      if (modeDiagBtn) {
        const card = modeDiagBtn.closest('.diagram-card');
        if (card) {
          const scrollEl = el('chat-scroll');
          const wasAtBottom = !!(scrollEl && (scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight <= 48));
          const mode = modeDiagBtn.dataset.diagramMode;
          const preview = card.querySelector('.diagram-preview');
          const codeBox = card.querySelector('.diagram-code');
          if (mode === 'code') {
            if (preview) preview.hidden = true;
            if (codeBox) codeBox.hidden = false;
          } else if (preview && preview.querySelector('svg')) {
            preview.hidden = false;
            if (codeBox) codeBox.hidden = true;
          }
          card.querySelectorAll('.diag-mode-btn').forEach(function (b) {
            b.classList.toggle('active', b.dataset.diagramMode === mode);
          });
          if (scrollEl) {
            requestAnimationFrame(function () {
              if (wasAtBottom) {
                scrollEl.scrollTop = scrollEl.scrollHeight;
                return;
              }
              const targetEl = card.closest('.msg-block') || card;
              const sRect = scrollEl.getBoundingClientRect();
              const tRect = targetEl.getBoundingClientRect();
              if (tRect.bottom > sRect.bottom) {
                const maxPush = Math.max(0, tRect.top - sRect.top - 12);
                const needed = (tRect.bottom - sRect.bottom) + 20;
                scrollEl.scrollTop += Math.min(needed, maxPush > 0 ? maxPush : needed);
              }
            });
          }
        }
        return;
      }
      const zoomDiagBtn = ev.target.closest('button[data-zoom-diagram]');
      if (zoomDiagBtn) {
        const card = zoomDiagBtn.closest('.diagram-card');
        const svgEl = card ? card.querySelector('.diagram-preview svg') : null;
        if (!svgEl) return;
        const clone = svgEl.cloneNode(true);
        if (!clone.getAttribute('xmlns')) clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
        const vb = (clone.getAttribute('viewBox') || '').trim().split(/[\s,]+/).map(Number);
        if (vb.length === 4 && vb[2] > 0 && vb[3] > 0) {
          const wAttr = clone.getAttribute('width') || '';
          if (!wAttr || wAttr.includes('%')) {
            clone.setAttribute('width', String(Math.max(640, Math.round(vb[2] * 1.4))));
            clone.setAttribute('height', String(Math.max(360, Math.round(vb[3] * 1.4))));
          }
        }
        const xml = new XMLSerializer().serializeToString(clone);
        const blob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
        const objUrl = URL.createObjectURL(blob);
        const kindLbl = (card.querySelector('.code-lang') && card.querySelector('.code-lang').textContent) || 'DIAGRAM';
        openLightbox(objUrl, kindLbl, true);
        return;
      }
      const pngDiagBtn = ev.target.closest('button[data-png-diagram]');
      if (pngDiagBtn) {
        const card = pngDiagBtn.closest('.diagram-card');
        exportDiagramPng(card, pngDiagBtn);
        return;
      }
      const copyBtn = ev.target.closest('button[data-copy-code]');
      if (copyBtn) {
        const card = copyBtn.closest('.code-card');
        const codeEl = card ? card.querySelector('pre code') : null;
        copyWithFeedback(copyBtn, codeEl ? codeEl.textContent : '', '[COPY]');
        return;
      }
      const wrapBtn = ev.target.closest('button[data-wrap-code]');
      if (wrapBtn) {
        const card = wrapBtn.closest('.code-card');
        if (card) {
          const wrapped = card.classList.toggle('is-wrapped');
          wrapBtn.classList.toggle('active', wrapped);
          wrapBtn.textContent = wrapped ? '[NOWRAP]' : '[WRAP]';
        }
        return;
      }
      const colBtn = ev.target.closest('button[data-collapse-code]');
      if (colBtn) {
        const card = colBtn.closest('.code-card');
        if (card) {
          const collapsed = card.classList.toggle('is-collapsed');
          const lc = card.dataset.lineCount || '';
          colBtn.textContent = collapsed ? ('[EXPAND' + (lc ? (' ' + lc + ' LINES') : '') + ']') : '[COLLAPSE]';
        }
        return;
      }
      const texBtn = ev.target.closest('button[data-copy-tex]');
      if (texBtn) {
        const card = texBtn.closest('.math-card');
        const mEl = card ? card.querySelector('.ms-math-block[data-tex]') : null;
        copyWithFeedback(texBtn, mEl ? (mEl.getAttribute('data-tex') || '') : '', '[COPY TEX]');
        return;
      }
      const tblBtn = ev.target.closest('button[data-copy-table]');
      if (tblBtn) {
        const card = tblBtn.closest('.table-card');
        const tbl = card ? card.querySelector('table') : null;
        const fmt = tblBtn.dataset.copyTable;
        const text = fmt === 'csv' ? R.tableToCsv(tbl) : R.tableToMarkdown(tbl);
        copyWithFeedback(tblBtn, text, fmt === 'csv' ? '[COPY CSV]' : '[COPY MD]');
        return;
      }
      const pngTblBtn = ev.target.closest('button[data-png-table]');
      if (pngTblBtn) {
        const card = pngTblBtn.closest('.table-card');
        exportTablePng(card, pngTblBtn);
        return;
      }
      const sortTh = ev.target.closest('th[data-sort-col]');
      if (sortTh) {
        const card = sortTh.closest('.table-card');
        if (card && card.dataset.tableFinal === '1') {
          const colIdx = Number(sortTh.dataset.sortCol);
          const nextAsc = !sortTh.classList.contains('sort-asc');
          card.querySelectorAll('thead th').forEach(function (th) {
            th.classList.remove('sort-asc', 'sort-desc');
          });
          sortTh.classList.add(nextAsc ? 'sort-asc' : 'sort-desc');
          R.sortTableByColumn(card.querySelector('table'), colIdx, nextAsc);
        }
        return;
      }

      // Safe remote image proxy [LOAD] button
      const imgLoadBtn = ev.target.closest('button[data-load-img-url]');
      if (imgLoadBtn) {
        loadImageViaProxy(imgLoadBtn, true);
        return;
      }

      // Dedicated .tool-row toggle & [SAVE MEMCARD]
      const saveToolBtn = ev.target.closest('button[data-save-tool-mem]');
      if (saveToolBtn) {
        const tid = saveToolBtn.dataset.saveToolMem;
        const mid = saveToolBtn.dataset.msgId;
        const msgObj = state.messages.find(function (m) { return m.id === mid; });
        const tr = msgObj && Array.isArray(msgObj.tool_records)
          ? msgObj.tool_records.find(function (x) { return x.id === tid; })
          : null;
        if (!tr) return;
        saveToolBtn.disabled = true;
        saveToolBtn.textContent = '…';
        let srcUrl = (tr.urls && tr.urls[0]) || (tr.arguments && tr.arguments.url) || '';
        let title = (tr.arguments && (tr.arguments.query || tr.arguments.url)) || 'Web Result';
        let text = tr.content || '';
        try {
          const parsed = JSON.parse(text);
          if (parsed && typeof parsed === 'object' && parsed.text) text = String(parsed.text);
        } catch (_) {}
        apiJson('/api/memories/from-tool', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project_id: currentMemoryProjectId(),
            title: String(title).slice(0, 120),
            content: String(text).slice(0, 1200),
            source_url: srcUrl,
            origin: tr.name === 'web_fetch' ? 'web_fetch' : 'web_search',
            chat_id: state.activeChatId,
            message_id: mid
          })
        }).then(function () {
          saveToolBtn.textContent = '✓ Saved';
          memAccess('write');
          setStatus('Saved', false, 2000);
          loadMemories();
          loadProjects();
        }).catch(function (err) {
          saveToolBtn.classList.add('err');
          saveToolBtn.textContent = '⚠ BLOCKED';
          saveToolBtn.title = String(err.message || err);
        });
        return;
      }
      const toolBtn = ev.target.closest('button[data-toggle-tool]');
      if (toolBtn) {
        const tid = toolBtn.dataset.toggleTool;
        const mid = toolBtn.dataset.msgId;
        if (state.openToolIds.has(tid)) state.openToolIds.delete(tid);
        else state.openToolIds.add(tid);
        const msgObj = state.messages.find(function (m) { return m.id === mid; });
        const art = el('msg-list').querySelector('article[data-msg-id="' + mid + '"]');
        if (msgObj && art) patchToolsOnly(art, msgObj);
        return;
      }

      // Sent attachment lightbox & expandable document preview
      const thumbBtn = ev.target.closest('button[data-lightbox-src]');
      if (thumbBtn) {
        openLightbox(thumbBtn.dataset.lightboxSrc, thumbBtn.dataset.lightboxTitle);
        return;
      }
      const docBtn = ev.target.closest('button[data-doc-preview-id]');
      if (docBtn) {
        const pre = docBtn.parentElement ? docBtn.parentElement.querySelector('.att-doc-preview') : null;
        if (!pre) return;
        const willOpen = pre.hidden;
        pre.hidden = !willOpen;
        const ch = Number(docBtn.dataset.docChars || 0);
        const label = '[📄 ' + (docBtn.dataset.docName || 'file') + (ch > 0 ? (' · ' + fmtChars(ch)) : '') + (willOpen ? ' ▾]' : ' ▸]');
        docBtn.textContent = label;
        if (willOpen && pre.dataset.loaded !== '1') {
          pre.textContent = 'Loading preview…';
          fetch('/api/attachments/' + encodeURIComponent(docBtn.dataset.docPreviewId) + '?preview=1')
            .then(function (r) { return r.text(); })
            .then(function (txt) {
              pre.textContent = txt || '(no extracted text)';
              pre.dataset.loaded = '1';
            })
            .catch(function () {
              pre.textContent = '(failed to load preview)';
            });
        }
        return;
      }

      const actBtn = ev.target.closest('button[data-action]');
      if (!actBtn) return;
      const msgId = actBtn.dataset.msgId;
      const msg = state.messages.find(function (m) { return m.id === msgId; });
      if (!msg) return;

      if (actBtn.dataset.action === 'rewind') {
        if (state.streaming || !state.activeChatId) return;
        const cid = state.activeChatId;
        if (state.armedRewind && state.armedRewind.chatId === cid && state.armedRewind.msgId === msgId) {
          const planTok = state.armedRewind.plan;
          const touchesMemories = state.armedRewind.memories > 0 || state.armedRewind.restored > 0;
          disarmRewind();
          executeRollbackToMessage(cid, msgId, planTok, touchesMemories).catch(function () {
            setStatus("Couldn't save. Try again.", true, 4000);
          });
          return;
        }
        apiJson('/api/chats/' + encodeURIComponent(cid) + '/rollback?message_id=' + encodeURIComponent(msgId))
          .then(function (preview) {
            armRewindButton(cid, msgId, preview);
          })
          .catch(function () {
            setStatus("Couldn't save. Try again.", true, 4000);
          });
        return;
      }
      if (actBtn.dataset.action === 'branch') {
        forkChatAtMessage(msgId);
        return;
      }
      if (actBtn.dataset.action === 'toggle-think') {
        const nextOpen = !isThinkBoxOpen(msg);
        state.thinkOpenOverride.set(msgId, nextOpen);
        const node = el('msg-list').querySelector('article[data-msg-id="' + msgId + '"]');
        if (node) patchThinkOnly(node, msg);
      } else if (actBtn.dataset.action === 'expand-think') {
        if (state.thinkFullExpanded.has(msgId)) state.thinkFullExpanded.delete(msgId);
        else state.thinkFullExpanded.add(msgId);
        state.thinkScrollPaused.delete(msgId);
        state.thinkOpenOverride.set(msgId, true);
        const node = el('msg-list').querySelector('article[data-msg-id="' + msgId + '"]');
        if (node) patchThinkOnly(node, msg);
      } else if (actBtn.dataset.action === 'toggle-tools') {
        const nextOpen = !isToolGroupOpen(msg);
        state.toolGroupOpenOverride.set(msgId, nextOpen);
        const node = el('msg-list').querySelector('article[data-msg-id="' + msgId + '"]');
        if (node) patchToolsOnly(node, msg);
      } else if (actBtn.dataset.action === 'expand-tools') {
        state.toolGroupWheelScroll.delete(msgId);
        state.toolBodyScrollTop.delete(msgId);
        if (state.toolGroupShowAll.has(msgId)) state.toolGroupShowAll.delete(msgId);
        else state.toolGroupShowAll.add(msgId);
        const node = el('msg-list').querySelector('article[data-msg-id="' + msgId + '"]');
        if (node) patchToolsOnly(node, msg);
      }
    });

    // Mouse-wheel & manual scroll inside [THINK] and Tool-Call blocks (no [+ EXPAND] / [+ ALL] click required!)
    const msgListEl = el('msg-list');
    msgListEl.addEventListener('scroll', function (ev) {
      const t = ev.target;
      if (!t || !t.classList) return;
      if (t.classList.contains('js-think-tail')) {
        const art = t.closest('article[data-msg-id]');
        if (!art) return;
        const mid = art.dataset.msgId;
        const atBottom = (t.scrollHeight - t.scrollTop - t.clientHeight) <= 8;
        if (atBottom) state.thinkScrollPaused.delete(mid);
        else state.thinkScrollPaused.add(mid);
      } else if (t.classList.contains('tool-group-body') && t.dataset.msgId) {
        state.toolBodyScrollTop.set(t.dataset.msgId, t.scrollTop);
      } else if (t.classList.contains('tool-detail-box') && t.dataset.toolId) {
        state.toolDetailScrollTop.set(t.dataset.toolId, t.scrollTop);
      }
    }, true);

    msgListEl.addEventListener('wheel', function (ev) {
      const thinkTail = ev.target.closest && ev.target.closest('.js-think-tail');
      if (thinkTail && !thinkTail.classList.contains('expanded') && thinkTail.scrollHeight > thinkTail.clientHeight + 1) {
        const art = thinkTail.closest('article[data-msg-id]');
        const mid = art && art.dataset.msgId;
        const atBottom = (thinkTail.scrollHeight - thinkTail.scrollTop - thinkTail.clientHeight) <= 8;
        if (ev.deltaY < 0) {
          if (mid) state.thinkScrollPaused.add(mid);
          if (thinkTail.scrollTop > 0) ev.stopPropagation();
        } else if (ev.deltaY > 0) {
          if (!atBottom) ev.stopPropagation();
          else if (mid) state.thinkScrollPaused.delete(mid);
        }
        return;
      }

      const detailBox = ev.target.closest && ev.target.closest('.tool-detail-box');
      if (detailBox && !detailBox.hidden && detailBox.scrollHeight > detailBox.clientHeight + 1) {
        const atBottom = (detailBox.scrollHeight - detailBox.scrollTop - detailBox.clientHeight) <= 4;
        if ((ev.deltaY < 0 && detailBox.scrollTop > 0) || (ev.deltaY > 0 && !atBottom)) {
          ev.stopPropagation();
          return;
        }
      }

      const toolBox = ev.target.closest && ev.target.closest('.tool-group-box');
      if (toolBox && toolBox.dataset.msgId) {
        const mid = toolBox.dataset.msgId;
        const skipped = Number(toolBox.dataset.skipped || 0);
        if (ev.deltaY < 0 && skipped > 0 && !state.toolGroupShowAll.has(mid)) {
          const msg = state.messages.find(function (m) { return m.id === mid; });
          const art = toolBox.closest('article[data-msg-id]');
          if (msg && art) {
            ev.preventDefault();
            ev.stopPropagation();
            state.toolGroupShowAll.add(mid);
            state.toolGroupWheelScroll.add(mid);
            patchToolsOnly(art, msg);
            const body = art.querySelector('.tool-group-body.wheel-scroll');
            if (body) {
              const targetTop = Math.max(0, body.scrollHeight - body.clientHeight + ev.deltaY);
              body.scrollTop = targetTop;
              state.toolBodyScrollTop.set(mid, targetTop);
            }
            return;
          }
        }
        const body = toolBox.querySelector('.tool-group-body.wheel-scroll');
        if (body && body.scrollHeight > body.clientHeight + 1) {
          const atBottom = (body.scrollHeight - body.scrollTop - body.clientHeight) <= 4;
          if ((ev.deltaY < 0 && body.scrollTop > 0) || (ev.deltaY > 0 && !atBottom)) {
            ev.stopPropagation();
          }
        }
      }
    }, { passive: false });

    // Scroll pause detection
    const scroller = el('chat-scroll');
    scroller.addEventListener('scroll', function () {
      if (!state.autoScroll || scroller.clientHeight <= 0) return;
      const dist = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      if (scroller.scrollHeight > scroller.clientHeight + 4 && dist > 40) {
        if (!state.autoScrollPaused) {
          state.autoScrollPaused = true;
          renderAutoScrollBtn();
        }
      } else if (state.autoScrollPaused && dist <= 24) {
        state.autoScrollPaused = false;
        renderAutoScrollBtn();
      }
    }, { passive: true });

    // Effort buttons
    el('effort-seg').addEventListener('click', function (ev) {
      const b = ev.target.closest('button[data-effort]');
      if (b) selectEffort(b.dataset.effort);
    });

    // MAX RUN dropdown + custom minutes input (up to 1440m / 24h)
    const mrSel = el('max-run-select');
    const mrCustom = el('input-maxrun-min');
    if (mrSel) {
      mrSel.addEventListener('change', function () {
        const v = mrSel.value;
        if (v === 'custom') {
          state.maxRunCustomOpen = true;
          renderEffortControls();
          if (mrCustom) {
            mrCustom.focus();
            mrCustom.select();
          }
          return;
        }
        state.maxRunCustomOpen = false;
        setMaxRuntime(Number(v), true);
      });
    }
    if (mrCustom) {
      const commitCustom = function () {
        const raw = mrCustom.value.trim();
        if (raw === '') return;
        const mins = Math.max(0, Math.min(1440, Math.round(Number(raw) || 0)));
        if (mins === 0) {
          state.maxRunCustomOpen = false;
          setMaxRuntime(0, true);
          return;
        }
        const secs = mins * 60;
        const MAXRUN_PRESETS = [0, 300, 900, 1800, 3600, 7200, 14400];
        state.maxRunCustomOpen = !MAXRUN_PRESETS.includes(secs);
        setMaxRuntime(secs, true);
      };
      mrCustom.addEventListener('change', commitCustom);
      mrCustom.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter') {
          ev.preventDefault();
          commitCustom();
          mrCustom.blur();
        }
      });
    }

    // Custom dark TEMP spinner controls
    el('btn-temp-dec').addEventListener('click', function () { setTemperature(state.temperature - 0.1, true); });
    el('btn-temp-inc').addEventListener('click', function () { setTemperature(state.temperature + 0.1, true); });
    el('input-temp').addEventListener('change', function (ev) { setTemperature(ev.target.value, true); });

    // Web Search & MCP controls
    const webSel = el('web-mode-select');
    if (webSel) {
      webSel.addEventListener('change', function () {
        setWebMode(webSel.value || 'off', true);
      });
    }
    const mcpModal = el('mcp-modal');
    const mcpOpenBtn = el('btn-mcp-modal');
    const mcpCloseBtn = el('btn-mcp-close');
    if (mcpOpenBtn && mcpModal) {
      mcpOpenBtn.addEventListener('click', openSettingsModal);
    }
    if (mcpCloseBtn && mcpModal) {
      mcpCloseBtn.addEventListener('click', function () { mcpModal.hidden = true; });
    }
    if (mcpModal) {
      mcpModal.addEventListener('click', function (ev) {
        if (ev.target === mcpModal) mcpModal.hidden = true;
      });
    }
    const saveKeyBtn = el('btn-mcp-save-key');
    if (saveKeyBtn) {
      saveKeyBtn.addEventListener('click', async function () {
        const inp = el('mcp-tinyfish-key');
        const keyVal = (inp && inp.value || '').trim();
        if (!keyVal) return;
        try {
          state.mcpStatus = await apiJson('/api/mcp/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ tinyfish_api_key: keyVal })
          });
          if (inp) inp.value = '';
          renderMcpModal();
          flashEepromBar();
          setStatus('Saved', false, 2000);
        } catch (err) {
          setStatus("Couldn't save. Try again.", true, 4000);
        }
      });
    }
    const autoImgBtn = el('btn-auto-img-toggle');
    if (autoImgBtn) {
      autoImgBtn.addEventListener('click', function () {
        state.autoImg = !state.autoImg;
        try { localStorage.setItem(AUTOIMG_KEY, state.autoImg ? '1' : '0'); } catch (_) {}
        renderAutoImgBtn();
        flashEepromBar();
      });
    }

    const saveCtxPrefs = async function (patch) {
      const next = {
        inject_date_location: patch.inject_date_location !== undefined ? !!patch.inject_date_location : (state.ctxPrefs.inject_date_location !== false),
        location: patch.location !== undefined ? String(patch.location || '').trim() : String(state.ctxPrefs.location || ''),
        timezone: patch.timezone !== undefined ? String(patch.timezone || '').trim() : String(state.ctxPrefs.timezone || state.inferredTz || ''),
        auto_compaction: patch.auto_compaction !== undefined ? !!patch.auto_compaction : (state.ctxPrefs.auto_compaction !== false)
      };
      try {
        state.mcpStatus = await apiJson('/api/mcp/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ context_prefs: next })
        });
        if (state.mcpStatus && state.mcpStatus.context_prefs) {
          state.ctxPrefs = Object.assign({}, next, state.mcpStatus.context_prefs);
        } else {
          state.ctxPrefs = next;
        }
        renderCtxPrefsUi();
        flashEepromBar();
        setStatus('Saved', false, 2000);
      } catch (_) {
        setStatus("Couldn't save. Try again.", true, 4000);
      }
    };
    const autoCmpBtn = el('btn-auto-compact-toggle');
    if (autoCmpBtn) {
      autoCmpBtn.addEventListener('click', function () {
        saveCtxPrefs({ auto_compaction: !(state.ctxPrefs.auto_compaction !== false) });
      });
    }
    const pixelFxBtn = el('btn-pixel-fx-toggle');
    if (pixelFxBtn) {
      pixelFxBtn.addEventListener('click', function () {
        state.pixelFxEnabled = !state.pixelFxEnabled;
        try { localStorage.setItem(PIXEL_FX_KEY, state.pixelFxEnabled ? '1' : '0'); } catch (_) {}
        applyPixelFxState();
        flashEepromBar();
      });
    }
    const brandEgg = el('brand-egg-trigger');
    if (brandEgg) {
      const EGG_QUIPS = [
        'READY PLAYER 1 · 95B CORE ONLINE',
        'FASTMTP TURBO CARTRIDGE INSERTED ★',
        'ALL YOUR KV CACHE ARE BELONG TO US',
        'HIGH SCORE · ZERO MODEL THRASH'
      ];
      brandEgg.addEventListener('click', function () {
        playFx(brandEgg, 'egg');
        setChonkSticky('done', 1200);
        setStatus(EGG_QUIPS[state.eggIdx % EGG_QUIPS.length], false, 2400);
        state.eggIdx++;
      });
    }
    const ctxToggleBtn = el('btn-ctx-loc-toggle');
    if (ctxToggleBtn) {
      ctxToggleBtn.addEventListener('click', function () {
        saveCtxPrefs({ inject_date_location: !(state.ctxPrefs.inject_date_location !== false) });
      });
    }
    const ctxSaveBtn = el('btn-ctx-save');
    if (ctxSaveBtn) {
      ctxSaveBtn.addEventListener('click', function () {
        const inp = el('mcp-ctx-location');
        saveCtxPrefs({ location: inp ? inp.value : '', timezone: state.inferredTz || state.ctxPrefs.timezone || '' });
      });
    }
    const ctxDetectBtn = el('btn-ctx-detect');
    if (ctxDetectBtn) {
      ctxDetectBtn.addEventListener('click', function () {
        if (!navigator.geolocation || !navigator.geolocation.getCurrentPosition) {
          setStatus('Location unavailable', true, 3000);
          return;
        }
        ctxDetectBtn.disabled = true;
        navigator.geolocation.getCurrentPosition(
          function (pos) {
            ctxDetectBtn.disabled = false;
            const label = nearestOfflineRegion(pos.coords.latitude, pos.coords.longitude);
            if (!label) {
              setStatus('Location unavailable', true, 3000);
              return;
            }
            const inp = el('mcp-ctx-location');
            if (inp) inp.value = label;
            saveCtxPrefs({ location: label, timezone: state.inferredTz || state.ctxPrefs.timezone || '' });
          },
          function () {
            ctxDetectBtn.disabled = false;
            setStatus('Location unavailable', true, 3000);
          },
          { enableHighAccuracy: false, timeout: 6000, maximumAge: 600000 }
        );
      });
    }

    // Attachment button, pending removal, drag-and-drop, paste, lightbox
    const attachBtn = el('btn-attach');
    const fileInput = el('file-input');
    if (attachBtn && fileInput) {
      attachBtn.addEventListener('click', function () { fileInput.click(); });
      fileInput.addEventListener('change', function () {
        if (fileInput.files && fileInput.files.length > 0) {
          uploadFiles(fileInput.files);
          fileInput.value = '';
        }
      });
    }
    const pendBox = el('pending-attachments');
    if (pendBox) {
      pendBox.addEventListener('click', function (ev) {
        const rm = ev.target.closest('button[data-rm-att]');
        if (rm) removePendingAttachment(rm.dataset.rmAtt);
      });
    }
    const crtScreen = el('crt-screen');
    const dropOverlay = el('drop-overlay');
    if (crtScreen && dropOverlay) {
      const hasFiles = function (ev) {
        return ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes('Files');
      };
      crtScreen.addEventListener('dragenter', function (ev) {
        if (!hasFiles(ev)) return;
        ev.preventDefault();
        state.dragDepth++;
        dropOverlay.hidden = false;
      });
      crtScreen.addEventListener('dragover', function (ev) {
        if (!hasFiles(ev)) return;
        ev.preventDefault();
        ev.dataTransfer.dropEffect = 'copy';
      });
      crtScreen.addEventListener('dragleave', function (ev) {
        if (!hasFiles(ev)) return;
        state.dragDepth = Math.max(0, state.dragDepth - 1);
        if (state.dragDepth === 0) dropOverlay.hidden = true;
      });
      crtScreen.addEventListener('drop', function (ev) {
        if (!hasFiles(ev)) return;
        ev.preventDefault();
        state.dragDepth = 0;
        dropOverlay.hidden = true;
        if (ev.dataTransfer.files && ev.dataTransfer.files.length > 0) {
          uploadFiles(ev.dataTransfer.files);
        }
      });
    }
    const lbClose = el('btn-lightbox-close');
    const lb = el('img-lightbox');
    if (lbClose) lbClose.addEventListener('click', closeLightbox);
    if (lb) {
      lb.addEventListener('click', function (ev) {
        if (ev.target === lb) closeLightbox();
      });
    }
    document.addEventListener('keydown', function (ev) {
      if ((ev.ctrlKey || ev.metaKey) && (ev.key === 'k' || ev.key === 'K')) {
        ev.preventDefault();
        if (state.railCollapsed) {
          state.railCollapsed = false;
          try { localStorage.setItem(RAIL_KEY, '0'); } catch (_) {}
          applyRailState();
        }
        const sInp = el('search-input');
        if (sInp) {
          sInp.focus();
          sInp.select();
        }
        return;
      }
      if (ev.key === 'Escape' && lb && !lb.hidden) {
        closeLightbox();
        return;
      }
      const sysM = el('sys-prompt-modal');
      if (ev.key === 'Escape' && sysM && !sysM.hidden) {
        closeSysPromptModal();
        return;
      }
      if (ev.key === 'Escape' && mcpModal && !mcpModal.hidden) {
        mcpModal.hidden = true;
        return;
      }
      if (ev.key === 'Escape' && (state.openMenuChatId || state.armedDeleteId)) {
        state.openMenuChatId = null;
        disarmDelete(false);
        renderChatList();
      }
    });
    document.addEventListener('click', function (ev) {
      let dirty = false;
      if (state.slashOpen && !ev.target.closest('.composer-wrap')) {
        closeSlashMenu();
      }
      if (state.openMenuChatId && !ev.target.closest('.chat-card.menu-open')) {
        state.openMenuChatId = null;
        dirty = true;
      }
      if (state.armedDeleteId) {
        const clickCard = ev.target.closest('.chat-card[data-chat-id]');
        if (!clickCard || clickCard.dataset.chatId !== state.armedDeleteId) {
          disarmDelete(false);
          dirty = true;
        }
      }
      if (dirty) renderChatList();
    });

    // Slash command popover interaction
    const slashMenu = el('slash-menu');
    if (slashMenu) {
      slashMenu.addEventListener('mousedown', function (ev) {
        if (ev.target.closest('.slash-item')) ev.preventDefault();
      });
      slashMenu.addEventListener('click', function (ev) {
        const btn = ev.target.closest('.slash-item');
        if (!btn) return;
        const idx = Number(btn.dataset.slashIdx);
        const item = state.slashItems[idx];
        if (item) applySlashSelection(item, false);
      });
      slashMenu.addEventListener('mousemove', function (ev) {
        const btn = ev.target.closest('.slash-item');
        if (!btn) return;
        const idx = Number(btn.dataset.slashIdx);
        if (Number.isInteger(idx) && idx !== state.slashActiveIdx && idx >= 0 && idx < state.slashItems.length) {
          state.slashActiveIdx = idx;
          syncSlashActiveRow(false);
        }
      });
    }

    // Composer textarea
    const ta = el('composer-input');
    ta.setAttribute('aria-controls', 'slash-menu');
    ta.setAttribute('aria-expanded', 'false');
    ta.addEventListener('input', function () {
      autoResizeComposer();
      saveDraftForChat(state.activeChatId, ta.value, state.pendingAttachments);
      updateSlashMenu();
    });
    ta.addEventListener('paste', function (ev) {
      const cd = ev.clipboardData;
      if (!cd || !cd.items) return;
      const files = [];
      for (const item of Array.from(cd.items)) {
        if (item.kind === 'file') {
          const f = item.getAsFile();
          if (f) files.push(f);
        }
      }
      if (files.length > 0) {
        ev.preventDefault();
        uploadFiles(files);
      }
    });
    ta.addEventListener('keydown', function (ev) {
      if (state.slashOpen) {
        if (ev.key === 'ArrowDown') {
          ev.preventDefault();
          moveSlashSelection(1);
          return;
        }
        if (ev.key === 'ArrowUp') {
          ev.preventDefault();
          moveSlashSelection(-1);
          return;
        }
        if (ev.key === 'Tab') {
          ev.preventDefault();
          applySlashSelection(state.slashItems[state.slashActiveIdx], true);
          return;
        }
        if (ev.key === 'Escape') {
          ev.preventDefault();
          closeSlashMenu(ta.value);
          return;
        }
        if (ev.key === 'Enter' && !ev.shiftKey) {
          ev.preventDefault();
          applySlashSelection(state.slashItems[state.slashActiveIdx], false);
          return;
        }
      }
      if (ev.key === 'Enter' && !ev.shiftKey) {
        ev.preventDefault();
        sendMessage();
      }
    });
    el('btn-send').addEventListener('click', sendMessage);
    el('btn-stop').addEventListener('click', stopStream);
    document.addEventListener('keydown', bumpChonkActivity, { passive: true });
    document.addEventListener('pointerdown', bumpChonkActivity, { passive: true });
  }

  async function boot() {
    applyPixelFxState();
    bumpChonkActivity();
    playFx(el('crt-screen'), 'power-on');
    inferOfflineTimezoneAndLocation();
    applyUiScale();
    applyReadingFont();
    applyChatSize();
    applyRailState();
    renderAutoScrollBtn();
    renderAutoImgBtn();
    bindEvents();
    loadMcpStatus();
    loadSystemPromptSettings(true);

    try {
      const cfg = await apiJson('/api/config');
      if (cfg.engine_url) updateEngineNavLinks(cfg.engine_url);
    } catch (_) {}

    await loadProjects();
    await loadChats();
    if (state.chats.length > 0) {
      await openChat(state.chats[0].id);
    } else {
      renderEffortControls();
      await loadMemories();
    }
    pollEngineStatus(true);
    pollEngineLive();
  }

  boot();
})();

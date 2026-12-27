/* MegaSlot Studio Chat — Stage M1 Pixel Chat Cockpit Controller (zero-dependency) */
(function () {
  'use strict';

  const R = window.MegaSlotRender;
  const SCALE_KEY = 'megaslot_studio_ui_scale';
  const RAIL_KEY = 'megaslot_studio_rail_collapsed';
  const AUTOSCROLL_KEY = 'megaslot_studio_autoscroll';
  const FONT_KEY = 'megaslot_studio_reading_font';
  const CHAT_SIZE_KEY = 'megaslot_studio_chat_size';
  const CHAT_THEME_KEY = 'megaslot_studio_chat_theme';
  const PIXEL_FX_KEY = 'megaslot_studio_pixel_fx';
  const CHAT_SIZE_CYCLE = ['xs', 's', 'm', 'l'];
  const AUTOIMG_KEY = 'megaslot_studio_auto_img';
  const MEM_COLLAPSED_KEY = 'megaslot_studio_mem_collapsed';
  const MEM_SEC_KEY = 'megaslot_studio_mem_sec_collapsed';
  const FOCUS_KEY = 'megaslot_studio_focus_mode';
  const DRAFTS_KEY = 'megaslot_studio_drafts';
  const RECENT_FOLDERS_KEY = 'megaslot_studio_recent_folders';
  const MUTE_EARCONS_KEY = 'megaslot_studio_mute_earcons';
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
    consolePublicUrl: '',
    activeTurnChatIds: new Set(),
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
    editingUserMsgId: null,
    editSelectedEffort: 'high',
    versionSwitchBusy: false,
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
    chatTheme: 'dark',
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
    artOpen: false,
    artList: [],
    artActiveId: null,
    artActiveVer: 1,
    artDetail: null,
    artVersionData: null,
    artMode: 'code', // 'code' | 'view' | 'diff' | 'edit'
    artDiffFrom: 1,
    artDiffTo: 1,
    artAnimGen: 0,
    jobsList: [],
    jobsSettings: { paused: false, window_start: '', window_end: '', rev: 0 },
    jobsRev: 0,
    jobsPollTimer: null,
    branchTree: null,
    abRuns: [],
    abVariantsDraft: [
      { effort: 'high', temperature: 0.0, lora_adapter: null },
      { effort: 'max', temperature: 0.7, lora_adapter: null }
    ],
    abPollTimer: null,
    backupList: [],
    streamFrozenKeys: new Map(),  // msgId -> string[] frozen block keys
    streamPatchTimer: null,
    streamLastPatchMs: 0,
    searchTimer: null,
    pollTimer: null,
    statusHoldUntil: 0,
    statusTimer: null,
    pendingAttachments: [],
    mountedFolders: [],
    folderMountPollTimer: null,
    folderMountHideTimer: null,
    folderMountChatId: null,
    approvedFetchUrlsByChat: new Map(), // chatId -> Set of approved fetch URLs (strict per-chat isolation)
    approvedUrls: new Set(), // active chat's persisted approvals, restored by openChat()
    memReadOn: true,
    memWriteMode: 'propose',
    memBinding: 'balanced',
    softHiddenMemIds: new Set(),
    audioUnlocked: false,
    visionEnabled: false,
    dragDepth: 0,
    webMode: 'auto',
    mcpStatus: null,
    compactionInfo: null,
    ctxPrefs: { inject_date_location: true, location: '', timezone: '', auto_compaction: true },
    inferredTz: '',
    inferredLocation: '',
    autoImg: true,
    expandedPhotoStrips: new Set(),
    openToolIds: new Set(),
    engineWasOnline: false,
    slashOpen: false,
    slashMode: 'cmd',
    slashItems: [],
    slashActiveIdx: 0,
    slashDismissedVal: null,
    autocompleteMode: 'local',
    ghostText: '',
    ghostSource: 'none',
    ghostInputVal: null,
    ghostDismissedVal: null,
    ghostAbort: null,
    ghostTimer: null,
    ghostPostTurnTimer1: null,
    ghostPostTurnTimer2: null,
    ghostComposing: false,
    ghostSeq: 0,
    pixelFxEnabled: true,
    chonkStickyMood: '',
    chonkStickyUntil: 0,
    chonkSleepTimer: null,
    chonkAsleep: false,
    idleFxTimer: null,
    focusMode: false,
    persistUiTimer: null,
    stickyPromptRaf: null,
    stickyPromptUserId: '',
    versionCompareState: null,
    memExplicitPref: false,
    unreadStreamBlocks: 0,
    lastCoinTurnKey: '',
    lastBustTurnKey: '',
    lastCtxHeartTier: '',
    hudWasOffline: false,
    hudReconnTimer: null,
    activeUserMsgId: '',
    vuPeakIdx: -1,
    vuPeakTimer: null,
    effSweepTimer: null,
    eggIdx: 0,
    showArchived: false,
    adapters: [],
    promptTemplates: [],
    editingProjectId: null,
    editingMemoryId: null,
    editingPromptId: null,
    pendingForkMsgId: null,
    savedComposerRange: null,
    slashReplaceRange: null,
    muteEarcons: false
  };

  try {
    const sc = localStorage.getItem(SCALE_KEY);
    if (sc && SCALE_CYCLE.includes(sc)) state.uiScale = sc;
    if (localStorage.getItem(RAIL_KEY) === '1') state.railCollapsed = true;
    state.focusMode = localStorage.getItem(FOCUS_KEY) === '1';
    if (localStorage.getItem(AUTOSCROLL_KEY) === '0') state.autoScroll = false;
    const rf = localStorage.getItem(FONT_KEY);
    if (rf === 'sans' || rf === 'mono') state.readingFont = rf;
    const cs = localStorage.getItem(CHAT_SIZE_KEY);
    if (cs && CHAT_SIZE_CYCLE.includes(cs)) state.chatSize = cs;
    const ct = localStorage.getItem(CHAT_THEME_KEY);
    if (ct === 'light' || ct === 'dark') state.chatTheme = ct;
    if (localStorage.getItem(PIXEL_FX_KEY) === '0') state.pixelFxEnabled = false;
    if (localStorage.getItem(MUTE_EARCONS_KEY) === '1') state.muteEarcons = true;
    const savedAutoImg = localStorage.getItem(AUTOIMG_KEY);
    if (savedAutoImg === '0') state.autoImg = false;
    else if (savedAutoImg === '1') state.autoImg = true;
    const mcPref = localStorage.getItem(MEM_COLLAPSED_KEY);
    if (mcPref === '1' || mcPref === '0') {
      state.memExplicitPref = true;
      state.memCollapsed = mcPref === '1';
    }
    const msRaw = localStorage.getItem(MEM_SEC_KEY);
    if (msRaw) {
      const parsedMs = JSON.parse(msRaw);
      if (parsedMs && typeof parsedMs === 'object') state.memSecCollapsed = parsedMs;
    }
  } catch (_) {}

  const el = function (id) { return document.getElementById(id); };

  function cssEscape(value) {
    const text = String(value == null ? '' : value);
    if (window.CSS && typeof window.CSS.escape === 'function') return window.CSS.escape(text);
    return text.replace(/[^a-zA-Z0-9_-]/g, function (ch) {
      return '\\' + ch.charCodeAt(0).toString(16) + ' ';
    });
  }

  function dataAttrSelector(name, value) {
    return '[' + name + '=\"' + cssEscape(value) + '\"]';
  }

  function msgArticleSelector(value) {
    return 'article.msg-block' + dataAttrSelector('data-msg-id', value);
  }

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
    document.body.classList.remove('idle-fx-paused');
    clearTimeout(state.chonkSleepTimer);
    clearTimeout(state.idleFxTimer);
    state.idleFxTimer = setTimeout(function () {
      if (!state.streaming && !state.engineBusy && !state.engineQueued) {
        document.body.classList.add('idle-fx-paused');
      }
    }, 60000);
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

  // ---- UI Scaling (Studio Chat keeps 100% crisp chrome up to 1440p so vertical reading space stays maximal) ----
  function computeUiScale(pref, vw, vh) {
    let eff = 1.0;
    if (!pref || pref === 'auto') {
      if (vw <= 2600) eff = 1.0;
      else eff = 1.25;
      const maxByH = Math.max(1.0, vh / 1080);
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

  // ---- SNES/CRT Pixel Loading & Async Progress Primitives ----
  const asyncActivities = new Map();
  const ASYNC_DONE_FLASH_MS = 1800;
  const ASYNC_ERR_FLASH_MS = 2800;
  const PX_SPIN_HTML = '<span class="px-spin" aria-hidden="true"></span>';

  function stripAsyncGlyph(text) {
    return String(text || '').replace(/^[✓⚠]\s*/, '');
  }

  function renderAsyncActivityBar() {
    const bar = el('async-activity-bar');
    const spin = el('aab-spin');
    const glyph = el('aab-glyph');
    const lbl = el('aab-label');
    const pctEl = el('aab-pct');
    const moreEl = el('aab-more');
    const fill = el('aab-bar-fill');
    if (!bar || !lbl || !fill) return;
    if (asyncActivities.size === 0) {
      bar.hidden = true;
      bar.classList.remove('is-done', 'is-error');
      fill.classList.remove('is-indet');
      fill.style.width = '0%';
      return;
    }
    let chosen = null;
    let busyCount = 0;
    const rank = { busy: 3, error: 2, done: 1 };
    const allLabels = [];
    asyncActivities.forEach(function (entry) {
      if (entry.state === 'busy') busyCount++;
      allLabels.push(stripAsyncGlyph(entry.label));
      if (!chosen) {
        chosen = entry;
      } else {
        const er = rank[entry.state] || 0;
        const cr = rank[chosen.state] || 0;
        if (er > cr || (er === cr && entry.ts >= chosen.ts)) chosen = entry;
      }
    });
    bar.hidden = false;
    bar.classList.toggle('is-done', chosen.state === 'done');
    bar.classList.toggle('is-error', chosen.state === 'error');
    if (spin) spin.hidden = chosen.state !== 'busy';
    if (glyph) {
      if (chosen.state === 'done') {
        glyph.hidden = false;
        glyph.textContent = '✓';
      } else if (chosen.state === 'error') {
        glyph.hidden = false;
        glyph.textContent = '⚠';
      } else {
        glyph.hidden = true;
        glyph.textContent = '';
      }
    }
    lbl.textContent = stripAsyncGlyph(chosen.label);
    const hasPct = typeof chosen.pct === 'number' && Number.isFinite(chosen.pct);
    const clampedPct = hasPct ? Math.max(0, Math.min(100, Math.round(chosen.pct))) : null;
    if (pctEl) {
      if (chosen.state === 'busy' && clampedPct !== null) {
        pctEl.hidden = false;
        pctEl.textContent = clampedPct + '%';
      } else {
        pctEl.hidden = true;
        pctEl.textContent = '';
      }
    }
    const extraCount = (busyCount > 1 ? busyCount - 1 : (asyncActivities.size > 1 ? asyncActivities.size - 1 : 0));
    if (moreEl) {
      if (extraCount > 0) {
        moreEl.hidden = false;
        moreEl.textContent = '(+' + extraCount + ')';
        moreEl.title = allLabels.join(' | ');
      } else {
        moreEl.hidden = true;
        moreEl.textContent = '';
        moreEl.removeAttribute('title');
      }
    }
    if (chosen.state === 'busy' && clampedPct === null) {
      fill.classList.add('is-indet');
      fill.style.width = '';
    } else {
      fill.classList.remove('is-indet');
      fill.style.width = (chosen.state === 'done' ? 100 : (clampedPct !== null ? clampedPct : 100)) + '%';
    }
  }

  function setAsyncActivity(key, opts) {
    const k = String(key || 'default');
    const cfg = opts || {};
    const prev = asyncActivities.get(k);
    if (prev && prev.timer) {
      clearTimeout(prev.timer);
      prev.timer = null;
    }
    const nextState = (cfg.state === 'done' || cfg.state === 'error') ? cfg.state : 'busy';
    const entry = {
      key: k,
      label: String(cfg.label || ''),
      pct: (typeof cfg.pct === 'number' && Number.isFinite(cfg.pct)) ? cfg.pct : null,
      state: nextState,
      ts: Date.now(),
      timer: null
    };
    if (nextState === 'done' || nextState === 'error') {
      const delay = nextState === 'done' ? ASYNC_DONE_FLASH_MS : ASYNC_ERR_FLASH_MS;
      entry.timer = setTimeout(function () {
        const cur = asyncActivities.get(k);
        if (cur === entry) {
          asyncActivities.delete(k);
          renderAsyncActivityBar();
        }
      }, delay);
    }
    asyncActivities.set(k, entry);
    renderAsyncActivityBar();
  }

  function clearAsyncActivity(key, doneLabel, isErr) {
    const k = String(key || 'default');
    if (doneLabel) {
      setAsyncActivity(k, { label: String(doneLabel), pct: 100, state: isErr ? 'error' : 'done' });
      return;
    }
    const prev = asyncActivities.get(k);
    if (prev && prev.timer) clearTimeout(prev.timer);
    if (prev) {
      asyncActivities.delete(k);
      renderAsyncActivityBar();
    }
  }

  async function withPixelBusy(btnEl, busyText, asyncFn) {
    if (!btnEl) return await asyncFn();
    const alreadyBusy = btnEl.dataset.pxBusy === '1';
    const origHtml = alreadyBusy ? btnEl.dataset.pxOrigHtml : btnEl.innerHTML;
    const origDisabled = alreadyBusy ? (btnEl.dataset.pxOrigDisabled === '1') : !!btnEl.disabled;
    if (!alreadyBusy) {
      btnEl.dataset.pxBusy = '1';
      btnEl.dataset.pxOrigHtml = origHtml;
      btnEl.dataset.pxOrigDisabled = origDisabled ? '1' : '0';
    }
    btnEl.disabled = true;
    btnEl.setAttribute('aria-busy', 'true');
    btnEl.classList.add('px-busy');
    const txt = (busyText !== undefined && busyText !== null && String(busyText) !== '')
      ? R.escHtml(String(busyText))
      : '';
    btnEl.innerHTML = PX_SPIN_HTML + txt;
    try {
      return await asyncFn();
    } finally {
      if (btnEl.dataset.pxBusy === '1') {
        btnEl.innerHTML = btnEl.dataset.pxOrigHtml;
        btnEl.disabled = btnEl.dataset.pxOrigDisabled === '1';
        btnEl.classList.remove('px-busy');
        btnEl.removeAttribute('aria-busy');
        delete btnEl.dataset.pxBusy;
        delete btnEl.dataset.pxOrigHtml;
        delete btnEl.dataset.pxOrigDisabled;
      }
    }
  }

  function xhrUploadWithProgress(url, formData, opts) {
    const cfg = opts || {};
    return new Promise(function (resolve, reject) {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', url, true);
      xhr.responseType = 'text';
      if (xhr.upload) {
        xhr.upload.addEventListener('progress', function (ev) {
          if (ev && ev.lengthComputable && ev.total > 0 && typeof cfg.onUploadProgress === 'function') {
            const pct = Math.max(0, Math.min(100, Math.round((ev.loaded / ev.total) * 100)));
            cfg.onUploadProgress(pct, ev.loaded, ev.total);
          }
        });
        xhr.upload.addEventListener('load', function () {
          if (typeof cfg.onUploadDone === 'function') cfg.onUploadDone();
        });
      }
      xhr.addEventListener('load', function () {
        let data = {};
        try {
          data = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        } catch (_) {
          data = {};
        }
        resolve({
          ok: xhr.status >= 200 && xhr.status < 300,
          status: xhr.status,
          data: data
        });
      });
      xhr.addEventListener('error', function () {
        reject(new Error('Network error during upload'));
      });
      xhr.addEventListener('abort', function () {
        reject(new Error('Upload aborted'));
      });
      xhr.send(formData);
    });
  }

  function setBackupInlineStatus(kind, opts) {
    const isBundle = kind === 'bundle';
    const line = el(isBundle ? 'bundle-status-line' : 'backup-status-line');
    const track = el(isBundle ? 'bundle-progress-track' : 'backup-progress-track');
    const fill = el(isBundle ? 'bundle-progress-fill' : 'backup-progress-fill');
    const cfg = opts || {};
    if (line) {
      line.hidden = !!cfg.hidden;
      line.classList.toggle('is-done', cfg.state === 'done');
      line.classList.toggle('is-error', cfg.state === 'error');
      if (cfg.state === 'busy') {
        line.innerHTML = PX_SPIN_HTML + '<span>' + R.escHtml(String(cfg.text || '')) + '</span>';
      } else {
        line.textContent = String(cfg.text || '');
      }
    }
    if (track && fill) {
      if (!cfg.showBar) {
        track.hidden = true;
        fill.classList.remove('is-indet', 'is-done', 'is-error');
        fill.style.width = '0%';
      } else {
        track.hidden = false;
        fill.classList.toggle('is-done', cfg.state === 'done');
        fill.classList.toggle('is-error', cfg.state === 'error');
        if (typeof cfg.pct === 'number' && Number.isFinite(cfg.pct)) {
          fill.classList.remove('is-indet');
          fill.style.width = Math.max(0, Math.min(100, Math.round(cfg.pct))) + '%';
        } else {
          fill.classList.add('is-indet');
          fill.style.width = '';
        }
      }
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

  function fmtTokenPrecise(tokens) {
    const n = Math.max(0, Number(tokens || 0));
    if (n >= 1048576) return (n / 1048576).toFixed(1).replace(/\.0$/, '') + 'M';
    if (n >= 1000) return (n / 1000).toFixed(1).replace(/\.0$/, '') + 'K';
    return String(Math.round(n));
  }

  function fmtTokenCap(tokens) {
    const n = Math.max(0, Number(tokens || 0));
    if (n >= 1048576 && n % 1048576 === 0) return Math.round(n / 1048576) + 'M';
    if (n >= 1000000 && Math.abs(n - 1048576) < 40000) return '1M';
    if (n >= 8000000) return Math.round(n / 1048576) + 'M';
    if (n >= 1024 && n % 1024 === 0 && (n / 1024) >= 64) return Math.round(n / 1024) + 'K';
    if (n >= 1000) return Math.round(n / 1000) + 'K';
    return String(Math.round(n));
  }

  function copyText(text) {
    const str = String(text == null ? '' : text);
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      return navigator.clipboard.writeText(str);
    }
    return new Promise(function (resolve, reject) {
      try {
        const helper = document.createElement('textarea');
        helper.value = str;
        helper.setAttribute('readonly', '');
        helper.style.position = 'fixed';
        helper.style.left = '-9999px';
        document.body.appendChild(helper);
        helper.select();
        const ok = document.execCommand('copy');
        document.body.removeChild(helper);
        if (ok) resolve();
        else reject(new Error('Clipboard unavailable'));
      } catch (err) {
        reject(err);
      }
    });
  }

  function closePixelModal(modal, onDone) {
    if (!modal || modal.hidden) {
      if (typeof onDone === 'function') onDone();
      return;
    }
    const box = modal.querySelector('.lightbox-box');
    const finish = function () {
      modal.hidden = true;
      if (box) box.classList.remove('fx-reveal-out');
      if (typeof onDone === 'function') onDone();
    };
    if (!state.pixelFxEnabled || !box) {
      finish();
      return;
    }
    box.classList.add('fx-reveal-out');
    setTimeout(finish, 140);
  }

  function insertTextAtCursor(ta, text, replaceStart, replaceEnd) {
    if (!ta) return;
    const val = String(ta.value || '');
    const start = (typeof replaceStart === 'number' && replaceStart >= 0)
      ? Math.min(replaceStart, val.length)
      : (typeof ta.selectionStart === 'number' ? ta.selectionStart : val.length);
    const end = (typeof replaceEnd === 'number' && replaceEnd >= start)
      ? Math.min(replaceEnd, val.length)
      : (typeof ta.selectionEnd === 'number' ? Math.max(start, ta.selectionEnd) : start);
    const before = val.slice(0, start);
    const after = val.slice(end);
    const ins = String(text == null ? '' : text);
    ta.value = before + ins + after;
    const caret = before.length + ins.length;
    try {
      ta.focus();
      ta.setSelectionRange(caret, caret);
    } catch (_) {}
    autoResizeComposer();
    saveDraftForChat(state.activeChatId, ta.value, state.pendingAttachments);
  }

  function renderSfxToggle() {
    const btn = el('btn-sfx-toggle');
    if (!btn) return;
    btn.textContent = state.muteEarcons ? '[SFX OFF]' : '[SFX ON]';
    btn.setAttribute('aria-pressed', state.muteEarcons ? 'true' : 'false');
    btn.className = 'ctl-btn ' + (state.muteEarcons ? 'neutral' : 'ok');
    btn.title = state.muteEarcons
      ? 'PERSIST earcons muted — click to enable'
      : 'PERSIST earcons enabled — click to mute';
  }

  function toggleSfxMute() {
    state.muteEarcons = !state.muteEarcons;
    try { localStorage.setItem(MUTE_EARCONS_KEY, state.muteEarcons ? '1' : '0'); } catch (_) {}
    renderSfxToggle();
    setStatus(state.muteEarcons ? 'SFX earcons muted' : 'SFX earcons enabled', false, 1800);
  }

  function populateAdapterSelect(selectEl, selectedVal) {
    if (!selectEl) return;
    const cur = selectedVal === undefined
      ? selectEl.value
      : (selectedVal === null ? '__default__' : String(selectedVal));
    const opts = [
      '<option value="__default__">Engine default</option>',
      '<option value="">Base only</option>'
    ];
    const list = Array.isArray(state.adapters) ? state.adapters : [];
    const seen = new Set(['__default__', '']);
    list.forEach(function (name) {
      const clean = String(name || '').trim();
      if (!clean || seen.has(clean)) return;
      seen.add(clean);
      opts.push('<option value="' + R.escHtml(clean) + '">' + R.escHtml(clean) + '</option>');
    });
    if (cur && !seen.has(cur)) {
      opts.push('<option value="' + R.escHtml(cur) + '">' + R.escHtml(cur) + '</option>');
    }
    selectEl.innerHTML = opts.join('');
    selectEl.value = seen.has(cur) || cur ? cur : '__default__';
  }

  function readAdapterSelectValue(selectEl) {
    if (!selectEl) return null;
    const v = selectEl.value;
    if (v === '__default__' || v === undefined) return null;
    return String(v);
  }

  function renderAdapterSelects() {
    populateAdapterSelect(el('new-chat-adapter-select'));
    populateAdapterSelect(el('fork-adapter-select'));
  }

  function renderActiveAdapterChip() {
    const chip = el('adapter-active-chip');
    if (!chip) return;
    const chat = state.activeChat;
    if (!chat || chat.lora_adapter === null || chat.lora_adapter === undefined) {
      chip.hidden = true;
      chip.textContent = '';
      return;
    }
    const val = String(chat.lora_adapter).trim();
    chip.textContent = val ? ('ADAPTER: ' + val) : 'BASE ONLY';
    chip.title = val ? ('Pinned LoRA adapter: ' + val) : 'Pinned to base model only (no LoRA)';
    chip.hidden = false;
  }

  async function loadAdapters(forceRefresh) {
    try {
      const url = forceRefresh ? '/api/adapters?refresh=1' : '/api/adapters';
      const data = await apiJson(url);
      state.adapters = (data && Array.isArray(data.adapters)) ? data.adapters : [];
    } catch (_) {
      state.adapters = [];
    }
    renderAdapterSelects();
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
    let clean = String(baseUrl || 'http://127.0.0.1:4481').replace(/\/+$/, '');
    let portLabel = '';
    try {
      const u = new URL(clean);
      const pageHost = String(window.location.hostname || '').toLowerCase();
      const isPageLoopback = !pageHost || pageHost === '127.0.0.1' || pageHost === 'localhost' || pageHost === '::1' || pageHost === '[::1]';
      const targetHost = String(u.hostname || '').toLowerCase();
      const isTargetLoopback = targetHost === '127.0.0.1' || targetHost === 'localhost' || targetHost === '::1' || targetHost === '[::1]';
      if (state.consolePublicUrl) {
        clean = String(state.consolePublicUrl).replace(/\/+$/, '');
        portLabel = '';
      } else if (!isPageLoopback && isTargetLoopback) {
        const proto = (window.location.protocol === 'https:') ? 'https:' : 'http:';
        const port = (window.location.port === '8482') ? '8481' : (u.port || '4481');
        clean = proto + '//' + window.location.hostname + ':' + port;
        portLabel = ':' + port;
      } else {
        portLabel = u.port ? (':' + u.port) : '';
      }
    } catch (_) {}
    state.engineUrl = clean;
    const c = el('nav-console');
    const m2 = el('nav-monitor2');
    const lc = el('nav-living');
    const st = el('nav-settings');
    if (c) { c.href = clean + '/#console'; c.textContent = ''; c.innerHTML = '<span class="tab-pip"></span>CONSOLE' + (portLabel ? ' (' + portLabel + ')' : ''); }
    if (m2) m2.href = clean + '/?mode=monitor2';
    if (lc) lc.href = clean + '/#living';
    if (st) st.href = clean + '/#settings';
  }

  function stickyPromptCandidate() {
    const scroller = el('chat-scroll');
    const list = el('msg-list');
    if (!scroller || !list) return null;
    const viewport = scroller.getBoundingClientRect();
    const articles = Array.from(list.querySelectorAll('article.msg-block'));
    let candidate = null;
    for (const art of articles) {
      const msg = state.messages.find(function (m) { return m && m.id === art.dataset.msgId; });
      if (!msg || msg.role !== 'assistant') continue;
      const bubble = art.querySelector('.js-msg-bubble');
      if (!bubble || bubble.hidden) continue;
      const rect = bubble.getBoundingClientRect();
      if (rect.height <= 420 || rect.top >= viewport.top + 2 || rect.bottom <= viewport.top + 40) continue;
      const idx = state.messages.findIndex(function (m) { return m && m.id === msg.id; });
      let userMsg = null;
      for (let i = idx - 1; i >= 0; i--) {
        if (state.messages[i] && state.messages[i].role === 'user') {
          userMsg = state.messages[i];
          break;
        }
      }
      let userId = userMsg ? userMsg.id : '';
      let userText = userMsg ? String(userMsg.content || '') : '';
      if (!userId) {
        let prev = art.previousElementSibling;
        while (prev && prev.dataset.msgId) {
          const prevMsg = state.messages.find(function (m) { return m && m.id === prev.dataset.msgId; });
          if (prevMsg && prevMsg.role === 'user') {
            userId = prevMsg.id;
            userText = String(prevMsg.content || '');
            break;
          }
          prev = prev.previousElementSibling;
        }
      }
      if (!userId || !userText.trim()) continue;
      if (!candidate || rect.top > candidate.rect.top) candidate = { rect: rect, userId: userId, text: userText };
    }
    return candidate;
  }

  function updateStickyPromptBar() {
    state.stickyPromptRaf = null;
    const bar = el('sticky-prompt-bar');
    if (!bar) return;
    const candidate = stickyPromptCandidate();
    if (!candidate) {
      bar.hidden = true;
      bar.textContent = '';
      delete bar.dataset.userMsgId;
      state.stickyPromptUserId = '';
      return;
    }
    const clean = String(candidate.text || '').replace(/\s+/g, ' ').trim();
    const clipped = clean.length > 88 ? clean.slice(0, 87) + '…' : clean;
    bar.textContent = '↑ ' + clipped;
    bar.dataset.userMsgId = candidate.userId;
    bar.hidden = false;
    state.stickyPromptUserId = candidate.userId;
  }

  function scheduleStickyPromptUpdate() {
    if (state.stickyPromptRaf !== null) return;
    state.stickyPromptRaf = requestAnimationFrame(updateStickyPromptBar);
  }

  // ---- Auto-scroll (F6: bouncing chevron + unread block count while scrolled up during streaming) ----
  function renderAutoScrollBtn() {
    const b = el('btn-autoscroll');
    if (!b) return;
    const show = !state.autoScroll || state.autoScrollPaused;
    b.hidden = !show;
    if (!show) {
      state.unreadStreamBlocks = 0;
    }
    if (show) {
      const cnt = state.unreadStreamBlocks > 0 ? state.unreadStreamBlocks : 0;
      b.className = 'ctl-btn autoscroll-btn paused' + (cnt > 0 ? ' has-new' : '');
      const cntEl = el('latest-cnt');
      if (cntEl) {
        cntEl.hidden = cnt <= 0;
        if (cnt > 0) cntEl.textContent = '+' + cnt;
      }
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
    state.unreadStreamBlocks = 0;
    try { localStorage.setItem(AUTOSCROLL_KEY, '1'); } catch (_) {}
    renderAutoScrollBtn();
    applyAutoScroll();
  }

  function setFocusMode(on, announce) {
    state.focusMode = !!on;
    document.body.classList.toggle('focus-mode', state.focusMode);
    const app = el('app-shell');
    if (app) {
      if (state.focusMode) app.setAttribute('data-focus-mode', '1');
      else app.removeAttribute('data-focus-mode');
    }
    try { localStorage.setItem(FOCUS_KEY, state.focusMode ? '1' : '0'); } catch (_) {}
    const btn = el('btn-focus-toggle');
    if (btn) {
      btn.textContent = state.focusMode ? '⛶ FOCUS: ON' : '⛶ FOCUS: OFF';
      btn.setAttribute('aria-pressed', state.focusMode ? 'true' : 'false');
    }
    const toolbarBtn = el('btn-focus-toolbar');
    if (toolbarBtn) {
      toolbarBtn.classList.toggle('active', state.focusMode);
      toolbarBtn.setAttribute('aria-pressed', state.focusMode ? 'true' : 'false');
      toolbarBtn.title = state.focusMode ? 'Exit reading focus mode (Ctrl+Shift+F)' : 'Toggle reading focus mode (Ctrl+Shift+F)';
    }
    if (announce) setStatus(state.focusMode ? 'Focus mode ON (Esc or /focus to exit)' : 'Focus mode OFF', false, 2000);
    scheduleStickyPromptUpdate();
  }

  function toggleViewPopover(forceOpen) {
    const pop = el('view-popover');
    const btn = el('btn-view-pop');
    if (!pop || !btn) return;
    const next = forceOpen !== undefined ? !!forceOpen : pop.hidden;
    pop.hidden = !next;
    btn.setAttribute('aria-expanded', next ? 'true' : 'false');
    btn.classList.toggle('ok', next);
  }

  // F8: Same-tab CRT Channel-Flip transition between Studio (:4482) and Console (:4481)
  function navigateWithChannelFlip(href) {
    if (!href) return;
    const ov = el('ch-flip-overlay');
    if (!state.pixelFxEnabled || !ov) {
      window.location.href = href;
      return;
    }
    ov.hidden = false;
    setTimeout(function () {
      window.location.href = href;
    }, 135);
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

  function applyChatTheme(retheme) {
    const t = state.chatTheme === 'light' ? 'light' : 'dark';
    const crt = el('crt-screen');
    if (crt) crt.dataset.chatTheme = t;
    document.documentElement.dataset.chatTheme = t;
    const btn = el('btn-chat-theme');
    if (btn) btn.textContent = t === 'light' ? '☀ LIGHT' : '☾ DARK';
    const seg = el('settings-chat-theme-seg');
    if (seg) {
      seg.querySelectorAll('button[data-chat-theme-opt]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.chatThemeOpt === t);
      });
    }
    if (R && typeof R.setTheme === 'function') {
      R.setTheme(t);
      if (retheme && typeof R.rethemeDiagrams === 'function') {
        R.rethemeDiagrams(el('msg-list'));
      }
    }
  }

  function setChatTheme(nextTheme, announce) {
    const t = nextTheme === 'light' ? 'light' : 'dark';
    state.chatTheme = t;
    try { localStorage.setItem(CHAT_THEME_KEY, t); } catch (_) {}
    applyChatTheme(true);
    flashEepromBar();
    if (announce) setStatus('Chat theme: ' + t.toUpperCase(), false, 1800);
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
          '<button type="button" class="proj-edit-btn" data-proj-edit="' + R.escHtml(p.id) + '" title="Edit project &amp; pinned summary">EDIT</button>' +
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
    const isSoftHidden = state.softHiddenMemIds.has(m.id);
    const cls = 'mem-card'
      + (m.pinned ? ' pinned' : '')
      + (isWeb ? ' web' : '')
      + (isProp ? ' proposed' : '')
      + (isConflict ? ' conflict' : '')
      + (isStale ? ' stale' : '')
      + (isSoftHidden ? ' is-soft-hidden' : '')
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
      '<button type="button" class="cc-btn" data-mem-act="edit" data-mem-id="' + R.escHtml(m.id) + '" title="Edit memory title &amp; content">EDIT</button>'
    );
    inlineActs.push(
      '<button type="button" class="cc-btn" data-mem-act="soft-hide" data-mem-id="' + R.escHtml(m.id) + '" title="' + (isSoftHidden ? 'Show card in sidebar (stays active in prompt)' : 'Hide card from sidebar (stays active in prompt)') + '">' + (isSoftHidden ? 'SHOW' : 'HIDE') + '</button>'
    );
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
          '<svg class="px mem-empty-card-svg" width="38" height="34" viewBox="0 0 22 20" aria-hidden="true">' +
            '<rect x="2" y="13" width="18" height="6" fill="#232b36"/><rect x="4" y="15" width="14" height="2" fill="#090c10"/>' +
            '<path d="M5 1h10l2 2v9H5z" fill="#6b7788"/><path d="M6 2h8l2 2v7H6z" fill="#8f9cad"/>' +
            '<rect x="7" y="3" width="2" height="2" fill="#d9b04a"/><rect x="10" y="3" width="2" height="2" fill="#d9b04a"/><rect x="13" y="3" width="2" height="2" fill="#d9b04a"/>' +
            '<rect x="7" y="6" width="8" height="4" fill="#1b232e"/><rect x="8" y="7" width="4" height="1" fill="#6ef785"/>' +
          '</svg>' +
          '<div class="mem-empty-title">INSERT MEMORY CARD<span class="mem-empty-cur" aria-hidden="true"></span></div>' +
        '</div>';
      return;
    }

    const sections = [];
    const bindLbl = state.memBinding === 'strict' ? 'STRIKT' : (state.memBinding === 'fresh' ? 'FRISCH' : 'BALANCED');
    const ogCtrlBar =
      '<div class="mem-og-ctrl-bar">' +
        '<button type="button" class="cc-btn mem-og-ctrl-btn' + (state.memReadOn ? ' pin-on' : '') + '" data-mem-og="read" title="Memory Lesen ein/aus">LESEN: ' + (state.memReadOn ? 'AN' : 'AUS') + '</button>' +
        '<button type="button" class="cc-btn mem-og-ctrl-btn' + (state.memWriteMode === 'propose' ? ' pin-on' : '') + '" data-mem-og="write" title="Memory Schreiben: Vorschlag oder Aus">SCHREIBEN: ' + (state.memWriteMode === 'propose' ? 'VORSCHLAG' : 'AUS') + '</button>' +
        '<button type="button" class="cc-btn mem-og-ctrl-btn" data-mem-og="bind" title="Gedächtnis-Bindung: Strikt / Balanced / Frischer Blick">BINDUNG: ' + bindLbl + '</button>' +
      '</div>';
    sections.push(ogCtrlBar);
    if (review.length > 0) {
      const shown = state.reviewShowAll ? review : review.slice(0, 3);
      const hiddenCount = review.length - shown.length;
      const bulkBar =
        '<div class="mem-review-bulk-bar">' +
          '<button type="button" class="cc-btn pin-on mem-bulk-btn" data-mem-bulk="approve" title="Alle ' + review.length + ' Vorschläge annehmen">✓ ALLE (' + review.length + ')</button>' +
          '<button type="button" class="cc-btn del mem-bulk-btn" data-mem-bulk="reject" title="Alle ' + review.length + ' Vorschläge ablehnen">✕ ALLE</button>' +
        '</div>';
      const moreBtn = review.length > 3
        ? '<button type="button" class="mem-more-btn" data-mem-review-more="1">' +
            (state.reviewShowAll ? 'SHOW LESS' : ('+' + hiddenCount + ' MORE')) +
          '</button>'
        : '';
      sections.push(renderMemSection('review', 'REVIEW', 'prop', review, bulkBar + shown.map(renderMemoryCard).join('') + moreBtn));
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
    if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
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

    if (hud) {
      hud.classList.toggle('is-dim', state.liveFailCount >= 2 && state.liveFailCount < 3);
      hud.setAttribute('data-phase', phase);
    }
    // F10: SMPTE NO SIGNAL overlay on offline + cleanly fading reconnect line (never lingers!)
    const smpte = el('hud-smpte-overlay');
    if (smpte) smpte.hidden = phase !== 'offline';
    if (phase === 'offline') {
      state.hudWasOffline = true;
      if (hud) hud.classList.remove('is-reconnected');
    } else if (state.hudWasOffline) {
      state.hudWasOffline = false;
      if (hud && state.pixelFxEnabled) {
        hud.classList.remove('is-reconnected');
        void hud.offsetWidth;
        hud.classList.add('is-reconnected');
        clearTimeout(state.hudReconnTimer);
        state.hudReconnTimer = setTimeout(function () {
          hud.classList.remove('is-reconnected');
        }, 420);
      }
    }
    // F1: Prefill Read-Head scan bar on the active user bubble
    if (state.activeUserMsgId) {
      const uNode = el('msg-list') && el('msg-list').querySelector('article[data-msg-id="' + CSS.escape(state.activeUserMsgId) + '"] .user-body');
      if (uNode) {
        if (phase === 'prefill' && state.streaming) {
          const pct = live.prefill_pct !== null && live.prefill_pct !== undefined
            ? Math.min(82, Math.max(0, Number(live.prefill_pct) * 0.82))
            : 25;
          uNode.style.setProperty('--prefill-top', pct.toFixed(0) + '%');
          uNode.classList.add('is-prefilling');
          uNode.classList.remove('prefill-done');
        } else if (uNode.classList.contains('is-prefilling')) {
          uNode.classList.remove('is-prefilling');
          uNode.classList.add('prefill-done');
          setTimeout(function () { uNode.classList.remove('prefill-done'); }, 540);
        }
      }
    }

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
      // F4: Low-Context Pixel Heart (3x blink at >=85% + /compact hint; red pulse at >=95%)
      const heart = el('hud-ctx-heart');
      const hint = el('hud-compact-hint');
      const nextTier = cPct >= 95 ? 'crit' : (cPct >= 85 ? 'warn' : '');
      if (heart) {
        heart.hidden = !nextTier;
        if (nextTier !== state.lastCtxHeartTier) {
          state.lastCtxHeartTier = nextTier;
          heart.classList.remove('warn', 'crit');
          if (nextTier) {
            void heart.offsetWidth;
            heart.classList.add(nextTier);
          }
        }
      }
      if (hint) hint.hidden = !nextTier;
    } else if (ctxUsed > 0) {
      if (ctxFill) { ctxFill.style.width = '0%'; ctxFill.className = 'hud-bar-fill ctx'; }
      if (ctxTxt) ctxTxt.textContent = fmtHudCount(ctxUsed);
      const heart = el('hud-ctx-heart');
      const hint = el('hud-compact-hint');
      if (heart) heart.hidden = true;
      if (hint) hint.hidden = true;
    } else if (ctxMax > 0) {
      if (ctxFill) { ctxFill.style.width = '0%'; ctxFill.className = 'hud-bar-fill ctx'; }
      if (ctxTxt) ctxTxt.textContent = '— / ' + fmtHudCount(ctxMax);
      const heart = el('hud-ctx-heart');
      const hint = el('hud-compact-hint');
      if (heart) heart.hidden = true;
      if (hint) hint.hidden = true;
    } else {
      if (ctxFill) { ctxFill.style.width = '0%'; ctxFill.className = 'hud-bar-fill ctx'; }
      if (ctxTxt) ctxTxt.textContent = '—';
      const heart = el('hud-ctx-heart');
      const hint = el('hud-compact-hint');
      if (heart) heart.hidden = true;
      if (hint) hint.hidden = true;
    }

    // Row 5: Prefix cache badge + F2 Gold-Coin (>=90% hit) + F3 Cracked Cartridge on Bust
    let cPctVal = null;
    let cReused = 0;
    let cPrompt = 0;
    let cIsHistorical = false;
    if (isOwnTurn && live.prefix_hit_pct !== null && live.prefix_hit_pct !== undefined && Number(live.prompt_tokens || 0) > 0) {
      cPctVal = Number(live.prefix_hit_pct);
      cReused = Number(live.prefix_hit || 0);
      cPrompt = Number(live.prompt_tokens || 0);
    } else if (lastAsst && Number(lastAsst.prompt_tokens || 0) > 0) {
      cPrompt = Number(lastAsst.prompt_tokens || 0);
      cReused = Number(lastAsst.cached_tokens || 0);
      cPctVal = (cReused / cPrompt) * 100;
      cIsHistorical = true;
    } else if (live.prefix_hit_pct !== null && live.prefix_hit_pct !== undefined && Number(live.prompt_tokens || 0) > 0) {
      cPctVal = Number(live.prefix_hit_pct);
      cReused = Number(live.prefix_hit || 0);
      cPrompt = Number(live.prompt_tokens || 0);
    }
    const bustCart = el('hud-bust-cart');
    const bustTick = el('hud-ctx-bust-tick');
    const coinEl = el('hud-cache-coin');
    const coinTxt = el('hud-cache-coin-txt');
    const turnCacheKey = (state.activeChatId || '') + ':' + (lastAsst ? lastAsst.id : '') + ':' + (live.seq || '') + ':' + Math.round(cReused);
    if (cacheBadge) {
      if (cPctVal !== null && cPctVal >= 90) {
        cacheBadge.className = 'hud-cache-badge ok';
        cacheBadge.textContent = cPctVal.toFixed(1) + '% HIT · ' + fmtHudCount(cReused) + ' reused';
        if (bustCart) bustCart.hidden = true;
        if (bustTick) bustTick.hidden = true;
        if (!cIsHistorical && cReused >= 256 && turnCacheKey !== state.lastCoinTurnKey) {
          state.lastCoinTurnKey = turnCacheKey;
          if (coinTxt) coinTxt.textContent = '+' + fmtHudCount(cReused);
          playFx(coinEl, 'coin-pop');
        }
      } else if (cPctVal !== null && cPctVal > 0) {
        cacheBadge.className = 'hud-cache-badge warn';
        cacheBadge.textContent = 'PARTIAL · ' + Math.round(cPctVal) + '%';
        const showBust = !cIsHistorical && cPctVal < 75 && cPrompt >= 1024;
        if (bustCart) bustCart.hidden = !showBust;
        if (bustTick) {
          bustTick.hidden = !showBust;
          if (showBust && ctxMax > 0) {
            bustTick.style.left = Math.min(98, Math.max(2, (cReused / ctxMax) * 100)).toFixed(1) + '%';
          }
        }
        if (showBust && turnCacheKey !== state.lastBustTurnKey) {
          state.lastBustTurnKey = turnCacheKey;
          playFx(bustCart, 'bust-crack');
          playFx(bustTick, 'bust-tick');
        }
      } else if (cPctVal === 0 && (hasPriorAssistantMsg() || state.messages.length > 2) && cPrompt > 0) {
        cacheBadge.className = 'hud-cache-badge ' + (cIsHistorical ? 'muted' : 'warn');
        cacheBadge.textContent = cIsHistorical
          ? ('LAST · ' + fmtHudCount(cPrompt) + ' ctx')
          : ('COLD · re-read ' + fmtHudCount(cPrompt));
        if (bustCart) bustCart.hidden = cIsHistorical;
        if (bustTick) bustTick.hidden = true;
        if (!cIsHistorical && turnCacheKey !== state.lastBustTurnKey) {
          state.lastBustTurnKey = turnCacheKey;
          playFx(bustCart, 'bust-crack');
        }
      } else {
        cacheBadge.className = 'hud-cache-badge muted';
        cacheBadge.textContent = 'NEW';
        if (bustCart) bustCart.hidden = true;
        if (bustTick) bustTick.hidden = true;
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
    try {
      const act = await apiJson('/api/turns/active');
      if (myPollGen === state.livePollGen && act && Array.isArray(act.turns)) {
        const nextSet = new Set(act.turns.map(function (t) { return String(t.chat_id || ''); }).filter(Boolean));
        const prevSig = Array.from(state.activeTurnChatIds).sort().join(',');
        const nextSig = Array.from(nextSet).sort().join(',');
        if (prevSig !== nextSig) {
          state.activeTurnChatIds = nextSet;
          state.chats.forEach(function (c) { c.has_active_turn = nextSet.has(String(c.id)); });
          renderChatList();
        }
      }
    } catch (_) {}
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
      level = rem <= 10 ? 'crit' : (rem <= 60 ? 'warn' : 'on');
    }

    if (hudRun) {
      hudRun.textContent = label;
      hudRun.className = 'hud-maxrun ' + level;
    }
    if (stripPill) {
      // Show compact F5 hourglass pill inline in composer when right rail is collapsed or in last 60s!
      const showInline = state.memCollapsed || level === 'warn' || level === 'crit';
      stripPill.hidden = !showInline;
      if (showInline) {
        stripPill.className = 'runtime-pill' + (level === 'crit' ? ' crit' : (level === 'warn' ? ' warn' : ''));
        const txtEl = el('runtime-pill-txt');
        if (txtEl) txtEl.textContent = 'MAX ' + label;
        else stripPill.textContent = 'MAX ' + label;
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
    pills.push({ scope: 'free', label: 'NO PROJECT ' + (counts.free || 0), active: curScope === 'free' });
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
    if (state.showArchived) {
      params.set('archived', '1');
    }
    const qs = params.toString();
    const url = qs ? ('/api/chats?' + qs) : '/api/chats';
    try {
      const data = await apiJson(url);
      state.chats = Array.isArray(data.chats) ? data.chats : [];
      if (!state.projectFilter || state.projectFilter === 'all') {
        state.activeTurnChatIds = new Set(
          state.chats.filter(function (c) { return !!c.has_active_turn; }).map(function (c) { return String(c.id); })
        );
      } else {
        state.chats.forEach(function (c) {
          if (c.has_active_turn) state.activeTurnChatIds.add(String(c.id));
          else state.activeTurnChatIds.delete(String(c.id));
        });
      }
      if (!state.searchQuery.trim()) {
        renderChatList();
      }
    } catch (err) {
      setStatus('Failed to load chats: ' + err.message, true, 4000);
    }
  }

  let searchSpinTimer = null;

  function clearSearchSpinner() {
    if (searchSpinTimer) {
      clearTimeout(searchSpinTimer);
      searchSpinTimer = null;
    }
    const sp = el('search-hd-spin');
    if (sp) sp.hidden = true;
  }

  async function runSearch(query, scope) {
    const q = String(query !== undefined ? query : state.searchQuery).trim();
    if (!q) {
      state.searchReqSeq++;
      clearSearchSpinner();
      state.searchResults = null;
      state.searchSelectedIdx = -1;
      renderSearchScopeBar();
      renderChatList();
      return;
    }
    const effScope = scope || state.searchScope || 'all';
    state.searchScope = effScope;
    const mySeq = ++state.searchReqSeq;
    clearSearchSpinner();
    searchSpinTimer = setTimeout(function () {
      if (mySeq === state.searchReqSeq) {
        const sp = el('search-hd-spin');
        if (sp) sp.hidden = false;
      }
    }, 120);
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
    } finally {
      if (mySeq === state.searchReqSeq) clearSearchSpinner();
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
    const isArchived = c.archived !== undefined ? !!c.archived : !!(knownChat && knownChat.archived);
    const hasActiveTurn = !!(c.has_active_turn || (state.activeTurnChatIds && state.activeTurnChatIds.has(String(c.id))));
    const activeLed = hasActiveTurn
      ? '<span class="chat-active-led" title="Turn running" aria-label="Turn running"></span>'
      : '';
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
        const srcTag = searchMeta.source || (searchMeta.focusField === 'reasoning_content' ? 'THINK' : 'ANSWER');
        const srcCls = srcTag === 'THINK' ? ' src-think' : (srcTag === 'USER' ? ' src-user' : '');
        const badgeHtml = '<span class="search-src-badge' + srcCls + '">' + R.escHtml(srcTag) + '</span>';
        snippetHtml = '<div class="chat-snippet">' + badgeHtml + formatSnippetHtml(searchMeta.snippet) + '</div>';
      }
      const tags = [];
      if (searchMeta.moreHits > 0) tags.push('<span class="search-meta-tag">+' + searchMeta.moreHits + ' more</span>');
      if (searchMeta.branchCopies > 0) tags.push('<span class="search-meta-tag">+' + searchMeta.branchCopies + ' branch</span>');
      if (tags.length > 0) metaRowHtml = '<div class="search-meta-row">' + tags.join('') + '</div>';
    } else if (c.snippet) {
      snippetHtml = '<div class="chat-snippet">' + R.escHtml(c.snippet) + '</div>';
    }

    return (
      '<div class="chat-card' + (isAct ? ' active' : '') + (isArchived ? ' is-archived' : '') + (hasActiveTurn ? ' has-active-turn' : '') + (isMenuOpen ? ' menu-open' : '') + (isSelected ? ' search-selected' : '') + (isArmed ? ' is-armed-del' : '') + '" data-chat-id="' + R.escHtml(c.id) + '"' + focusAttrs + ' role="listitem">' +
        '<div class="chat-card-top">' +
          activeLed +
          pinDot +
          titlePart +
          (isArchived ? '<span class="chat-arch-tag">ARCH</span>' : '') +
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
          '<button type="button" class="cc-btn" data-action="archive" data-id="' + R.escHtml(c.id) + '">' + (isArchived ? 'UNARCHIVE' : 'ARCHIVE') + '</button>' +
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
              source: hit ? (hit.source || '') : '',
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
    if (state.streaming) detachStream();
    else state.streamGen++;
    try {
      const targetProj = (state.projectFilter && state.projectFilter !== 'all' && state.projectFilter !== 'free')
        ? state.projectFilter
        : null;
      const pickedAdapter = readAdapterSelectValue(el('new-chat-adapter-select'));
      const createPayload = {
        title: 'New Chat',
        header_effort: 'high',
        current_effort: 'high',
        temperature: state.temperature,
        max_runtime_s: 0,
        web_mode: (state.mcpStatus && state.mcpStatus.enabled === false) ? 'off' : 'auto',
        project_id: targetProj
      };
      if (pickedAdapter !== null) createPayload.lora_adapter = pickedAdapter;
      const chat = await apiJson('/api/chats', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(createPayload)
      });
      state.activeChatId = chat.id;
      state.activeChat = chat;
      state.messages = [];
      state.activeChatHasMoreBefore = false;
      state.activeChatHasMoreAfter = false;
      state.activeChatOldestSeq = 0;
      state.activeChatTotalMsgs = 0;
      state.activeChatArchivedCount = 0;
      state.activeChatArchiveStats = null;
      state.loadingOlderMessages = false;
      state.editingUserMsgId = null;
      state.versionSwitchBusy = false;
      renderHistoryLoadBar();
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
      state.approvedUrls = new Set();
      state.approvedFetchUrlsByChat.set(String(chat.id), new Set());
      state.firstDeltaMs = null;
      state.pendingAttachments = [];
      state.mountedFolders = [];
      state.compactionInfo = null;
      const cmp = el('composer-input');
      if (cmp) { cmp.value = ''; autoResizeComposer(); }
      renderPendingAttachments();
      renderMountedFolders();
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

  const CHAT_PAGE_LIMIT = 30;

  function renderHistoryLoadBar() {
    const bar = el('history-load-bar');
    const btn = el('btn-load-older');
    const banner = el('archive-decompress-banner');
    const botBar = el('history-jump-latest-bar');
    const isLoading = !!state.loadingOlderMessages;
    if (banner) {
      banner.hidden = !(state.activeChatId && isLoading);
    }
    if (bar && btn) {
      if (!state.activeChatId || !state.activeChatHasMoreBefore || isLoading) {
        bar.hidden = true;
      } else {
        bar.hidden = false;
        btn.disabled = false;
        const olderCount = Math.max(0, Number(state.activeChatOldestSeq || 1) - 1);
        const arc = state.activeChatArchiveStats;
        let compBit = '';
        if (arc && arc.exists && arc.raw_bytes > 0) {
          compBit = ' · ' + fmtBytes(arc.raw_bytes) + ' → ' + fmtBytes(arc.file_bytes) + ' (-' + arc.saved_pct + '%)';
        }
        btn.textContent = '[↑ ARCHIVE · ' + olderCount + ' older ' + (olderCount === 1 ? 'message' : 'messages') + compBit + ' · Scroll up or click]';
      }
    }
    if (botBar) {
      botBar.hidden = !(state.activeChatId && state.activeChatHasMoreAfter);
    }
  }

  async function loadOlderMessages() {
    if (!state.activeChatId || !state.activeChatHasMoreBefore || state.loadingOlderMessages) return false;
    const chatId = state.activeChatId;
    const beforeSeq = Number(state.activeChatOldestSeq || 0);
    if (beforeSeq <= 1) {
      state.activeChatHasMoreBefore = false;
      renderHistoryLoadBar();
      return false;
    }
    state.loadingOlderMessages = true;
    renderHistoryLoadBar();
    const scroller = el('chat-scroll');
    const list = el('msg-list');
    try {
      const page = await apiJson(
        '/api/chats/' + encodeURIComponent(chatId) + '/messages?before_seq=' + encodeURIComponent(String(beforeSeq)) + '&limit=' + CHAT_PAGE_LIMIT
      );
      if (chatId !== state.activeChatId) return false;
      const older = Array.isArray(page.messages) ? page.messages : [];
      state.activeChatHasMoreBefore = !!page.has_more_before;
      if (older.length > 0) {
        state.activeChatOldestSeq = Number(page.oldest_loaded_seq || older[0].seq || 1);
      } else {
        state.activeChatHasMoreBefore = false;
      }
      if (page.archive_stats) state.activeChatArchiveStats = page.archive_stats;
      if (older.length > 0 && list) {
        const prevHeight = scroller ? scroller.scrollHeight : 0;
        const prevTop = scroller ? scroller.scrollTop : 0;
        const existingIds = new Set(state.messages.map(function (m) { return m.id; }));
        const fresh = older.filter(function (m) { return !existingIds.has(m.id); });
        if (fresh.length > 0) {
          state.messages = fresh.concat(state.messages);
          const frag = document.createDocumentFragment();
          for (const m of fresh) {
            frag.appendChild(createMessageNode(m));
          }
          list.insertBefore(frag, list.firstChild);
          if (scroller) {
            scroller.scrollTop = prevTop + (scroller.scrollHeight - prevHeight);
          }
        }
      }
      return older.length > 0;
    } catch (err) {
      setStatus('Archive load failed: ' + err.message, true, 3500);
      return false;
    } finally {
      state.loadingOlderMessages = false;
      renderHistoryLoadBar();
    }
  }

  async function loadMessageWindowForJump(chatId, focusMsgId, opts) {
    if (!chatId || !focusMsgId) return;
    try {
      const beforeParam = state.activeChatOldestSeq > 0 ? ('&before_seq=' + encodeURIComponent(String(state.activeChatOldestSeq))) : '';
      const page = await apiJson(
        '/api/chats/' + encodeURIComponent(chatId) + '/messages?target_message_id=' + encodeURIComponent(focusMsgId) + beforeParam + '&limit=' + CHAT_PAGE_LIMIT
      );
      if (chatId !== state.activeChatId) return;
      const fetched = Array.isArray(page.messages) ? page.messages : [];
      if (fetched.length === 0) return;
      state.activeChatHasMoreBefore = !!page.has_more_before;
      if (page.archive_stats) state.activeChatArchiveStats = page.archive_stats;
      if (page.contiguous) {
        const existingIds = new Set(state.messages.map(function (m) { return m.id; }));
        const fresh = fetched.filter(function (m) { return !existingIds.has(m.id); });
        state.messages = fresh.concat(state.messages);
        state.activeChatOldestSeq = Number(page.oldest_loaded_seq || state.messages[0].seq || 1);
      } else {
        state.messages = fetched;
        state.activeChatOldestSeq = Number(page.oldest_loaded_seq || fetched[0].seq || 1);
        state.activeChatHasMoreAfter = !!page.has_more_after;
      }
      renderTranscriptFull();
      renderHistoryLoadBar();
      jumpToMessage(focusMsgId, opts);
    } catch (_) {}
  }

  function jumpToMessage(focusMsgId, opts) {
    if (!focusMsgId) return;
    const art = document.querySelector('article.msg-block[data-msg-id="' + String(focusMsgId).replace(/"/g, '\\"') + '"]');
    if (!art) {
      if (state.activeChatId && state.activeChatHasMoreBefore && !(opts && opts._archiveFetched)) {
        loadMessageWindowForJump(state.activeChatId, focusMsgId, Object.assign({}, opts || {}, { _archiveFetched: true }));
      }
      return;
    }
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
    if (state.streaming) detachStream();
    else state.streamGen++;
    try {
      const chat = await apiJson('/api/chats/' + encodeURIComponent(chatId) + '?limit=' + CHAT_PAGE_LIMIT);
      const prevChatId = state.activeChatId;
      state.activeChatId = chat.id;
      state.activeChat = chat;
      state.messages = Array.isArray(chat.messages) ? chat.messages : [];
      state.activeChatHasMoreBefore = !!chat.has_more_before;
      state.activeChatHasMoreAfter = false;
      state.activeChatOldestSeq = Number(chat.oldest_loaded_seq || (state.messages[0] ? state.messages[0].seq : 0));
      state.activeChatTotalMsgs = Number(chat.total_messages || state.messages.length);
      state.activeChatArchivedCount = Number(chat.archived_count || 0);
      state.activeChatArchiveStats = chat.archive_stats || null;
      state.loadingOlderMessages = false;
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
      state.streamFrozenKeys.clear();
      state.thinkOpenOverride.clear();
      state.thinkFullExpanded.clear();
      state.thinkScrollPaused.clear();
      state.toolGroupOpenOverride.clear();
      state.toolGroupShowAll.clear();
      state.toolGroupWheelScroll.clear();
      state.toolBodyScrollTop.clear();
      state.toolDetailScrollTop.clear();
      state.openToolIds.clear();
      state.approvedUrls = new Set(Array.isArray(chat.approved_urls)
        ? chat.approved_urls
        : (Array.isArray(chat.approved_fetch_urls) ? chat.approved_fetch_urls : []));
      state.approvedFetchUrlsByChat.set(String(chat.id), new Set(state.approvedUrls));
      state.firstDeltaMs = null;
      state.editingUserMsgId = null;
      state.versionSwitchBusy = false;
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
      cancelGhostFetch();
      state.ghostDismissedVal = null;
      clearGhost();
      if (state.autocompleteMode === 'hybrid' && cmp && !cmp.value) {
        scheduleGhostSuggest({ delayMs: 80, forceMode: 'next' });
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
      renderHistoryLoadBar();
      renderLiveHud();
      if (opts && opts.focusMsgId) {
        jumpToMessage(opts.focusMsgId, opts);
      } else {
        applyAutoScroll();
      }
      loadMemories();
      loadCompactionStatus(chat.id);
      loadMountedFolders(chat.id);
      syncFolderMountProgressForChat(chat.id);
      loadArtifacts(chat.id, { openIfNone: false });
      if (chat.active_turn && chat.active_turn.turn_id) {
        attachToActiveTurn(chat.id, chat.active_turn);
      }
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

  function normalizeToolPackName(value) {
    const key = String(value || '').trim().toLowerCase();
    if (key === 'python' || key === 'compute' || key === 'py') return 'compute';
    if (key === 'sql' || key === 'table') return 'table';
    if (key === 'docs' || key === 'corpus' || key === 'doc') return 'docs';
    if (key === 'web') return 'web';
    return '';
  }

  function activeToolPacks(chat) {
    const c = chat || state.activeChat || {};
    const packs = new Set();
    const raw = c.active_packs;
    const hasExplicitPacks = Array.isArray(raw) || (raw && typeof raw === 'object');
    if (hasExplicitPacks) {
      if (Array.isArray(raw)) {
        raw.forEach(function (entry) {
          const key = normalizeToolPackName(entry && typeof entry === 'object' ? (entry.name || entry.pack || entry.id) : entry);
          if (key) packs.add(key);
        });
      } else {
        Object.keys(raw).forEach(function (entry) {
          const key = normalizeToolPackName(entry);
          if (key && raw[entry]) packs.add(key);
        });
      }
    } else {
      const fallbacks = [
        ['web', c.web_tools_ever_enabled],
        ['compute', c.compute_tools_ever_enabled],
        ['table', c.table_tools_ever_enabled],
        ['docs', c.corpus_tools_ever_enabled]
      ];
      fallbacks.forEach(function (pair) { if (pair[1]) packs.add(pair[0]); });
    }
    return ['web', 'compute', 'table', 'docs'].filter(function (key) { return packs.has(key); });
  }

  function renderToolPackBadges() {
    const host = el('crt-tool-packs');
    if (!host) return;
    const chat = state.activeChat || {};
    const packs = activeToolPacks(chat);
    const labels = { web: 'WEB', compute: 'PY', table: 'SQL', docs: 'DOCS' };
    host.innerHTML = packs.map(function (key) {
      return '<span class="tool-pack-pill" data-pack="' + key + '">' + labels[key] + '</span>';
    }).join('');
    const docCount = Math.max(0, Number(chat.corpus_doc_count || 0));
    const docsBtn = el('btn-docs-badge');
    if (docsBtn) {
      const show = packs.includes('docs') || docCount > 0;
      docsBtn.hidden = !show;
      docsBtn.textContent = docCount > 0 ? 'DOCS · ' + docCount : 'DOCS';
      docsBtn.title = docCount > 0 ? ('Open corpus inspector · ' + docCount + ' documents') : 'Open corpus inspector';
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
    renderActiveAdapterChip();
    renderToolPackBadges();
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
      state.approvedFetchUrlsByChat.delete(String(chatId));
      await playFx(chatCart(chatId), 'shred');
      if (state.activeChatId === chatId) {
        state.activeChatId = null;
        state.activeChat = null;
        state.messages = [];
        state.mountedFolders = [];
        renderMountedFolders();
        state.activeChatHasMoreBefore = false;
        state.activeChatHasMoreAfter = false;
        state.activeChatOldestSeq = 0;
        state.activeChatArchiveStats = null;
        renderHistoryLoadBar();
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
      const totalChars = Number(a.full_chars || a.extracted_chars || 0);
      const chunks = Number(a.chunk_count || 0);
      const corpusTag = (!isImg && chunks > 1) ? (' · CORPUS ' + chunks + 'ch') : '';
      const sub = isImg
        ? (fmtBytes(a.size_bytes) + (a.width && a.height ? (' · ' + a.width + '×' + a.height) : ''))
        : (fmtBytes(a.size_bytes) + (totalChars ? (' · ' + fmtChars(totalChars)) : ' · meta') + corpusTag);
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

  // ---- Mounted Folders Bar (read-only local folders mounted into this chat's doc search) ----
  async function loadMountedFolders(chatId) {
    const cid = chatId || state.activeChatId;
    if (!cid) {
      state.mountedFolders = [];
      renderMountedFolders();
      return;
    }
    try {
      const data = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/folders');
      if (cid !== state.activeChatId) return;
      const rawList = Array.isArray(data) ? data
        : (Array.isArray(data.folders) ? data.folders
          : (Array.isArray(data.mounted_folders) ? data.mounted_folders : []));
      state.mountedFolders = rawList.map(function (f) {
        const path = String((f && f.path) || '');
        const filesObj = (f && f.files && typeof f.files === 'object') ? f.files : null;
        const id = String((f && f.id) || '');
        const name = String((f && f.name) || '') || (path ? (path.split(/[\\/]/).filter(Boolean).pop() || path) : '');
        const fileCount = Number((f && f.file_count) || (filesObj ? Object.keys(filesObj).length : 0) || 0);
        const estTokens = Number((f && f.est_tokens) || 0);
        const ctxMax = Number((f && f.ctx_max) || (state.engineStatus && state.engineStatus.ctx_max) || 512000);
        const preloadFull = !!(f && f.preload_full);
        const fitsContext = (f && typeof f.fits_context === 'boolean') ? f.fits_context : (estTokens <= Math.floor(ctxMax * 0.75));
        return {
          id: id,
          path: path,
          name: name,
          file_count: fileCount,
          est_tokens: estTokens,
          ctx_max: ctxMax,
          preload_full: preloadFull,
          fits_context: fitsContext
        };
      }).filter(function (f) { return !!f.path; });
    } catch (_) {
      if (cid === state.activeChatId) state.mountedFolders = [];
    }
    renderMountedFolders();
  }

  async function toggleFolderPreload(folderId, nextEnabled, triggerBtn) {
    const cid = state.activeChatId;
    if (!cid || !folderId) return;
    const actKey = 'preload-' + folderId;
    const run = async function () {
      setAsyncActivity(actKey, {
        label: nextEnabled ? 'PRELOADING & WARMING FOLDER…' : 'SWITCHING FOLDER TO SEARCH-ONLY…',
        pct: null,
        state: 'busy'
      });
      try {
        const res = await apiJson(
          '/api/chats/' + encodeURIComponent(cid) + '/folders/' + encodeURIComponent(folderId) + '/preload',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: !!nextEnabled })
          }
        );
        await loadMountedFolders(cid);
        const corpM = el('corpus-modal');
        if (corpM && !corpM.hidden) {
          try {
            const data = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/corpus');
            renderCorpusModal(data);
          } catch (_) {}
        }
        if (res && res.enabled && res.fits_context === false) {
          clearAsyncActivity(actKey, 'FOLDER TOO LARGE FOR PRELOAD', true);
          setStatus(
            'Folder too large for full preload (~' + fmtTokenPrecise(res.est_tokens) + ' / ' + fmtTokenCap(res.ctx_max) + ' tok)',
            true,
            4000
          );
        } else {
          clearAsyncActivity(actKey, res && res.enabled ? 'FOLDER PRELOADED' : 'SEARCH-ONLY ACTIVE');
          setStatus(
            res && res.enabled
              ? ('Preload ON (~' + fmtTokenPrecise(res.est_tokens) + ' / ' + fmtTokenCap(res.ctx_max) + ' tok)')
              : 'Switched to search-only mode',
            false,
            2500
          );
        }
      } catch (err) {
        clearAsyncActivity(actKey, 'PRELOAD FAILED', true);
        setStatus('Preload toggle failed: ' + err.message, true, 3500);
      }
    };
    return withPixelBusy(triggerBtn, nextEnabled ? 'PRELOADING…' : 'SWITCHING…', run);
  }

  function renderMountedFolders() {
    const bar = el('mounted-folders-bar');
    if (!bar) return;
    const folders = Array.isArray(state.mountedFolders) ? state.mountedFolders : [];
    if (folders.length === 0) {
      bar.hidden = true;
      bar.innerHTML = '';
      renderToolPackBadges();
      return;
    }
    bar.hidden = false;
    bar.innerHTML = folders.map(function (f) {
      const tokStr = '~' + fmtTokenPrecise(f.est_tokens || 0) + ' / ' + fmtTokenCap(f.ctx_max || 512000) + ' tok';
      const pCls = 'folder-preload-btn' + (f.preload_full ? ' is-on' : '') + (f.fits_context === false ? ' is-over' : '');
      const pLbl = f.preload_full ? '[PRELOAD FULL]' : '[SEARCH ONLY]';
      const pTip = f.preload_full
        ? 'Preloaded in context prefix (click to switch to search only)'
        : (f.fits_context === false ? 'Exceeds context budget — search only recommended' : 'Search only (click to preload full folder text)');
      return (
        '<span class="folder-chip" title="' + R.escHtml(f.path) + '">' +
          '<span class="folder-chip-name">📁 ' + R.escHtml(f.name) + '</span>' +
          '<span class="folder-chip-count">' + f.file_count + (f.file_count === 1 ? ' file' : ' files') + ' · ' + R.escHtml(tokStr) + '</span>' +
          (f.id
            ? '<button type="button" class="' + pCls + '" data-preload-folder="' + R.escHtml(f.id) + '" data-preload-next="' + (f.preload_full ? '0' : '1') + '" title="' + R.escHtml(pTip) + '">' + pLbl + '</button>'
            : '') +
          '<button type="button" class="folder-chip-rm" data-rm-folder="' + R.escHtml(f.path) + '" title="Unmount folder">×</button>' +
        '</span>'
      );
    }).join('');
    renderToolPackBadges();
  }

  function loadRecentFolders() {
    try {
      const raw = JSON.parse(localStorage.getItem(RECENT_FOLDERS_KEY) || '[]');
      if (!Array.isArray(raw)) return [];
      return raw.map(function (p) { return String(p || '').trim(); }).filter(Boolean).slice(0, 8);
    } catch (_) {
      return [];
    }
  }

  function saveRecentFolder(folderPath) {
    const clean = String(folderPath || '').trim();
    if (!clean) return;
    const low = clean.toLowerCase();
    const list = [clean].concat(loadRecentFolders().filter(function (p) { return p.toLowerCase() !== low; })).slice(0, 8);
    try {
      localStorage.setItem(RECENT_FOLDERS_KEY, JSON.stringify(list));
    } catch (_) {}
  }

  function renderRecentFolders() {
    const wrap = el('folder-mount-recents-wrap');
    const box = el('folder-mount-recents');
    if (!wrap || !box) return;
    const recents = loadRecentFolders();
    if (!recents.length) {
      wrap.hidden = true;
      box.innerHTML = '';
      return;
    }
    wrap.hidden = false;
    box.innerHTML = recents.map(function (p) {
      const base = p.split(/[\\/]/).filter(Boolean).pop() || p;
      return (
        '<button type="button" class="folder-recent-chip" data-recent-folder="' + R.escHtml(p) + '" title="' + R.escHtml(p) + '">' +
          '<span class="frc-name">📁 ' + R.escHtml(base) + '</span>' +
          '<span class="frc-path">' + R.escHtml(p) + '</span>' +
        '</button>'
      );
    }).join('');
  }

  function openFolderMountModal(prefillPath) {
    const cid = state.activeChatId;
    if (!cid) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    const modal = el('folder-mount-modal');
    if (!modal) return;
    const inp = el('folder-mount-path');
    const pre = el('folder-mount-preload');
    if (inp) inp.value = (typeof prefillPath === 'string') ? prefillPath : '';
    if (pre) pre.checked = false;
    renderRecentFolders();
    modal.hidden = false;
    if (inp) {
      try { inp.focus(); inp.select(); } catch (_) {}
    }
  }

  function closeFolderMountModal() {
    closePixelModal(el('folder-mount-modal'));
  }

  function stopFolderMountPolling() {
    if (state.folderMountPollTimer) {
      clearInterval(state.folderMountPollTimer);
      state.folderMountPollTimer = null;
    }
  }

  function clearFolderMountHideTimer() {
    if (state.folderMountHideTimer) {
      clearTimeout(state.folderMountHideTimer);
      state.folderMountHideTimer = null;
    }
  }

  function renderFolderMountProgress(prog) {
    const strip = el('folder-mount-progress');
    const led = el('fmp-led');
    const lbl = el('fmp-label');
    const fileEl = el('fmp-file');
    const fill = el('fmp-bar-fill');
    if (!strip || !led || !lbl || !fill) return;
    if (!prog || prog.phase === 'idle') {
      strip.hidden = true;
      strip.classList.remove('is-done', 'is-error');
      return;
    }
    const phase = String(prog.phase || 'scanning');
    const rootName = String(prog.root_name || 'folder');
    const done = Math.max(0, Number(prog.done_files || 0));
    const total = Math.max(0, Number(prog.total_files || 0));
    const pct = Math.max(0, Math.min(100, Number(prog.pct || 0)));
    const curFile = String(prog.current_file || '');
    strip.hidden = false;
    strip.classList.toggle('is-done', phase === 'done');
    strip.classList.toggle('is-error', phase === 'error');
    if (phase === 'done') {
      led.className = 'led g';
      const nFiles = total || done;
      lbl.textContent = '✓ MOUNTED ' + rootName + ' (' + nFiles + (nFiles === 1 ? ' file' : ' files') + ')';
      if (fileEl) fileEl.textContent = '';
      fill.style.width = '100%';
    } else if (phase === 'error') {
      led.className = 'led r';
      lbl.textContent = '⚠ MOUNT FAILED: ' + String(prog.error || 'Error');
      if (fileEl) fileEl.textContent = '';
      fill.style.width = pct + '%';
    } else if (phase === 'indexing' && total > 0) {
      led.className = 'led g blink';
      lbl.textContent = 'MOUNTING ' + rootName + ' · ' + done + '/' + total + ' files (' + pct + '%)';
      if (fileEl) fileEl.textContent = curFile;
      fill.style.width = pct + '%';
    } else {
      led.className = 'led a blink';
      lbl.textContent = 'MOUNTING ' + rootName + ' · scanning…';
      if (fileEl) fileEl.textContent = '';
      fill.style.width = Math.max(6, pct) + '%';
    }
  }

  async function pollFolderMountStatusOnce(cid) {
    if (!cid || cid !== state.activeChatId) return null;
    try {
      const st = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/folders/mount-status');
      if (cid !== state.activeChatId) return null;
      if (st && st.active) {
        renderFolderMountProgress(st);
      }
      return st;
    } catch (_) {
      return null;
    }
  }

  function startFolderMountPolling(cid) {
    stopFolderMountPolling();
    state.folderMountChatId = cid;
    state.folderMountPollTimer = setInterval(function () {
      if (cid !== state.activeChatId) {
        stopFolderMountPolling();
        return;
      }
      pollFolderMountStatusOnce(cid);
    }, 250);
  }

  async function syncFolderMountProgressForChat(cid) {
    stopFolderMountPolling();
    clearFolderMountHideTimer();
    const strip = el('folder-mount-progress');
    if (strip) {
      strip.hidden = true;
      strip.classList.remove('is-done', 'is-error');
    }
    if (!cid) return;
    const st = await pollFolderMountStatusOnce(cid);
    if (cid !== state.activeChatId) return;
    if (st && st.active) {
      renderFolderMountProgress(st);
      startFolderMountPolling(cid);
    }
  }

  async function mountFolderWithProgress(rawPath, opts) {
    const cid = state.activeChatId;
    if (!cid) {
      setStatus('Open a chat first.', true, 2500);
      return null;
    }
    const clean = String(rawPath || '').trim();
    if (!clean) {
      openFolderMountModal();
      return null;
    }
    const preloadFull = !!(opts && opts.preloadFull);
    const rootName = clean.replace(/^["']|["']$/g, '').split(/[\\/]/).filter(Boolean).pop() || clean;
    clearFolderMountHideTimer();
    renderFolderMountProgress({
      phase: 'scanning',
      root_name: rootName,
      done_files: 0,
      total_files: 0,
      pct: 0,
      current_file: ''
    });
    startFolderMountPolling(cid);
    try {
      const res = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/folders', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: clean })
      });
      stopFolderMountPolling();
      saveRecentFolder(clean);
      await loadMountedFolders(cid);
      const mountedList = Array.isArray(res && res.mounted_folders) ? res.mounted_folders : state.mountedFolders;
      const cleanLow = clean.replace(/^["']|["']$/g, '').toLowerCase();
      const matched = mountedList.find(function (f) {
        return String((f && f.path) || '').toLowerCase() === cleanLow;
      }) || state.mountedFolders.find(function (f) {
        return String((f && f.path) || '').toLowerCase() === cleanLow;
      });
      const shownName = (matched && matched.name) ? matched.name : rootName;
      const shownCount = (matched && typeof matched.file_count === 'number')
        ? matched.file_count
        : Number((res && res.total_files) || 0);
      if (cid === state.activeChatId) {
        renderFolderMountProgress({
          phase: 'done',
          root_name: shownName,
          done_files: shownCount,
          total_files: shownCount,
          pct: 100
        });
        clearFolderMountHideTimer();
        state.folderMountHideTimer = setTimeout(function () {
          renderFolderMountProgress(null);
        }, 3200);
      }
      if (preloadFull && matched && matched.id) {
        await toggleFolderPreload(matched.id, true);
      } else {
        setStatus(
          'Mounted ' + shownName + ' · ' + shownCount + (shownCount === 1 ? ' file' : ' files'),
          false,
          3000
        );
      }
      return res;
    } catch (err) {
      stopFolderMountPolling();
      const msg = String((err && err.message) || err || 'Mount failed');
      if (cid === state.activeChatId) {
        renderFolderMountProgress({
          phase: 'error',
          root_name: rootName,
          done_files: 0,
          total_files: 0,
          pct: 0,
          error: msg
        });
        clearFolderMountHideTimer();
        state.folderMountHideTimer = setTimeout(function () {
          renderFolderMountProgress(null);
        }, 5500);
      }
      setStatus('Folder failed: ' + msg, true, 4500);
      return null;
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    const maxAtts = Number(state.maxAttachmentsPerMsg || 64);
    let attachedCount = 0;
    let lastErr = '';
    for (const file of files) {
      if (state.pendingAttachments.length >= maxAtts) {
        setStatus('Max ' + maxAtts + ' attachments per message', true, 3500);
        break;
      }
      setStatus('Uploading ' + file.name + '…');
      setAsyncActivity('upload', { label: 'UPLOADING ' + file.name + ' · 0%', pct: 0, state: 'busy' });
      try {
        const fd = new FormData();
        fd.append('file', file, file.name);
        const res = await xhrUploadWithProgress('/api/attachments', fd, {
          onUploadProgress: function (pct) {
            setAsyncActivity('upload', {
              label: 'UPLOADING ' + file.name + ' · ' + pct + '%',
              pct: pct,
              state: 'busy'
            });
          },
          onUploadDone: function () {
            setAsyncActivity('upload', {
              label: 'INDEXING ' + file.name + '…',
              pct: null,
              state: 'busy'
            });
          }
        });
        const data = res.data || {};
        if (!res.ok) {
          throw new Error(data.error || ('HTTP ' + res.status));
        }
        state.pendingAttachments.push(data);
        attachedCount++;
        renderPendingAttachments();
        saveDraftForChat(state.activeChatId, (el('composer-input') && el('composer-input').value) || '', state.pendingAttachments);
        if (data.warning) setStatus(file.name + ': ' + data.warning, true, 5000);
        else setStatus('Attached ' + data.filename, false, 2200);
      } catch (err) {
        lastErr = err.message || 'Upload failed';
        setStatus('Attach failed (' + file.name + '): ' + lastErr, true, 4500);
      }
    }
    if (attachedCount > 0) {
      clearAsyncActivity('upload', 'ATTACHED ' + attachedCount + (attachedCount === 1 ? ' file' : ' files'));
    } else if (lastErr) {
      clearAsyncActivity('upload', 'UPLOAD FAILED: ' + lastErr, true);
    } else {
      clearAsyncActivity('upload');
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

  function openLightbox(src, title, revokeOnClose, opts) {
    const lb = el('img-lightbox');
    const lbBody = el('lightbox-body');
    const img = el('lightbox-img');
    const tt = el('lightbox-title');
    const scaleBtn = el('btn-lightbox-scale');
    const srcLink = el('lightbox-source-link');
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
    if (srcLink) {
      const sUrl = opts && typeof opts.sourceUrl === 'string' ? opts.sourceUrl.trim() : '';
      if (/^https?:\/\//i.test(sUrl)) {
        srcLink.href = sUrl;
        srcLink.hidden = false;
      } else {
        srcLink.removeAttribute('href');
        srcLink.hidden = true;
      }
    }
    const panDefault = !!(opts && opts.panMode);
    if (lbBody) {
      lbBody.classList.toggle('pan-mode', panDefault);
      lbBody.scrollLeft = 0;
      lbBody.scrollTop = 0;
    }
    if (scaleBtn) {
      scaleBtn.hidden = !panDefault;
      scaleBtn.textContent = panDefault ? 'FIT' : '1:1';
    }
    lb.hidden = false;
  }

  function closeLightbox() {
    const lb = el('img-lightbox');
    const lbBody = el('lightbox-body');
    const img = el('lightbox-img');
    const srcLink = el('lightbox-source-link');
    if (lb) lb.hidden = true;
    if (lbBody) lbBody.classList.remove('pan-mode', 'is-dragging');
    if (img) img.removeAttribute('src');
    if (srcLink) {
      srcLink.removeAttribute('href');
      srcLink.hidden = true;
    }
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
      const effUpper = msg.effort_used ? String(msg.effort_used).toUpperCase() : '';
      head.innerHTML =
        '<span class="msg-role-user">YOU</span>' +
        '<span class="msg-effort-tag js-user-effort"' + (effUpper ? '' : ' hidden') + '>' + R.escHtml(effUpper) + '</span>' +
        '<span>' + fmtTimeShort(msg.created_at) + '</span>' +
        '<div class="msg-acts">' +
          '<button type="button" class="msg-act-btn js-msg-edit" data-action="edit-last" data-msg-id="' + R.escHtml(msg.id) + '" hidden' + (state.streaming ? ' disabled' : '') + ' title="Edit last prompt &amp; re-send (keeps previous answer versions)">[EDIT]</button>' +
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
          const chCount = Number(d.full_chars || d.extracted_chars || (d.extracted_text ? d.extracted_text.length : 0));
          const chunkCnt = Number(d.chunk_count || 0);
          const isCorpus = d.render_mode === 'manifest' || chunkCnt > 1;
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'att-doc-chip';
          btn.dataset.docPreviewId = d.id;
          btn.dataset.docName = d.filename;
          btn.dataset.docChars = String(chCount);
          const corpusSuffix = isCorpus && chunkCnt > 0 ? (' · CORPUS ' + chunkCnt + 'ch') : '';
          btn.textContent = '[📄 ' + d.filename + (chCount > 0 ? (' · ' + fmtChars(chCount)) : '') + corpusSuffix + ' ▸]';
          const pre = document.createElement('pre');
          pre.className = 'att-doc-preview';
          pre.hidden = true;
          dw.appendChild(btn);
          dw.appendChild(pre);
          attWrap.appendChild(dw);
        }
        body.appendChild(attWrap);
      }
      const txtDiv = document.createElement('div');
      txtDiv.className = 'js-user-text';
      txtDiv.textContent = msg.content || '';
      txtDiv.hidden = !msg.content;
      body.appendChild(txtDiv);
      node.appendChild(head);
      node.appendChild(body);
      return node;
    }

    // Assistant message (1-Row Compact Header: MEGASLOT + effort + time + collapsed THINK/WEB chips + [FORK][COPY]):
    //   1. msg-head (inline collapsed chips + right-aligned [FORK][COPY])
    //   2. Expanded .think-row & .tool-row OUTSIDE .msg-bubble (hidden when collapsed!)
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

    const inlineChips = document.createElement('span');
    inlineChips.className = 'msg-head-inline-chips js-inline-chips';

    const thinkChipBar = document.createElement('span');
    thinkChipBar.className = 'think-chip-bar';
    thinkChipBar.hidden = true;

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

    const inlineToolChipHost = document.createElement('span');
    inlineToolChipHost.className = 'js-inline-tool-chip';
    inlineToolChipHost.hidden = true;

    inlineChips.appendChild(thinkChipBar);
    inlineChips.appendChild(inlineToolChipHost);
    head.appendChild(inlineChips);

    const ansActs = document.createElement('div');
    ansActs.className = 'msg-acts js-ans-acts';
    ansActs.hidden = true;
    ansActs.innerHTML =
      '<button type="button" class="msg-act-btn js-msg-branch" data-action="branch" data-msg-id="' + R.escHtml(msg.id) + '"' + (isAsstTmp ? ' hidden' : '') + (state.streaming ? ' disabled' : '') + ' title="Fork into a new chat including this answer">[FORK]</button>' +
      '<button type="button" class="msg-copy-btn js-asst-copy" data-copy-msg="assistant" data-msg-id="' + R.escHtml(msg.id) + '" title="Copy answer (Markdown)">[COPY]</button>';
    head.appendChild(ansActs);

    const thinkRow = document.createElement('div');
    thinkRow.className = 'think-row js-think-row';
    thinkRow.hidden = true;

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

    thinkRow.appendChild(thinkBox);

    const toolRow = document.createElement('div');
    toolRow.className = 'tool-row js-tool-row';
    toolRow.hidden = true;

    const persistInlineBar = document.createElement('div');
    persistInlineBar.className = 'persist-inline-bar js-persist-inline-bar';
    persistInlineBar.hidden = true;
    persistInlineBar.innerHTML =
      '<span class="js-persist-inline-text"></span>' +
      '<button type="button" class="persist-inline-finish" data-action="finish-persist-now" data-msg-id="' + R.escHtml(msg.id) + '">[JETZT FERTIGSTELLEN]</button>';

    const incompleteCard = document.createElement('details');
    incompleteCard.className = 'persist-incomplete-card js-persist-incomplete-card';
    incompleteCard.hidden = true;
    incompleteCard.innerHTML =
      '<summary class="js-persist-incomplete-summary"></summary>' +
      '<ul class="js-persist-open-items"></ul>' +
      '<button type="button" class="persist-open-items-btn" data-action="continue-open-items" data-msg-id="' + R.escHtml(msg.id) + '">[OFFENE PUNKTE WEITERBEARBEITEN]</button>';

    const bubble = document.createElement('div');
    bubble.className = 'msg-body msg-bubble js-msg-bubble';

    const miniToc = document.createElement('nav');
    miniToc.className = 'msg-mini-toc js-msg-mini-toc';
    miniToc.hidden = true;
    miniToc.setAttribute('aria-label', 'Response sections');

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

    bubble.appendChild(miniToc);
    bubble.appendChild(ansEl);
    bubble.appendChild(errEl);

    const waitLine = document.createElement('div');
    waitLine.className = 'stream-wait-line js-wait-line';
    waitLine.hidden = true;
    waitLine.innerHTML = '<span class="ans-waiting">Reading…</span><span class="stream-cursor"></span>';

    const photoStrip = document.createElement('div');
    photoStrip.className = 'photo-strip-wrap js-photo-strip';
    photoStrip.hidden = true;

    const bottomBar = document.createElement('div');
    bottomBar.className = 'msg-bottom-bar js-bottom-bar';
    const verBar = document.createElement('div');
    verBar.className = 'msg-ver-bar js-ver-bar';
    verBar.hidden = true;
    const footer = document.createElement('div');
    footer.className = 'msg-footer js-footer';
    bottomBar.appendChild(verBar);
    bottomBar.appendChild(footer);

    node.appendChild(head);
    node.appendChild(persistInlineBar);
    node.appendChild(thinkRow);
    node.appendChild(toolRow);
    node.appendChild(bubble);
    node.appendChild(incompleteCard);
    node.appendChild(waitLine);
    node.appendChild(photoStrip);
    node.appendChild(bottomBar);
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
    if (!!msg._streaming && !msg.content) {
      return true;
    }
    // Attention items ([ALLOW FETCH] approvals, generated download files) stay visible by default
    // after the turn ends; an explicit user collapse (override above) still wins.
    const recs = Array.isArray(msg.tool_records) ? msg.tool_records : [];
    return recs.some(function (r) {
      return !!(r && ((typeof r.requires_approval_url === 'string' && r.requires_approval_url.length > 0) ||
        (Array.isArray(r.generated_files) && r.generated_files.length > 0)));
    });
  }

  function isRecallTool(tr) {
    return !!(tr && (tr.name === 'chat_recall' || tr.name === 'memory_recall'));
  }

  function isCorpusTool(tr) {
    return !!(tr && (tr.name === 'doc_search' || tr.name === 'doc_read_range'));
  }

  function isTableTool(tr) {
    return !!(tr && tr.name === 'table_query');
  }

  function isPythonTool(tr) {
    return !!(tr && tr.name === 'run_python');
  }

  const KNOWN_TOOL_NAMES = {
    web_search: 1, web_fetch: 1,
    chat_recall: 1, memory_recall: 1,
    doc_search: 1, doc_read_range: 1,
    table_query: 1, run_python: 1
  };

  function isUnknownTool(tr) {
    return !!(tr && tr.name && !KNOWN_TOOL_NAMES[tr.name]);
  }

  function getTableArgText(tr) {
    const args = tr && tr.arguments;
    if (!args || typeof args !== 'object') return '';
    return String(args.sql || args.query || args.action || '').replace(/\s+/g, ' ').trim();
  }

  function getPythonArgText(tr) {
    const args = tr && tr.arguments;
    if (!args || typeof args !== 'object') return '';
    const code = String(args.code || args.script || args.source || '');
    const lines = code.split('\n').map(function (l) { return l.trim(); }).filter(Boolean);
    return lines.length > 0 ? lines[0] : '';
  }

  function toolKindTag(kind) {
    if (kind === 'recall') return 'RECALL';
    if (kind === 'corpus') return 'DOCS';
    if (kind === 'table') return 'SQL';
    if (kind === 'python') return 'PY';
    if (kind === 'unknown') return 'TOOL';
    if (kind === 'mixed') return 'TOOLS';
    return 'WEB';
  }

  function toolKindIcon(kind) {
    if (kind === 'recall') return '🧠';
    if (kind === 'corpus') return '📄';
    if (kind === 'table') return '📊';
    if (kind === 'python') return '🐍';
    if (kind === 'unknown') return '⚠';
    if (kind === 'mixed') return '🔧';
    return '🌐';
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

  function getCorpusArgText(tr) {
    const args = tr && tr.arguments;
    if (!args || typeof args !== 'object') return '';
    if (tr.name === 'doc_search') {
      const q = getRecallQueryText(tr);
      return q || String(args.doc_id || '').trim();
    }
    const idStr = String(args.doc_id || args.filename || '').trim();
    if (args.char_start !== undefined && args.char_start !== null) {
      return (idStr ? (idStr.slice(0, 12) + ' ') : '') + 'ch ' + args.char_start + '–' + (args.char_end || '');
    }
    const cs = Number(args.chunk_start || 0);
    const ce = args.chunk_end !== undefined && args.chunk_end !== null ? Number(args.chunk_end) : cs;
    return (idStr ? (idStr.slice(0, 12) + ' ') : '') + '#' + cs + (ce !== cs ? ('–' + ce) : '');
  }

  function classifyToolGroupKind(recs) {
    let hasRecall = false;
    let hasCorpus = false;
    let hasWeb = false;
    let hasTable = false;
    let hasPython = false;
    let hasUnknown = false;
    for (const r of recs) {
      if (isRecallTool(r)) hasRecall = true;
      else if (isCorpusTool(r)) hasCorpus = true;
      else if (isTableTool(r)) hasTable = true;
      else if (isPythonTool(r)) hasPython = true;
      else if (isUnknownTool(r)) hasUnknown = true;
      else hasWeb = true;
    }
    const kinds = (hasRecall ? 1 : 0) + (hasCorpus ? 1 : 0) + (hasWeb ? 1 : 0)
      + (hasTable ? 1 : 0) + (hasPython ? 1 : 0) + (hasUnknown ? 1 : 0);
    if (kinds > 1) return 'mixed';
    if (hasRecall) return 'recall';
    if (hasCorpus) return 'corpus';
    if (hasTable) return 'table';
    if (hasPython) return 'python';
    if (hasUnknown) return 'unknown';
    return 'web';
  }

  function formatToolSummaryLabel(recs) {
    const n = recs.length;
    const kind = classifyToolGroupKind(recs);
    const prefix = toolKindIcon(kind) + ' ' + toolKindTag(kind);
    let sumMs = 0;
    for (const r of recs) sumMs += Math.max(0, Number((r && r.duration_ms) || 0));
    const durPart = sumMs > 0 ? (' · ' + fmtDurShort(sumMs)) : '';
    if (n === 1) {
      const r = recs[0];
      if (r.ok === false) return '[' + prefix + ' · 1 call (1 err)' + durPart + ' ▸]';
      if ((r.name === 'web_search' || isRecallTool(r) || r.name === 'doc_search') && r.count > 0) {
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
    if (!hasThink) {
      if (thinkChipBar) thinkChipBar.hidden = true;
      thinkRow.hidden = true;
      return;
    }

    const isOpen = isThinkBoxOpen(msg);
    const isFullExp = state.thinkFullExpanded.has(msg.id);
    const lines = countLines(msg.reasoning_content);

    if (thinkChipBar) thinkChipBar.hidden = isOpen;
    thinkRow.hidden = !isOpen;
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
      if (state.autoScrollPaused || !state.autoScroll) {
        state.unreadStreamBlocks++;
        renderAutoScrollBtn();
      }
    }
    const stableTail = R.stabilizeStreamingTail(parts.tail);
    R.renderInto(tailBox, stableTail, { finalize: false, preserveVerified: vOpts.preserveVerified });
    appendInlineCursor(tailBox);
  }

  function finiteNumber(value) {
    if (value === null || value === undefined || value === '') return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function persistOpenItems(msg) {
    const raw = Array.isArray(msg && msg._persist_open_items)
      ? msg._persist_open_items
      : (Array.isArray(msg && msg.persist_open_items) ? msg.persist_open_items : []);
    return raw.map(function (item) {
      if (typeof item === 'string') return item;
      if (!item || typeof item !== 'object') return String(item || '');
      return String(item.text || item.content || item.description || item.title || item.item || '');
    }).filter(function (item) { return item.trim().length > 0; });
  }

  function applyPersistProgress(msg, payload) {
    if (!msg) return;
    const p = payload && typeof payload === 'object' ? payload : {};
    msg._persist_active = true;
    if (!msg._persist_started_at) msg._persist_started_at = performance.now();
    const elapsed = finiteNumber(p.elapsed_s);
    if (elapsed !== null) msg._persist_elapsed_s = elapsed;
    const think = finiteNumber(p.think_tokens);
    const answer = finiteNumber(p.answer_tokens);
    const swaps = finiteNumber(p.swap_count !== undefined ? p.swap_count : p.persist_swap_count);
    if (think !== null) msg._persist_think_tokens = think;
    if (answer !== null) msg._persist_answer_tokens = answer;
    if (swaps !== null) msg._persist_swap_count = swaps;
    if (p.incumbent_ready || msg.content) msg._persist_draft_ready = true;
  }

  function patchPersistInline(node, msg) {
    const bar = node && node.querySelector('.js-persist-inline-bar');
    if (!bar) return;
    const active = !!(msg && msg._streaming && msg._persist_active);
    bar.hidden = !active;
    if (!active) {
      const text = bar.querySelector('.js-persist-inline-text');
      if (text) text.textContent = '';
      return;
    }
    const started = finiteNumber(msg._persist_started_at) || (state.sendStartMs > 0 ? state.sendStartMs : performance.now());
    const reported = finiteNumber(msg._persist_elapsed_s);
    const elapsed = Math.max(0, reported !== null ? reported : (performance.now() - started) / 1000);
    const think = Math.max(0, finiteNumber(msg.think_tokens) || finiteNumber(msg._persist_think_tokens) || 0);
    const answer = Math.max(0, finiteNumber(msg.answer_tokens) || finiteNumber(msg._persist_answer_tokens) || 0);
    const estimated = Math.max(0, Math.round(String(msg.content || '').length / 4) + Math.round(String(msg.reasoning_content || '').length / 4));
    const tokens = think + answer > 0 ? think + answer : estimated;
    const swaps = Math.max(0, finiteNumber(msg._persist_swap_count) || finiteNumber(msg.persist_swap_count) || 0);
    const draftReady = !!msg.content || !!msg._persist_draft_ready;
    const parts = [draftReady ? 'DRAFT READY' : 'PERSIST', Math.round(elapsed) + 's'];
    if (tokens > 0) parts.push(tokens + ' tok');
    parts.push(swaps + ' swaps');
    const text = bar.querySelector('.js-persist-inline-text');
    if (text) text.textContent = parts.join(' · ');
    const finishBtn = bar.querySelector('.persist-inline-finish');
    if (finishBtn) finishBtn.disabled = !!msg._persist_finish_requested;
    syncPersistUiTimer();
  }

  function renderPersistInlineBars() {
    for (const msg of state.messages) {
      if (!msg || msg.role !== 'assistant' || !msg._persist_active) continue;
      const node = el('msg-list') && el('msg-list').querySelector(msgArticleSelector(msg.id));
      if (node) patchPersistInline(node, msg);
    }
  }

  function syncPersistUiTimer() {
    const active = state.messages.some(function (msg) {
      return msg && msg.role === 'assistant' && msg._streaming && msg._persist_active;
    });
    if (active && !state.persistUiTimer) {
      state.persistUiTimer = setInterval(renderPersistInlineBars, 250);
    } else if (!active && state.persistUiTimer) {
      clearInterval(state.persistUiTimer);
      state.persistUiTimer = null;
    }
  }

  function patchPersistIncompleteCard(node, msg) {
    const card = node && node.querySelector('.js-persist-incomplete-card');
    if (!card) return;
    const pStatus = String((msg && (msg._persist_status || msg.persist_status)) || '');
    const show = !!(msg && !msg._streaming && pStatus === 'incomplete');
    card.hidden = !show;
    if (!show) return;
    const items = persistOpenItems(msg);
    const reason = String(msg._incomplete_reason || msg.incomplete_reason || 'deadline').toUpperCase().replace(/[^A-Z0-9_ -]/g, '');
    const summary = card.querySelector('.js-persist-incomplete-summary');
    if (summary) summary.textContent = 'INCOMPLETE (' + reason + ') · ' + items.length + ' OFFENE PUNKTE';
    const list = card.querySelector('.js-persist-open-items');
    if (list) {
      list.innerHTML = '';
      items.forEach(function (item) {
        const li = document.createElement('li');
        li.textContent = item;
        list.appendChild(li);
      });
    }
    const btn = card.querySelector('.persist-open-items-btn');
    if (btn) {
      btn.hidden = items.length === 0;
      btn.dataset.msgId = msg.id;
    }
  }

  function continuePersistOpenItems(msg) {
    if (!msg || state.streaming) return;
    const items = persistOpenItems(msg);
    if (items.length === 0) return;
    const ta = el('composer-input');
    if (!ta) return;
    ta.value = 'Bitte arbeite die offenen Punkte aus der vorherigen PERSIST-Antwort weiter:\n\n' +
      items.map(function (item, idx) { return (idx + 1) + '. ' + item; }).join('\n');
    autoResizeComposer();
    sendMessage();
  }

  function cacheHitPercent(msg) {
    const prompt = finiteNumber(msg && msg.prompt_tokens);
    if (!prompt || prompt <= 0) return null;
    let pct = finiteNumber(msg && msg._cache_hit_pct);
    if (pct === null) pct = finiteNumber(msg && msg.cache_hit_pct);
    if (pct === null) {
      const usage = msg && msg.usage && typeof msg.usage === 'object' ? msg.usage : {};
      const details = usage.prompt_tokens_details && typeof usage.prompt_tokens_details === 'object' ? usage.prompt_tokens_details : {};
      const cached = finiteNumber(msg && msg.cached_tokens);
      const usageCached = finiteNumber(details.cached_tokens) !== null ? finiteNumber(details.cached_tokens) : finiteNumber(usage.cached_tokens);
      const reused = cached !== null ? cached : usageCached;
      if (reused !== null) pct = (reused / prompt) * 100;
    }
    if (pct === null) return null;
    return Math.max(0, Math.min(100, pct));
  }

  function cacheHitBadgeHtml(msg) {
    const pct = cacheHitPercent(msg);
    if (pct === null) return '';
    const tone = pct >= 70 ? 'ok' : (pct > 0 ? 'mid' : 'cold');
    const label = pct === 0 ? 'COLD' : Math.round(pct) + '% CACHE';
    return '<span class="cache-hit-badge ' + tone + '" title="Cached prompt tokens: ' + R.escHtml(String(msg.cached_tokens || 0)) + ' / ' + R.escHtml(String(msg.prompt_tokens || 0)) + '">' + label + '</span>';
  }

  function applyDonePersistAndCache(msg, payload) {
    if (!msg || !payload) return;
    const p = payload;
    msg._persist_active = false;
    msg._persist_status = String(p.persist_status || msg.persist_status || '');
    msg._incomplete_reason = String(p.incomplete_reason || msg.incomplete_reason || '');
    msg._persist_open_items = Array.isArray(p.persist_open_items)
      ? p.persist_open_items.slice()
      : (Array.isArray(msg.persist_open_items) ? msg.persist_open_items.slice() : []);
    const swaps = finiteNumber(p.persist_swap_count !== undefined ? p.persist_swap_count : p.swap_count);
    if (swaps !== null) msg._persist_swap_count = swaps;
    const pct = finiteNumber(p.cache_hit_pct !== undefined ? p.cache_hit_pct : p.cacheHitPct);
    if (pct !== null) msg._cache_hit_pct = pct;
    const usage = p.usage && typeof p.usage === 'object' ? p.usage : {};
    const details = usage.prompt_tokens_details && typeof usage.prompt_tokens_details === 'object' ? usage.prompt_tokens_details : {};
    const prompt = finiteNumber(usage.prompt_tokens);
    const cached = finiteNumber(details.cached_tokens) !== null ? finiteNumber(details.cached_tokens) : finiteNumber(usage.cached_tokens);
    if (prompt !== null && (!msg.prompt_tokens || msg.prompt_tokens <= 0)) msg.prompt_tokens = prompt;
    if (cached !== null && (!msg.cached_tokens || msg.cached_tokens <= 0)) msg.cached_tokens = cached;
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
        const rawErr = String(msg._error || '');
        const isStoppedMsg = /^Stopped\b/i.test(rawErr);
        if (isStoppedMsg) {
          errEl.classList.remove('is-engine-err');
          errEl.textContent = rawErr;
        } else {
          errEl.classList.add('is-engine-err');
          const detail = rawErr.replace(/^Engine error:\s*/i, '');
          errEl.textContent = '⚠ ENGINE ERROR: ' + detail;
        }
        const b = errEl.closest('.js-msg-bubble');
        if (b) b.hidden = false;
        const aBar = node.querySelector('.js-ans-acts');
        if (aBar) aBar.hidden = false;
      } else {
        errEl.hidden = true;
        errEl.classList.remove('is-engine-err');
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
        const tLbl = tKind === 'web' ? 'web' : (tKind === 'recall' ? 'recall' : (tKind === 'corpus' ? 'docs' : (tKind === 'table' ? 'sql' : (tKind === 'python' ? 'py' : (tKind === 'unknown' ? 'tool' : 'tools')))));
        parts.push('<span>' + fmtDurShort(toolMs) + ' ' + tLbl + '</span>');
      }
      const cacheBadge = cacheHitBadgeHtml(msg);
      if (cacheBadge) parts.push(cacheBadge);
      const mcCount = Number(msg._memcards_injected || 0);
      if (mcCount > 0) {
        parts.push('<span class="footer-pill memcards" title="Gated MemCards injected (<=140 tok/card)">MEMCARDS: ' + mcCount + '</span>');
      }
      const pt = msg._persist_timings || {};
      if (pt.loop_active || pt.loop_shape || Number(pt.loop_depth || 0) > 0) {
        const lShape = pt.loop_shape ? String(pt.loop_shape) : ('d' + Number(pt.loop_depth || 1).toFixed(1));
        const lHalt = typeof pt.loop_halt_pct === 'number' ? (' · ' + Math.round(pt.loop_halt_pct) + '% HALT') : '';
        parts.push('<span class="footer-pill looper" title="V4-Nested-Exact Looper telemetry">LOOP ' + R.escHtml(lShape + lHalt) + '</span>');
      }
      if (Number(pt.rag_100m_hits || 0) > 0) {
        parts.push('<span class="footer-pill rag100m" title="100M Memory Algebra / RAG recall hits">100M RAG: ' + Number(pt.rag_100m_hits) + '</span>');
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
    patchVersionBar(node, msg);
    // Wave 3 (#8): Compact Mini-TOC ONLY for long finalized answers (>=3 headings and >=2400 chars).
    const miniToc = node.querySelector('.js-msg-mini-toc');
    if (miniToc) {
      const ctLen = String((msg && msg.content) || '').length;
      const ansHost = node.querySelector('.js-ans');
      const hs = (!msg._streaming && ctLen >= 2400 && ansHost)
        ? Array.prototype.slice.call(ansHost.querySelectorAll('h1, h2, h3'))
        : [];
      if (hs.length >= 3) {
        const key = msg.id + ':' + hs.length + ':' + ctLen;
        if (miniToc.dataset.tocKey !== key) {
          miniToc.dataset.tocKey = key;
          const links = hs.slice(0, 8).map(function (h, i) {
            if (!h.id) h.id = 'sec-' + String(msg.id).replace(/[^A-Za-z0-9_-]/g, '') + '-' + i;
            const txt = String(h.textContent || '').trim();
            return '<a href="#' + R.escHtml(h.id) + '" title="' + R.escHtml(txt) + '">' + R.escHtml(txt) + '</a>';
          });
          miniToc.innerHTML = '<span class="msg-mini-toc-lbl">INHALT:</span>' + links.join('');
        }
        miniToc.hidden = false;
      } else {
        miniToc.hidden = true;
      }
    }
  }

  function getLastPersistedUserMsg() {
    if (state.activeChatHasMoreAfter) return null;
    for (let i = state.messages.length - 1; i >= 0; i--) {
      const m = state.messages[i];
      if (m && m.role === 'user' && m.id && !String(m.id).startsWith('tmp-')) {
        return m;
      }
    }
    return null;
  }

  function patchUserNode(node, msg) {
    if (!node || !msg) return;
    const effEl = node.querySelector('.js-user-effort');
    if (effEl) {
      const eff = String(msg.effort_used || '').toUpperCase();
      effEl.textContent = eff;
      effEl.hidden = !eff;
    }
    const txtEl = node.querySelector('.js-user-text');
    if (txtEl) {
      txtEl.textContent = msg.content || '';
      if (state.editingUserMsgId !== msg.id) {
        txtEl.hidden = !msg.content;
      }
    }
  }

  function versionInfoForMessage(msg) {
    const vm = msg && msg.version_meta && typeof msg.version_meta === 'object' ? msg.version_meta : {};
    let uid = String(vm.user_message_id || msg.user_message_id || msg.parent_id || '');
    if (!uid && msg) {
      const idx = state.messages.findIndex(function (m) { return m && m.id === msg.id; });
      for (let i = idx - 1; i >= 0; i--) {
        if (state.messages[i] && state.messages[i].role === 'user') {
          uid = String(state.messages[i].id || '');
          break;
        }
      }
    }
    return {
      count: Number(vm.version_count || (msg && msg.version_count) || 0),
      active: Number(vm.active_version || (msg && msg.active_version) || 1),
      uid: uid
    };
  }

  function versionCompareButtonHtml(uid, msg) {
    return '<button type="button" class="msg-ver-btn js-version-compare" data-action="compare-versions" data-user-msg-id="' + R.escHtml(uid) + '" data-msg-id="' + R.escHtml(msg.id) + '" title="Compare answer versions">[COMPARE]</button>';
  }

  function patchVersionBar(node, msg, forcedLastUserId) {
    if (!node || !msg) return;
    const verBar = node.querySelector('.js-ver-bar');
    const bottomBar = node.querySelector('.js-bottom-bar');
    const footer = node.querySelector('.js-footer');
    if (!verBar) return;
    const info = versionInfoForMessage(msg);
    const count = info.count;
    const active = info.active;
    const uid = info.uid;
    if (count <= 1 || !uid) {
      verBar.hidden = true;
      verBar.innerHTML = '';
      if (bottomBar) bottomBar.hidden = !footer || footer.hidden;
      return;
    }
    const lastUserId = forcedLastUserId !== undefined
      ? forcedLastUserId
      : (function () { const lu = getLastPersistedUserMsg(); return lu ? lu.id : ''; })();
    const isLastTurn = !!lastUserId && uid === lastUserId;
    const compareBtn = versionCompareButtonHtml(uid, msg);
    verBar.hidden = false;
    verBar.dataset.userMsgId = uid;
    if (isLastTurn) {
      const busy = !!state.streaming || !!state.versionSwitchBusy;
      const prevDis = (active <= 1 || busy) ? ' disabled' : '';
      const nextDis = (active >= count || busy) ? ' disabled' : '';
      const effHint = msg.effort_used ? (' · ' + String(msg.effort_used).toUpperCase()) : '';
      verBar.innerHTML =
        '<button type="button" class="msg-ver-btn js-ver-prev" data-ver-nav="-1" data-user-msg-id="' + R.escHtml(uid) + '"' + prevDis + ' aria-label="Previous version" title="Previous answer version (◄)">◄</button>' +
        '<span class="msg-ver-lbl" title="Answer version ' + active + ' of ' + count + effHint + ' (use ◄ ► to compare)">' + active + ' / ' + count + '</span>' +
        '<button type="button" class="msg-ver-btn js-ver-next" data-ver-nav="1" data-user-msg-id="' + R.escHtml(uid) + '"' + nextDis + ' aria-label="Next version" title="Next answer version (►)">►</button>' +
        compareBtn;
    } else {
      verBar.innerHTML =
        '<span class="msg-ver-locked" title="Version ' + active + ' of ' + count + ' locked in history (rewind later turns to switch)">v' + active + '/' + count + '</span>' + compareBtn;
    }
    if (bottomBar) bottomBar.hidden = false;
  }

  function syncLastUserEditButton() {
    const list = el('msg-list');
    if (!list) return;
    const lastU = getLastPersistedUserMsg();
    const lastUserId = lastU ? lastU.id : '';
    list.querySelectorAll('button.js-msg-edit').forEach(function (b) {
      const isLast = !!lastUserId && b.dataset.msgId === lastUserId;
      b.hidden = !isLast;
      b.disabled = !!state.streaming;
      b.classList.toggle('is-editing', isLast && state.editingUserMsgId === lastUserId);
    });
    for (const m of state.messages) {
      if (m && m.role === 'assistant' && m.version_meta && Number(m.version_meta.version_count || 0) > 1) {
        const art = list.querySelector('article[data-msg-id="' + String(m.id).replace(/"/g, '\\"') + '"]');
        if (art) patchVersionBar(art, m, lastUserId);
      }
    }
  }

  function cancelLastUserEdit(silent) {
    const prevId = state.editingUserMsgId;
    state.editingUserMsgId = null;
    const list = el('msg-list');
    if (list) {
      list.querySelectorAll('.msg-edit-box').forEach(function (box) { box.remove(); });
      if (prevId) {
        const art = list.querySelector('article[data-msg-id="' + String(prevId).replace(/"/g, '\\"') + '"]');
        const msg = state.messages.find(function (m) { return m.id === prevId; });
        if (art) {
          const txtEl = art.querySelector('.js-user-text');
          if (txtEl) txtEl.hidden = !(msg && msg.content);
        }
      }
    }
    syncLastUserEditButton();
    if (!silent) {
      const cmp = el('composer-input');
      if (cmp) cmp.focus();
    }
  }

  function openLastUserEdit(msgId) {
    if (state.streaming || !state.activeChatId) return;
    const lastU = getLastPersistedUserMsg();
    if (!lastU || (msgId && lastU.id !== msgId)) return;
    const targetId = lastU.id;
    const list = el('msg-list');
    if (!list) return;
    const art = list.querySelector('article[data-msg-id="' + String(targetId).replace(/"/g, '\\"') + '"]');
    if (!art) return;
    if (state.editingUserMsgId === targetId) {
      const existingTa = art.querySelector('.msg-edit-textarea');
      if (existingTa) existingTa.focus();
      return;
    }
    cancelLastUserEdit(true);
    disarmRewind();
    state.editingUserMsgId = targetId;
    const curEff = String(lastU.effort_used || state.selectedEffort || 'high').toLowerCase();
    state.editSelectedEffort = ['none', 'low', 'high', 'max', 'persist'].includes(curEff) ? curEff : 'high';

    const body = art.querySelector('.msg-body.user-body');
    if (!body) return;
    const txtEl = body.querySelector('.js-user-text');
    if (txtEl) txtEl.hidden = true;

    const effLevels = [
      { id: 'none', lbl: 'NONE' },
      { id: 'low', lbl: 'LOW' },
      { id: 'high', lbl: 'HIGH' },
      { id: 'max', lbl: 'MAX' },
      { id: 'persist', lbl: 'PERSIST' }
    ];
    const effBtnsHtml = effLevels.map(function (lv) {
      const act = lv.id === state.editSelectedEffort ? ' active' : '';
      return '<button type="button" class="msg-edit-eff-btn' + act + '" data-edit-effort="' + lv.id + '">' + lv.lbl + '</button>';
    }).join('');

    const box = document.createElement('div');
    box.className = 'msg-edit-box';
    box.dataset.msgId = targetId;
    box.innerHTML =
      '<textarea class="msg-edit-textarea" rows="3" spellcheck="false" aria-label="Edit last prompt"></textarea>' +
      '<div class="msg-edit-bar">' +
        '<div class="msg-edit-effort-wrap">' +
          '<span class="msg-edit-eff-lbl">EFFORT</span>' +
          '<div class="msg-edit-effort-seg" role="group" aria-label="Reasoning effort for new version">' + effBtnsHtml + '</div>' +
        '</div>' +
        '<div class="msg-edit-actions">' +
          '<button type="button" class="msg-edit-btn cancel" data-action="cancel-edit" data-msg-id="' + R.escHtml(targetId) + '">CANCEL</button>' +
          '<button type="button" class="msg-edit-btn send" data-action="submit-edit" data-msg-id="' + R.escHtml(targetId) + '">SEND NEW VERSION ▸</button>' +
        '</div>' +
      '</div>';
    body.appendChild(box);
    const ta = box.querySelector('.msg-edit-textarea');
    if (ta) {
      ta.value = lastU.content || '';
      const resizeEditTa = function () {
        ta.style.height = 'auto';
        ta.style.height = Math.min(260, Math.max(64, ta.scrollHeight)) + 'px';
      };
      ta.addEventListener('input', resizeEditTa);
      resizeEditTa();
      ta.focus();
      ta.setSelectionRange(ta.value.length, ta.value.length);
    }
    syncLastUserEditButton();
  }

  function submitLastUserEdit(msgId) {
    if (state.streaming || !state.activeChatId) return;
    const targetId = msgId || state.editingUserMsgId;
    const lastU = getLastPersistedUserMsg();
    if (!lastU || lastU.id !== targetId) {
      cancelLastUserEdit(true);
      return;
    }
    const list = el('msg-list');
    const art = list ? list.querySelector('article[data-msg-id="' + String(targetId).replace(/"/g, '\\"') + '"]') : null;
    const ta = art ? art.querySelector('.msg-edit-textarea') : null;
    const newContent = ta ? ta.value.trim() : '';
    const hasAtts = Array.isArray(lastU.attachments) && lastU.attachments.length > 0;
    if (!newContent && !hasAtts) {
      setStatus('Prompt cannot be empty', true, 2500);
      if (ta) ta.focus();
      return;
    }
    const newEffort = state.editSelectedEffort || state.selectedEffort || 'high';
    state.selectedEffort = newEffort;
    renderEffortControls();
    sendEditedLastMessage(targetId, newContent, newEffort);
  }

  function closeVersionCompareModal() {
    const modal = el('version-compare-modal');
    if (modal) modal.hidden = true;
    state.versionCompareState = null;
  }

  function versionEntryContent(entry) {
    if (typeof entry === 'string') return entry;
    if (!entry || typeof entry !== 'object') return '';
    const candidates = [
      entry.assistant_content,
      entry.answer,
      entry.content,
      entry.assistant_message && entry.assistant_message.content,
      entry.message && entry.message.content
    ];
    for (const value of candidates) {
      if (typeof value === 'string') return value;
    }
    return '';
  }

  function normalizeVersionEntries(data, currentMsg) {
    const raw = Array.isArray(data)
      ? data
      : (data && Array.isArray(data.versions) ? data.versions : []);
    const declaredCount = Number((data && data.version_count) || (currentMsg && currentMsg.version_count) || raw.length || 0);
    const entries = raw.map(function (entry, idx) {
      const num = Number(entry && typeof entry === 'object' ? (entry.version_num || entry.version || idx + 1) : idx + 1) || idx + 1;
      return { version_num: num, content: versionEntryContent(entry), raw: entry };
    });
    if (entries.length === 0 && declaredCount > 1) {
      for (let n = 1; n <= declaredCount; n++) entries.push({ version_num: n, content: '', raw: null });
    }
    const active = Number((currentMsg && currentMsg.version_meta && currentMsg.version_meta.active_version) || (currentMsg && currentMsg.active_version) || 0);
    if (currentMsg && typeof currentMsg.content === 'string') {
      let matched = false;
      entries.forEach(function (entry) {
        if (entry.version_num === active && !entry.content) {
          entry.content = currentMsg.content;
          matched = true;
        }
      });
      if (!matched && active > 0 && entries.length === 1) entries[0].content = currentMsg.content;
    }
    return entries.sort(function (a, b) { return a.version_num - b.version_num; });
  }

  function versionWordCount(text) {
    const matches = String(text || '').trim().match(/\S+/g);
    return matches ? matches.length : 0;
  }

  function formatVersionMetaBadge(raw) {
    if (!raw || typeof raw !== 'object') return '';
    const bits = [];
    if (raw.assistant_effort) bits.push(String(raw.assistant_effort).toUpperCase());
    if (raw.assistant_temperature !== null && raw.assistant_temperature !== undefined) {
      bits.push('T' + Number(raw.assistant_temperature).toFixed(1));
    }
    if (raw.assistant_lora_adapter !== null && raw.assistant_lora_adapter !== undefined) {
      bits.push(raw.assistant_lora_adapter === '' ? 'BASE' : String(raw.assistant_lora_adapter));
    }
    if (Number(raw.decode_tps) > 0) bits.push(Number(raw.decode_tps).toFixed(1) + ' t/s');
    const pt = Number(raw.prompt_tokens || 0);
    const ct = Number(raw.cached_tokens || 0);
    if (pt > 0) bits.push('HIT ' + Math.round((100 * ct) / pt) + '%');
    return bits.join(' · ');
  }

  function renderVersionCompareContents() {
    const compare = state.versionCompareState;
    if (!compare) return;
    const a = compare.versions.find(function (v) { return v.version_num === compare.a; }) || compare.versions[0];
    const b = compare.versions.find(function (v) { return v.version_num === compare.b; }) || compare.versions[1] || compare.versions[0];
    const aContent = a ? a.content : '';
    const bContent = b ? b.content : '';
    const labelA = el('version-compare-label-a');
    const labelB = el('version-compare-label-b');
    if (labelA) {
      const aMeta = a && a.raw ? formatVersionMetaBadge(a.raw) : '';
      labelA.textContent = 'Version A' + (a ? ' · v' + a.version_num : '') + (aMeta ? ' · ' + aMeta : '');
    }
    if (labelB) {
      const bMeta = b && b.raw ? formatVersionMetaBadge(b.raw) : '';
      labelB.textContent = 'Version B' + (b ? ' · v' + b.version_num : '') + (bMeta ? ' · ' + bMeta : '');
    }
    [['version-compare-content-a', aContent, a && a.raw], ['version-compare-content-b', bContent, b && b.raw]].forEach(function (pair) {
      const host = el(pair[0]);
      if (!host) return;
      const bodyHtml = (R && typeof R.renderMarkdown === 'function')
        ? R.renderMarkdown(pair[1] || '(empty version)', { finalize: true })
        : R.escHtml(pair[1] || '(empty version)');
      const reason = pair[2] && typeof pair[2].assistant_reasoning === 'string' ? pair[2].assistant_reasoning.trim() : '';
      const reasonHtml = reason
        ? '<details class="ver-reason-box"><summary>REASONING (' + reason.length + ' chars)</summary><pre class="ver-reason-pre">' + R.escHtml(reason) + '</pre></details>'
        : '';
      host.innerHTML = reasonHtml + bodyHtml;
      if (R && typeof R.hydrateKatex === 'function') R.hydrateKatex(host);
      if (R && typeof R.finalizeContainer === 'function') R.finalizeContainer(host);
    });
    const delta = el('version-compare-delta');
    if (delta) {
      const charDelta = bContent.length - aContent.length;
      const wordDelta = versionWordCount(bContent) - versionWordCount(aContent);
      const signed = function (n) { return (n > 0 ? '+' : '') + n; };
      delta.textContent = 'Δ ' + signed(charDelta) + ' Zeichen · ' + signed(wordDelta) + ' Wörter';
    }
    // Wave 3 (#7): Tag matching blocks with data-sync-id and bind block-anchored sync scrolling!
    const hostA = el('version-compare-content-a');
    const hostB = el('version-compare-content-b');
    if (hostA && hostB) {
      [hostA, hostB].forEach(function (h) {
        const blks = h.querySelectorAll('h1,h2,h3,h4,p,pre,table,ul,ol');
        blks.forEach(function (b, i) { b.setAttribute('data-sync-id', 'blk_' + i); });
      });
      if (!hostA.dataset.syncBound) {
        hostA.dataset.syncBound = '1';
        let syncLock = null;
        function _syncPanes(src, dst, who) {
          if (syncLock && syncLock !== who) return;
          syncLock = who;
          const sA = Array.prototype.slice.call(src.querySelectorAll('[data-sync-id]')).map(function (e) {
            return { id: e.getAttribute('data-sync-id'), top: e.offsetTop };
          });
          const dMap = new Map();
          dst.querySelectorAll('[data-sync-id]').forEach(function (e) { dMap.set(e.getAttribute('data-sync-id'), e.offsetTop); });
          const y = src.scrollTop + 20;
          let pS = 0, pD = 0, nS = src.scrollHeight, nD = dst.scrollHeight;
          for (let i = 0; i < sA.length; i++) {
            const dTop = dMap.get(sA[i].id);
            if (dTop === undefined) continue;
            if (sA[i].top <= y) { pS = sA[i].top; pD = dTop; }
            else { nS = sA[i].top; nD = dTop; break; }
          }
          const ratio = (y - pS) / Math.max(1, nS - pS);
          dst.scrollTop = Math.max(0, pD + ratio * (nD - pD) - 20);
          setTimeout(function () { if (syncLock === who) syncLock = null; }, 45);
        }
        hostA.addEventListener('scroll', function () { _syncPanes(hostA, hostB, 'A'); }, { passive: true });
        hostB.addEventListener('scroll', function () { _syncPanes(hostB, hostA, 'B'); }, { passive: true });
      }
    }
  }

  function buildVersionCompareControls() {
    const compare = state.versionCompareState;
    const host = el('version-compare-controls');
    if (!compare || !host) return;
    if (compare.versions.length > 2) {
      const options = compare.versions.map(function (v) {
        return '<option value="' + v.version_num + '">v' + v.version_num + '</option>';
      }).join('');
      host.innerHTML =
        '<label>Version A <select id="version-compare-a">' + options + '</select></label>' +
        '<label>Version B <select id="version-compare-b">' + options + '</select></label>';
      const selectA = el('version-compare-a');
      const selectB = el('version-compare-b');
      if (selectA) {
        selectA.value = String(compare.a);
        selectA.addEventListener('change', function () { compare.a = Number(selectA.value); renderVersionCompareContents(); });
      }
      if (selectB) {
        selectB.value = String(compare.b);
        selectB.addEventListener('change', function () { compare.b = Number(selectB.value); renderVersionCompareContents(); });
      }
    } else {
      host.innerHTML =
        '<span>Version A · v' + (compare.versions[0] ? compare.versions[0].version_num : '—') + '</span>' +
        '<span>Version B · v' + (compare.versions[1] ? compare.versions[1].version_num : '—') + '</span>';
      compare.a = compare.versions[0] ? compare.versions[0].version_num : 1;
      compare.b = compare.versions[1] ? compare.versions[1].version_num : 2;
    }
  }

  async function openVersionCompare(userMsgId, assistantMsgId) {
    const cid = state.activeChatId;
    if (!cid || !userMsgId) return;
    const modal = el('version-compare-modal');
    if (!modal) return;
    const currentMsg = state.messages.find(function (m) { return m && m.id === assistantMsgId; }) || null;
    modal.hidden = false;
    const controls = el('version-compare-controls');
    if (controls) controls.textContent = 'Loading versions…';
    const delta = el('version-compare-delta');
    if (delta) delta.textContent = '';
    try {
      const data = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/messages/' + encodeURIComponent(userMsgId) + '/versions');
      if (state.activeChatId !== cid) return;
      const versions = normalizeVersionEntries(data, currentMsg);
      if (versions.length < 2) {
        if (controls) controls.textContent = 'Only one version is available.';
        return;
      }
      state.versionCompareState = {
        chatId: cid,
        userMsgId: String(userMsgId),
        versions: versions,
        a: versions[0].version_num,
        b: versions[1].version_num
      };
      buildVersionCompareControls();
      renderVersionCompareContents();
    } catch (err) {
      if (controls) controls.textContent = 'Version comparison failed: ' + (err && err.message ? err.message : err);
      if (delta) delta.textContent = '';
    }
  }

  async function selectTurnVersion(userMsgId, opts) {
    if (state.streaming || state.versionSwitchBusy || !state.activeChatId || !userMsgId) return;
    const lastU = getLastPersistedUserMsg();
    if (!lastU || lastU.id !== userMsgId) return;
    if (state.editingUserMsgId === userMsgId) cancelLastUserEdit(true);

    const cid = state.activeChatId;
    state.versionSwitchBusy = true;
    syncLastUserEditButton();
    try {
      const reqBody = {};
      if (opts && opts.version_num !== undefined) reqBody.version_num = Number(opts.version_num);
      else if (opts && opts.delta !== undefined) reqBody.delta = Number(opts.delta);
      const res = await apiJson(
        '/api/chats/' + encodeURIComponent(cid) + '/messages/' + encodeURIComponent(userMsgId) + '/versions/select',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(reqBody)
        }
      );
      if (cid !== state.activeChatId) return;
      const list = el('msg-list');
      if (res && res.user_message) {
        const uIdx = state.messages.findIndex(function (m) { return m.id === userMsgId; });
        if (uIdx >= 0) {
          Object.assign(state.messages[uIdx], res.user_message);
          const uNode = list ? list.querySelector('article[data-msg-id="' + String(userMsgId).replace(/"/g, '\\"') + '"]') : null;
          if (uNode) patchUserNode(uNode, state.messages[uIdx]);
        }
        if (res.user_message.effort_used) {
          state.selectedEffort = String(res.user_message.effort_used).toLowerCase();
          state.lastEffortRef = state.selectedEffort;
          renderEffortControls();
        }
      }
      if (res && res.assistant_message) {
        const aId = res.assistant_message.id;
        const aIdx = state.messages.findIndex(function (m) { return m.id === aId; });
        if (aIdx >= 0) {
          const target = state.messages[aIdx];
          target._error = '';
          target._streaming = false;
          target._thinkingActive = false;
          target.reasoning_content = '';
          target.tool_records = [];
          Object.assign(target, res.assistant_message);
          state.streamFrozenKeys.delete(aId);
          state.thinkOpenOverride.delete(aId);
          state.thinkFullExpanded.delete(aId);
          state.thinkScrollPaused.delete(aId);
          state.toolGroupOpenOverride.delete(aId);
          state.toolGroupShowAll.delete(aId);
          state.toolGroupWheelScroll.delete(aId);
          state.toolBodyScrollTop.delete(aId);
          const aNode = list ? list.querySelector('article[data-msg-id="' + String(aId).replace(/"/g, '\\"') + '"]') : null;
          if (aNode) {
            const fBox = aNode.querySelector('.js-frozen-blocks');
            const tBox = aNode.querySelector('.js-tail-block');
            if (fBox) fBox.innerHTML = '';
            if (tBox) tBox.innerHTML = '';
            patchAssistantNode(aNode, target);
            playFx(aNode.querySelector('.js-ver-bar'), 'stamp');
          }
        }
      }
      if (res && res.version_meta) {
        setStatus('Version ' + res.version_meta.active_version + ' / ' + res.version_meta.version_count, false, 1800);
      }
    } catch (err) {
      setStatus('Version switch failed: ' + err.message, true, 3000);
    } finally {
      state.versionSwitchBusy = false;
      syncLastUserEditButton();
    }
  }

  function syncWebModeSelect() {
    const sel = el('web-mode-select');
    if (sel) sel.value = state.webMode || 'off';
  }

  function renderAutoImgBtn() {
    const b = el('btn-auto-img-toggle');
    if (!b) return;
    b.textContent = state.autoImg ? 'ON' : 'OFF';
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
      const resp = await fetch('/api/image-proxy', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: url, clicked: !!userClicked })
      });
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
        tbtn.dataset.lightboxSource = url;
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

  const _VISUAL_RELEVANCE_RE = /\b(foto|fotos|bild|bilder|photo|photos|image|images|picture|pictures|aussehen|wie\s+sieht|zeig\s+mir|gebäude|sehenswürdigkeit|stadt|gemeinde|ort|bürgermeister|person|portrait|tier|auto|fahrzeug|produkt|hardware|gpu|karte|wappen|flagge|architektur|design|monument|museum|berg|insel|pflanze|blume|gericht|rezept)\b/i;
  const _GENERIC_THUMB_RE = /(?:logo|favicon|sprite|avatar|placeholder|default[-_]?share|brand[-_]?mark|icon[-_]?\d+)/i;

  function isPhotoStripRelevantForMessage(msg) {
    if (!msg) return false;
    const ansTxt = String(msg.content || '');
    // Always allow if assistant explicitly referenced a registered chat image.
    if (/\/api\/img\//i.test(ansTxt)) return true;
    // Find the paired preceding user prompt to judge whether visuals add value.
    let userTxt = '';
    const idx = state.messages.findIndex(function (m) { return m && m.id === msg.id; });
    if (idx > 0) {
      for (let i = idx - 1; i >= 0; i--) {
        if (state.messages[i] && state.messages[i].role === 'user') {
          userTxt = String(state.messages[i].content || '');
          break;
        }
      }
    }
    return _VISUAL_RELEVANCE_RE.test(userTxt) || _VISUAL_RELEVANCE_RE.test(ansTxt);
  }

  function collectGroundedSearchPhotos(msg) {
    const recs = Array.isArray(msg && msg.tool_records) ? msg.tool_records : [];
    if (!recs.length || !state.activeChatId) return [];
    if (!isPhotoStripRelevantForMessage(msg)) return [];
    const ansTxt = String((msg && msg.content) || '');
    const seen = new Set();
    const out = [];
    for (const tr of recs) {
      if (!tr || !Array.isArray(tr.images)) continue;
      for (const im of tr.images) {
        if (!im || typeof im !== 'object') continue;
        // Auto photo strip shows strictly server-registered search thumbnails (not attacker-controlled page images).
        if (im.kind && im.kind !== 'search_thumbnail') continue;
        const num = Number(im.img_num || 0);
        if (!Number.isInteger(num) || num <= 0) continue;
        const key = String(num);
        if (seen.has(key)) continue;
        const srcUrl = String(im.source_url || '').trim();
        const domain = String(im.domain || '').trim();
        const title = String(im.title || domain || 'Photo').trim();
        // Skip obvious generic site logos/favicons that add no visual value.
        if (_GENERIC_THUMB_RE.test(title) && !/logo/i.test(ansTxt)) continue;
        const proxyPath = '/api/img/' + encodeURIComponent(state.activeChatId) + '/' + num;
        // Skip if already embedded inline in the answer prose (avoid duplication!).
        if (ansTxt.includes(proxyPath)) continue;
        seen.add(key);
        out.push({
          img_num: num,
          proxyPath: proxyPath,
          title: title,
          source_url: srcUrl,
          domain: domain
        });
      }
    }
    if (out.length <= 1) return out;
    // Sort cited sources first (sources linked or domain-mentioned in the final answer).
    const ansLower = String((msg && msg.content) || '').toLowerCase();
    out.sort(function (a, b) {
      const aCited = (a.source_url && ansLower.includes(a.source_url.toLowerCase())) || (a.domain && ansLower.includes(a.domain.toLowerCase()));
      const bCited = (b.source_url && ansLower.includes(b.source_url.toLowerCase())) || (b.domain && ansLower.includes(b.domain.toLowerCase()));
      if (aCited !== bCited) return aCited ? -1 : 1;
      return a.img_num - b.img_num;
    });
    return out;
  }

  function patchPhotoStrip(node, msg) {
    if (!node || !msg) return;
    const host = node.querySelector('.js-photo-strip');
    if (!host) return;
    // Render strictly after streaming finishes (0 px layout shift) and when Search Photos is ON.
    if (msg._streaming || !state.autoImg) {
      host.hidden = true;
      host.innerHTML = '';
      host.dataset.renderKey = '';
      return;
    }
    const photos = collectGroundedSearchPhotos(msg);
    if (photos.length === 0) {
      host.hidden = true;
      host.innerHTML = '';
      host.dataset.renderKey = '';
      return;
    }
    const expanded = state.expandedPhotoStrips.has(msg.id);
    const cacheSuffix = msg._justCompleted ? '' : '?cache_only=1';
    const renderKey = msg.id + ':' + (expanded ? '1' : '0') + ':' + cacheSuffix + ':' + photos.map(function (p) { return p.img_num; }).join(',');
    if (host.dataset.renderKey === renderKey) {
      host.hidden = host.querySelectorAll('.photo-card').length === 0;
      return;
    }
    host.dataset.renderKey = renderKey;
    const maxShow = expanded ? Math.min(8, photos.length) : Math.min(4, photos.length);
    const visible = photos.slice(0, maxShow);
    const hiddenMore = photos.length - visible.length;

    const grid = document.createElement('div');
    grid.className = 'photo-strip-grid';
    for (const ph of visible) {
      const card = document.createElement('figure');
      card.className = 'photo-card';
      const imgUrl = ph.proxyPath + cacheSuffix;
      const imgBtn = document.createElement('button');
      imgBtn.type = 'button';
      imgBtn.className = 'photo-card-imgbtn';
      imgBtn.dataset.lightboxSrc = ph.proxyPath;
      imgBtn.dataset.lightboxTitle = ph.title;
      if (ph.source_url) imgBtn.dataset.lightboxSource = ph.source_url;
      imgBtn.title = ph.title + ' (click to zoom)';

      const img = document.createElement('img');
      img.className = 'photo-card-img';
      img.src = imgUrl;
      img.alt = ph.title;
      img.loading = 'lazy';
      img.addEventListener('error', function () {
        card.remove();
        if (host.querySelectorAll('.photo-card').length === 0) {
          host.hidden = true;
        }
      });
      imgBtn.appendChild(img);

      const meta = document.createElement('figcaption');
      meta.className = 'photo-card-meta';
      const ttlSpan = document.createElement('span');
      ttlSpan.className = 'photo-card-title';
      ttlSpan.textContent = ph.title;
      ttlSpan.title = ph.title;
      meta.appendChild(ttlSpan);

      if (ph.source_url && /^https?:\/\//i.test(ph.source_url)) {
        const domLink = document.createElement('a');
        domLink.className = 'photo-card-domain';
        domLink.href = ph.source_url;
        domLink.target = '_blank';
        domLink.rel = 'noopener noreferrer';
        domLink.textContent = (ph.domain || 'source') + ' ↗';
        meta.appendChild(domLink);
      } else if (ph.domain) {
        const domSpan = document.createElement('span');
        domSpan.className = 'photo-card-domain';
        domSpan.textContent = ph.domain;
        meta.appendChild(domSpan);
      }
      card.appendChild(imgBtn);
      card.appendChild(meta);
      grid.appendChild(card);
    }

    host.innerHTML = '';
    const hd = document.createElement('div');
    hd.className = 'photo-strip-hd';
    hd.innerHTML =
      '<span class="photo-strip-lbl">SEARCH PHOTOS</span>' +
      (hiddenMore > 0
        ? '<button type="button" class="photo-strip-more-btn" data-expand-photos="' + R.escHtml(msg.id) + '">+' + hiddenMore + ' MORE</button>'
        : (expanded && photos.length > 4
          ? '<button type="button" class="photo-strip-more-btn" data-expand-photos="' + R.escHtml(msg.id) + '">SHOW LESS</button>'
          : ''));
    host.appendChild(hd);
    host.appendChild(grid);
    host.hidden = false;
  }

  function refreshAllPhotoStrips() {
    const list = el('msg-list');
    if (!list) return;
    for (const m of state.messages) {
      if (m && m.role === 'assistant') {
        const art = list.querySelector('article[data-msg-id="' + String(m.id).replace(/"/g, '\\"') + '"]');
        if (art) patchPhotoStrip(art, m);
      }
    }
  }

  // Per-chat fetch-approval state: approvals are strictly isolated per chatId; a URL approved in
  // chat A must never render as allowed in chat B. Approve buttons carry data-chat-id stamped at
  // render time so a later activeChatId change cannot redirect an approval to the wrong chat.
  function isFetchUrlApprovedForChat(chatId, url) {
    const key = String(chatId || '');
    const set = state.approvedFetchUrlsByChat.get(key);
    if (set && set.has(url)) return true;
    return key === String(state.activeChatId || '') && state.approvedUrls.has(url);
  }

  function markFetchUrlApprovedForChat(chatId, url) {
    const key = String(chatId || '');
    if (!key) return;
    let set = state.approvedFetchUrlsByChat.get(key);
    if (!set) {
      set = new Set();
      state.approvedFetchUrlsByChat.set(key, set);
    }
    set.add(url);
    if (key === String(state.activeChatId || '')) state.approvedUrls.add(url);
  }

  function isSafeClientUrl(raw) {
    const value = String(raw || '').trim();
    if (/^https?:\/\//i.test(value)) return true;
    if (!/^\/api\/(?!\/)/i.test(value)) return false;
    if (value.indexOf('\\') !== -1 || /[\x00-\x1f]/.test(value)) return false;
    const path = value.split(/[?#]/, 1)[0];
    return path.split('/').every(function (part) { return part !== '..'; });
  }

  // Strict same-origin rule for generated-file URLs without an attachment id: exactly one leading
  // slash (never protocol-relative "//"), no backslashes or control chars. External http(s),
  // javascript: and data: URLs never start with a single "/" and are rejected here.
  function _isSafeLocalDownloadUrl(raw) {
    const s = String(raw || '').trim();
    if (!s || s.charAt(0) !== '/' || s.charAt(1) === '/') return false;
    if (s.indexOf('\\') !== -1 || /[\x00-\x1f]/.test(s)) return false;
    const path = s.split(/[?#]/, 1)[0];
    let decoded = path;
    try { decoded = decodeURIComponent(path); } catch (_) { return false; }
    return decoded.split('/').every(function (part) { return part !== '..'; });
  }

  function withInlineImageParam(url) {
    const value = String(url || '');
    const hashAt = value.indexOf('#');
    const base = hashAt >= 0 ? value.slice(0, hashAt) : value;
    const hash = hashAt >= 0 ? value.slice(hashAt) : '';
    return base + (base.indexOf('?') >= 0 ? '&' : '?') + 'inline=1' + hash;
  }

  // Download/Lightbox chips for files generated by sandboxed tool runs (e.g. run_python output files).
  function renderToolGenFilesHtml(tr) {
    const files = Array.isArray(tr && tr.generated_files) ? tr.generated_files : [];
    if (files.length === 0) return '';
    const chips = [];
    for (const f of files) {
      if (!f || typeof f !== 'object') continue;
      const fid = String(f.id || '');
      const name = String(f.filename || 'file');
      const kind = String(f.kind || '').toLowerCase();
      const size = fmtBytes(f.size_bytes);
      const rawUrl = String(f.url || '').trim();
      const href = fid
        ? ('/api/attachments/' + encodeURIComponent(fid))
        : (_isSafeLocalDownloadUrl(rawUrl) ? rawUrl : '');
      if (!href) continue;
      const lowerName = name.toLowerCase();
      const isSvg = /\.svg$/i.test(lowerName) || kind === 'svg';
      const hasImageExtension = /\.(?:png|jpe?g|webp|gif)$/i.test(lowerName);
      const isImage = !isSvg && (hasImageExtension || ['image', 'img', 'picture', 'png', 'jpg', 'jpeg', 'webp', 'gif'].includes(kind));
      if (isImage) {
        const inlineUrl = withInlineImageParam(href);
        chips.push(
          '<span class="tool-gen-file-wrap">' +
            '<a class="tool-gen-file-chip tool-gen-file-dl" href="' + R.escHtml(href) + '" download="' + R.escHtml(name) + '" title="Download ' + R.escHtml(name) + '">⬇ ' + R.escHtml(name) + ' · ' + R.escHtml(size) + '</a>' +
            '<button type="button" class="tool-gen-img-btn tool-gen-file-view" data-lightbox-src="' + R.escHtml(inlineUrl) + '" data-lightbox-title="' + R.escHtml(name) + '" title="Preview ' + R.escHtml(name) + '">' +
              '<img src="' + R.escHtml(inlineUrl) + '" alt="' + R.escHtml(name) + '" loading="lazy">' +
            '</button>' +
          '</span>'
        );
      } else {
        chips.push(
          '<a class="tool-gen-file-chip tool-gen-file-dl" href="' + R.escHtml(href) + '" download="' + R.escHtml(name) + '" title="Download ' + R.escHtml(name) + '">📄 ' + R.escHtml(name) + ' · ' + R.escHtml(size) + '</a>'
        );
      }
    }
    if (chips.length === 0) return '';
    return '<div class="tool-gen-files">' + chips.join('') + '</div>';
  }

  function patchToolsOnly(node, msg) {
    patchWaitLine(node, msg);
    const toolRow = node.querySelector('.js-tool-row');
    const inlineHost = node.querySelector('.js-inline-tool-chip');
    if (!toolRow) return;
    const recs = Array.isArray(msg.tool_records) ? msg.tool_records : [];
    if (recs.length === 0) {
      toolRow.hidden = true;
      toolRow.innerHTML = '';
      if (inlineHost) { inlineHost.hidden = true; inlineHost.innerHTML = ''; }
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
      const chipHtml =
        '<span class="tool-chip-bar">' +
          '<button type="button" class="tool-summary-chip' + (groupKind === 'recall' ? ' recall' : '') + (groupKind === 'table' ? ' table' : '') + (groupKind === 'python' ? ' python' : '') + (groupKind === 'unknown' ? ' unknown' : '') + (hasErr ? ' has-err' : '') + '" data-action="toggle-tools" data-msg-id="' + R.escHtml(msg.id) + '" aria-expanded="false">' +
            R.escHtml(formatToolSummaryLabel(recs)) + modemHtml +
          '</button>' +
        '</span>';
      if (inlineHost) {
        inlineHost.hidden = false;
        inlineHost.innerHTML = chipHtml;
        toolRow.hidden = true;
        toolRow.innerHTML = '';
      } else {
        toolRow.hidden = false;
        toolRow.innerHTML = chipHtml;
      }
      return;
    }
    if (inlineHost) {
      inlineHost.hidden = true;
      inlineHost.innerHTML = '';
    }
    toolRow.hidden = false;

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
    const hdTag = toolKindTag(groupKind);
    const hdLbl = (msg._streaming ? ('● [' + hdTag + ' LIVE] · ') : ('[' + hdTag + '] · ')) + recs.length + (recs.length === 1 ? ' call' : ' calls');
    const expandBtn = recs.length > 3
      ? '<button type="button" class="tool-hd-btn' + (showAll ? ' expanded' : '') + '" data-action="expand-tools" data-msg-id="' + R.escHtml(msg.id) + '">' + (showAll ? '[- 3]' : '[+ ALL (' + recs.length + ')]') + '</button>'
      : '';
    const earlierHtml = skipped > 0
      ? '<div class="tool-earlier-note">… +' + skipped + ' earlier ' + (skipped === 1 ? 'call' : 'calls') + ' (↑ scroll)</div>'
      : '';

    const toolChatId = String((msg && msg.chat_id) || state.activeChatId || '');
    const itemsHtml = visible.map(function (tr) {
      const isItemOpen = state.openToolIds.has(tr.id);
      const isRec = isRecallTool(tr);
      const isCorp = isCorpusTool(tr);
      const isTbl = isTableTool(tr);
      const isPy = isPythonTool(tr);
      const isUnk = isUnknownTool(tr);
      const qOrU = isRec ? getRecallQueryText(tr)
        : (isCorp ? getCorpusArgText(tr)
          : (isTbl ? getTableArgText(tr)
            : (isPy ? getPythonArgText(tr)
              : ((tr.arguments && (tr.arguments.query || tr.arguments.url)) || ''))));
      const shortArg = qOrU.length > 42 ? (qOrU.slice(0, 41) + '…') : qOrU;
      const hitsTxt = (tr.name === 'web_search' || isRec || tr.name === 'doc_search') && tr.count > 0 ? (' · ' + tr.count + (tr.count === 1 ? ' hit' : ' hits')) : '';
      const statusTxt = tr.ok === false ? (' · ERR') : '';
      const glyph = isItemOpen ? '▾' : '▸';
      const label = isRec
        ? ('[🧠 RECALL · ' + tr.name + (shortArg ? (' · "' + shortArg + '"') : '') + hitsTxt + statusTxt + ' ' + glyph + ']')
        : (isCorp
          ? ('[📄 DOCS · ' + tr.name + (shortArg ? (' · "' + shortArg + '"') : '') + hitsTxt + statusTxt + ' ' + glyph + ']')
          : (isTbl
            ? ('[📊 SQL · ' + tr.name + (shortArg ? (' · "' + shortArg + '"') : '') + hitsTxt + statusTxt + ' ' + glyph + ']')
            : (isPy
              ? ('[🐍 PY · ' + tr.name + (shortArg ? (' · "' + shortArg + '"') : '') + statusTxt + ' ' + glyph + ']')
              : (isUnk
                ? ('[⚠ TOOL · ' + (tr.name || 'unknown') + (shortArg ? (' · "' + shortArg + '"') : '') + statusTxt + ' ' + glyph + ']')
                : ('[🌐 WEB · ' + (tr.provider_label || tr.provider || 'web') + (shortArg ? (' · "' + shortArg + '"') : '') + hitsTxt + statusTxt + ' ' + glyph + ']')))));
      const detail = tr.ok === false ? (tr.error || tr.content || 'error') : (tr.content || '');
      const saveBtn = (!isRec && !isCorp && !isTbl && !isPy && !isUnk && tr.ok !== false && tr.content && tr.content !== 'Running…')
        ? '<button type="button" class="tool-save-btn" data-save-tool-mem="' + R.escHtml(tr.id) + '" data-msg-id="' + R.escHtml(msg.id) + '" title="Save to Memory Bank">💾 SAVE</button>'
        : '';
      const approveUrl = typeof tr.requires_approval_url === 'string' ? tr.requires_approval_url : '';
      let approveHost = '';
      if (approveUrl) {
        try { approveHost = new URL(approveUrl).hostname; } catch (_) {}
      }
      const inspectPill = (approveUrl && !isFetchUrlApprovedForChat(toolChatId, approveUrl) && approveHost)
        ? '<button type="button" class="tool-inspect-pill" data-inspect-domain="' + R.escHtml(approveHost) + '" title="Ziel-Domain prüfen: ' + R.escHtml(approveHost) + '">🔒 ' + R.escHtml(approveHost) + '</button>'
        : '';
      const approveBtn = approveUrl
        ? (isFetchUrlApprovedForChat(toolChatId, approveUrl)
          ? '<button type="button" class="tool-approve-btn allowed" disabled data-approve-fetch-url="' + R.escHtml(approveUrl) + '" data-chat-id="' + R.escHtml(toolChatId) + '" title="' + R.escHtml(approveUrl) + '">✓ ALLOWED</button>'
          : '<button type="button" class="tool-approve-btn" data-approve-fetch-url="' + R.escHtml(approveUrl) + '" data-chat-id="' + R.escHtml(toolChatId) + '" title="Allow fetch: ' + R.escHtml(approveUrl) + '">[ALLOW FETCH]</button>')
        : '';
      // Show full URL with highlighted query string before user clicks [ALLOW FETCH] (exfil visibility).
      let approveUrlHtml = '';
      if (approveUrl) {
        const qIdx = approveUrl.indexOf('?');
        const urlBody = qIdx >= 0
          ? (R.escHtml(approveUrl.slice(0, qIdx)) + '<mark class="tool-approve-query">' + R.escHtml(approveUrl.slice(qIdx)) + '</mark>')
          : R.escHtml(approveUrl);
        approveUrlHtml = '<div class="tool-approve-url" title="' + R.escHtml(approveUrl) + '">' + urlBody + '</div>';
      }
      const genFilesHtml = renderToolGenFilesHtml(tr);
      return (
        '<div class="tool-item-wrap">' +
          '<div class="tool-item-bar">' +
            '<button type="button" class="tool-chip' + ((isRec || isCorp) ? ' recall' : '') + (isTbl ? ' table' : '') + (isPy ? ' python' : '') + (isUnk ? ' unknown' : '') + (tr.ok === false ? ' err' : '') + '" data-toggle-tool="' + R.escHtml(tr.id) + '" data-msg-id="' + R.escHtml(msg.id) + '">' + R.escHtml(label) + '</button>' +
            saveBtn +
            inspectPill +
            approveBtn +
          '</div>' +
          approveUrlHtml +
          '<pre class="tool-detail-box" data-tool-id="' + R.escHtml(tr.id) + '"' + (isItemOpen ? '' : ' hidden') + '>' + R.escHtml(detail) + '</pre>' +
          genFilesHtml +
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
    patchPersistInline(node, msg);
    patchPersistIncompleteCard(node, msg);
    if (o.think !== false) patchThinkOnly(node, msg);
    if (o.tools !== false) patchToolsOnly(node, msg);
    if (o.answer !== false) {
      const ansEl = node.querySelector('.js-ans');
      patchAnswerBlocks(ansEl, msg);
    }
    if (!msg._streaming) {
      patchPhotoStrip(node, msg);
      decorateArtifactButtons(node, msg);
    }
    scheduleStickyPromptUpdate();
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
    syncLastUserEditButton();
    scheduleStickyPromptUpdate();
  }

  function appendMessageNode(msg) {
    const empty = el('empty-state');
    const list = el('msg-list');
    if (empty) empty.hidden = true;
    if (!list) return null;
    const node = createMessageNode(msg);
    list.appendChild(node);
    syncLastUserEditButton();
    scheduleStickyPromptUpdate();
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
    document.querySelectorAll('button.js-msg-rewind, button.js-msg-branch, button.js-msg-edit, button.msg-ver-btn').forEach(function (b) {
      b.disabled = on;
    });
    if (on) {
      disarmRewind();
      if (state.editingUserMsgId) cancelLastUserEdit(true);
    } else {
      syncLastUserEditButton();
    }
    renderEngineStatus();
  }

  function detachStream() {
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

  function stopStream(targetChatId) {
    const cid = (typeof targetChatId === 'string' && targetChatId) ? targetChatId : state.activeChatId;
    if (cid) {
      apiJson('/api/chats/' + encodeURIComponent(cid) + '/stop', { method: 'POST' }).catch(function () {});
    }
    detachStream();
  }

  function autoResizeComposer() {
    const ta = el('composer-input');
    if (!ta) return;
    ta.style.height = 'auto';
    const next = Math.min(166, Math.max(32, ta.scrollHeight));
    ta.style.height = next + 'px';
    syncGhostScroll();
  }

  function renderAutocompleteBtn() {
    const btn = el('btn-ac-toggle');
    if (!btn) return;
    const mode = state.autocompleteMode || 'local';
    const labelMap = { local: '[AC: LOC]', hybrid: '[AC: HYB]', off: '[AC: OFF]' };
    const titleMap = {
      local: 'Autocomplete: LOCAL (0% GPU prefix & n-gram) · click to cycle',
      hybrid: 'Autocomplete: HYBRID (local + idle guest post-turn) · click to cycle',
      off: 'Autocomplete: OFF · click to cycle'
    };
    btn.textContent = labelMap[mode] || '[AC: LOC]';
    btn.title = titleMap[mode] || titleMap.local;
    btn.classList.toggle('is-hybrid', mode === 'hybrid');
    btn.classList.toggle('is-off', mode === 'off');
    btn.setAttribute('aria-pressed', mode !== 'off' ? 'true' : 'false');
  }

  async function setAutocompleteMode(nextMode, persist) {
    const clean = String(nextMode || '').trim().toLowerCase();
    if (!['local', 'hybrid', 'off'].includes(clean)) return false;
    state.autocompleteMode = clean;
    renderAutocompleteBtn();
    cancelGhostFetch();
    if (clean === 'off') {
      state.ghostDismissedVal = null;
      clearGhost();
    } else if (clean !== 'hybrid' && state.ghostSource === 'post_turn') {
      clearGhost();
    }
    if (persist) {
      try {
        const res = await apiJson('/api/settings/autocomplete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: clean })
        });
        if (res && typeof res.mode === 'string') {
          state.autocompleteMode = res.mode;
          renderAutocompleteBtn();
        }
        setStatus('Autocomplete: ' + clean.toUpperCase(), false, 1800);
      } catch (err) {
        setStatus('Autocomplete error: ' + err.message, true, 3500);
        return false;
      }
    }
    if (clean === 'hybrid') {
      const ta = el('composer-input');
      if (ta && !ta.value && state.activeChatId && !state.streaming) {
        scheduleGhostSuggest({ delayMs: 60, forceMode: 'next' });
      }
    }
    return true;
  }

  function clearPostTurnGhostPolls() {
    if (state.ghostPostTurnTimer1) {
      clearTimeout(state.ghostPostTurnTimer1);
      state.ghostPostTurnTimer1 = null;
    }
    if (state.ghostPostTurnTimer2) {
      clearTimeout(state.ghostPostTurnTimer2);
      state.ghostPostTurnTimer2 = null;
    }
  }

  function cancelGhostFetch() {
    if (state.ghostTimer) {
      clearTimeout(state.ghostTimer);
      state.ghostTimer = null;
    }
    clearPostTurnGhostPolls();
    if (state.ghostAbort) {
      try { state.ghostAbort.abort(); } catch (_) {}
      state.ghostAbort = null;
    }
  }

  function clearGhost() {
    state.ghostText = '';
    state.ghostSource = 'none';
    state.ghostInputVal = null;
    const ghost = el('composer-ghost');
    if (ghost) ghost.innerHTML = '';
    const pill = el('composer-tab-pill');
    if (pill) pill.hidden = true;
  }

  function syncGhostScroll() {
    const ta = el('composer-input');
    const ghost = el('composer-ghost');
    if (!ta || !ghost) return;
    const inner = ghost.querySelector('.composer-ghost-inner');
    if (inner) {
      const st = ta.scrollTop || 0;
      inner.style.transform = st ? ('translateY(' + (-st) + 'px)') : '';
    }
  }

  function isGhostCaretValid(ta) {
    if (!ta) return false;
    if (document.activeElement !== ta) return false;
    const val = ta.value || '';
    return ta.selectionStart === ta.selectionEnd && ta.selectionStart === val.length;
  }

  function isGhostVisible() {
    const ta = el('composer-input');
    const pill = el('composer-tab-pill');
    return !!(
      ta &&
      pill &&
      !pill.hidden &&
      state.ghostText &&
      !state.slashOpen &&
      !state.ghostComposing &&
      state.ghostInputVal === ta.value &&
      isGhostCaretValid(ta)
    );
  }

  function renderGhost() {
    const ta = el('composer-input');
    const ghost = el('composer-ghost');
    const pill = el('composer-tab-pill');
    if (!ta || !ghost || !pill) return;
    const val = ta.value || '';
    if (
      state.autocompleteMode === 'off' ||
      !state.ghostText ||
      state.slashOpen ||
      state.ghostComposing ||
      state.ghostInputVal !== val ||
      state.ghostDismissedVal === val ||
      !isGhostCaretValid(ta)
    ) {
      ghost.innerHTML = '';
      pill.hidden = true;
      return;
    }
    const inner = document.createElement('div');
    inner.className = 'composer-ghost-inner';
    const pref = document.createElement('span');
    pref.className = 'composer-ghost-prefix';
    pref.textContent = val;
    const suf = document.createElement('span');
    suf.className = 'composer-ghost-suffix';
    suf.textContent = state.ghostText;
    inner.appendChild(pref);
    inner.appendChild(suf);
    ghost.innerHTML = '';
    ghost.appendChild(inner);
    syncGhostScroll();
    pill.hidden = false;
  }

  function scheduleGhostSuggest(opts) {
    if (state.ghostTimer) {
      clearTimeout(state.ghostTimer);
      state.ghostTimer = null;
    }
    if (state.ghostAbort) {
      try { state.ghostAbort.abort(); } catch (_) {}
      state.ghostAbort = null;
    }
    const ta = el('composer-input');
    if (!ta) return;
    if (state.autocompleteMode === 'off' || state.ghostComposing || state.slashOpen) {
      clearGhost();
      return;
    }
    const val = ta.value || '';
    if (state.ghostDismissedVal === val) {
      clearGhost();
      return;
    }
    if (!isGhostCaretValid(ta)) {
      clearGhost();
      return;
    }
    let reqMode = (opts && opts.forceMode) || '';
    if (!val) {
      if (state.autocompleteMode !== 'hybrid' || !state.activeChatId || state.streaming) {
        clearGhost();
        return;
      }
      reqMode = 'next';
    } else {
      if (val.trim().length < 3) {
        clearGhost();
        return;
      }
      if (val.trimStart().startsWith('/') && !val.trimStart().includes(' ')) {
        clearGhost();
        return;
      }
      reqMode = reqMode || 'prefix';
    }
    const delayMs = (opts && typeof opts.delayMs === 'number') ? opts.delayMs : 50;
    const mySeq = ++state.ghostSeq;
    const chatIdSnap = state.activeChatId || '';
    const projectIdSnap = (state.activeChat && state.activeChat.project_id) ? String(state.activeChat.project_id) : '';

    state.ghostTimer = setTimeout(async function () {
      state.ghostTimer = null;
      if (mySeq !== state.ghostSeq || state.ghostComposing || state.slashOpen) return;
      if (!el('composer-input') || el('composer-input').value !== val) return;
      if (!isGhostCaretValid(el('composer-input'))) return;

      const ctrl = new AbortController();
      state.ghostAbort = ctrl;
      try {
        const params = new URLSearchParams();
        params.set('q', val);
        if (chatIdSnap) params.set('chat_id', chatIdSnap);
        if (projectIdSnap) params.set('project_id', projectIdSnap);
        params.set('mode', reqMode);
        const resp = await fetch('/api/composer/suggest?' + params.toString(), {
          signal: ctrl.signal,
          headers: { 'Accept': 'application/json' }
        });
        if (!resp.ok) return;
        const data = await resp.json();
        if (mySeq !== state.ghostSeq || state.ghostAbort !== ctrl) return;
        const curTa = el('composer-input');
        if (!curTa || curTa.value !== val || state.slashOpen || state.ghostComposing || !isGhostCaretValid(curTa)) {
          return;
        }
        const sug = (data && typeof data.suggestion === 'string') ? data.suggestion : '';
        const src = (data && typeof data.source === 'string') ? data.source : 'none';
        if (sug && data.mode !== 'off') {
          state.ghostText = sug;
          state.ghostSource = src;
          state.ghostInputVal = val;
          renderGhost();
        } else {
          clearGhost();
        }
      } catch (err) {
        if (err && err.name === 'AbortError') return;
      } finally {
        if (state.ghostAbort === ctrl) state.ghostAbort = null;
      }
    }, delayMs);
  }

  function schedulePostTurnGhostPoll() {
    clearPostTurnGhostPolls();
    if (state.autocompleteMode !== 'hybrid' || !state.activeChatId) return;
    const chatIdSnap = state.activeChatId;
    const check = function () {
      if (state.autocompleteMode !== 'hybrid' || state.activeChatId !== chatIdSnap || state.streaming) return;
      const ta = el('composer-input');
      if (!ta || ta.value) return;
      if (state.ghostText && state.ghostSource === 'post_turn') return;
      scheduleGhostSuggest({ delayMs: 20, forceMode: 'next' });
    };
    state.ghostPostTurnTimer1 = setTimeout(check, 2000);
    state.ghostPostTurnTimer2 = setTimeout(check, 4500);
  }

  function acceptGhostFull() {
    const ta = el('composer-input');
    if (!ta || !isGhostVisible()) return false;
    const nextVal = ta.value + state.ghostText;
    ta.value = nextVal;
    ta.selectionStart = nextVal.length;
    ta.selectionEnd = nextVal.length;
    state.ghostDismissedVal = null;
    clearGhost();
    autoResizeComposer();
    saveDraftForChat(state.activeChatId, ta.value, state.pendingAttachments);
    return true;
  }

  function acceptGhostWord() {
    const ta = el('composer-input');
    if (!ta || !isGhostVisible()) return false;
    const rem = state.ghostText;
    const m = /^(\s*\S+)/.exec(rem);
    const chunk = m ? m[1] : rem;
    const left = rem.slice(chunk.length);
    const nextVal = ta.value + chunk;
    ta.value = nextVal;
    ta.selectionStart = nextVal.length;
    ta.selectionEnd = nextVal.length;
    state.ghostDismissedVal = null;
    autoResizeComposer();
    saveDraftForChat(state.activeChatId, ta.value, state.pendingAttachments);
    if (left) {
      state.ghostText = left;
      state.ghostInputVal = nextVal;
      renderGhost();
    } else {
      clearGhost();
      scheduleGhostSuggest({ delayMs: 50, forceMode: 'prefix' });
    }
    return true;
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

  function renderStorageSettings() {
    const info = state.storageInfo;
    const statsEl = el('storage-stats-line');
    const arcInp = el('storage-archive-dir');
    const dbInp = el('storage-db-path');
    const restartEl = el('storage-db-restart-note');
    const badgeEl = el('storage-ratio-badge');
    const seg = el('settings-comp-profile-seg');
    if (!info) return;
    if (statsEl) {
      const dbSz = fmtBytes(Number(info.db_bytes || 0) + Number(info.wal_bytes || 0));
      const rawSz = fmtBytes(Number(info.archive_raw_bytes || 0));
      const compSz = fmtBytes(Number(info.archive_file_bytes || 0));
      const ratioStr = info.archive_raw_bytes > 0
        ? (rawSz + ' → ' + compSz + ' (-' + info.saved_pct + '% · ' + info.compression_ratio + '×)')
        : (compSz + ' (0 frames)');
      statsEl.textContent =
        'DB ' + dbSz + ' · ARCHIVES ' + ratioStr + ' · ' +
        Number(info.chat_archive_count || 0) + ' files · ' +
        Number(info.archived_messages || 0) + '/' + Number(info.total_messages || 0) + ' msgs archived';
    }
    if (badgeEl) {
      const prof = String(info.compression_profile || 'extreme').toUpperCase();
      badgeEl.textContent = prof === 'EXTREME' ? 'LZMA2 MAX' : (prof === 'BALANCED' ? 'LZMA2 BAL' : 'ZLIB FAST');
    }
    if (arcInp && arcInp !== document.activeElement) {
      arcInp.value = String(info.configured_archive_dir || info.archive_dir || '');
    }
    if (dbInp && dbInp !== document.activeElement) {
      dbInp.value = String(info.configured_db_path || info.db_path || '');
    }
    if (restartEl) {
      restartEl.hidden = !info.db_restart_required;
    }
    if (seg) {
      const curP = String(info.compression_profile || 'extreme');
      seg.querySelectorAll('button[data-comp-profile]').forEach(function (b) {
        b.classList.toggle('active', b.dataset.compProfile === curP);
      });
    }
  }

  async function loadStorageSettings() {
    try {
      state.storageInfo = await apiJson('/api/settings/storage');
      renderStorageSettings();
    } catch (_) {}
  }

  async function saveStorageSettings(extraFields) {
    const arcInp = el('storage-archive-dir');
    const dbInp = el('storage-db-path');
    const moveCb = el('storage-move-existing');
    const payload = Object.assign(
      {
        archive_dir: arcInp ? arcInp.value.trim() : undefined,
        db_path: dbInp ? dbInp.value.trim() : undefined,
        move_existing: moveCb ? !!moveCb.checked : true,
        copy_db: true
      },
      extraFields || {}
    );
    const btn = el('btn-storage-save');
    if (btn) btn.disabled = true;
    try {
      const res = await apiJson('/api/settings/storage', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      state.storageInfo = res;
      renderStorageSettings();
      const mig = res.migration || {};
      const movedTxt = mig.moved_files > 0 ? (' · moved ' + mig.moved_files + ' archive(s)') : '';
      const dbTxt = res.db_restart_required ? ' · restart Studio for new DB path' : '';
      setStatus('Storage paths saved' + movedTxt + dbTxt, false, 4500);
      playFx(el('settings-eeprom-bar'), 'eeprom');
    } catch (err) {
      setStatus('Storage update failed: ' + err.message, true, 4500);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function archiveAllStorageNow() {
    const btn = el('btn-storage-archive-all');
    if (btn) btn.disabled = true;
    setStatus('Compressing & shrinking chat archives…');
    try {
      const res = await apiJson('/api/settings/storage/archive-all', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vacuum: true })
      });
      if (res.storage) {
        state.storageInfo = Object.assign({}, state.storageInfo || {}, res.storage);
        renderStorageSettings();
      }
      setStatus(
        'Archived ' + (res.archived_messages || 0) + ' msgs, ' + (res.migrated_blobs || 0) + ' blobs, ' + (res.migrated_chunks || 0) + ' chunks',
        false,
        4500
      );
      if (state.activeChatId) openChat(state.activeChatId);
    } catch (err) {
      setStatus('Archive failed: ' + err.message, true, 4500);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function openSettingsModal(focusSection) {
    const mcpModal = el('mcp-modal');
    if (!mcpModal) return;
    mcpModal.hidden = false;
    applyChatSize();
    loadMcpStatus();
    loadSystemPromptSettings(false);
    loadStorageSettings();
    if (focusSection === 'storage') {
      const sec = el('settings-storage-section');
      if (sec) setTimeout(function () { sec.scrollIntoView({ behavior: 'auto', block: 'start' }); }, 40);
    }
  }

  async function compactChatById(chatId) {
    const id = chatId || state.activeChatId;
    if (!id) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    const actKey = 'compact-' + id;
    const pressWrap = el('compact-press-wrap');
    const pressSvg = el('compact-press-svg');
    if (pressWrap && pressSvg && id === state.activeChatId) {
      pressWrap.hidden = false;
      pressSvg.classList.remove('done');
      pressSvg.classList.add('running');
    }
    setAsyncActivity(actKey, { label: 'COMPACTING CONTEXT…', pct: null, state: 'busy' });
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
        clearAsyncActivity(actKey, 'COMPACTION ALREADY RUNNING', true);
        setStatus('Compaction already running', true, 3000);
      } else if (res.status === 'done') {
        clearAsyncActivity(actKey, 'COMPACTED');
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
        clearAsyncActivity(actKey, 'NOTHING TO COMPACT');
        setStatus('Nothing to compact yet', false, 2500);
      } else if (res.status === 'disabled') {
        if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
        clearAsyncActivity(actKey, 'COMPACTION DISABLED', true);
        setStatus('Compaction disabled', false, 2500);
      } else {
        if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
        clearAsyncActivity(actKey, 'COMPACT FAILED', true);
        setStatus('Compact failed: ' + (res.reason || res.error || ('HTTP ' + resp.status)), true, 4000);
      }
    } catch (err) {
      if (pressWrap && pressSvg) { pressSvg.classList.remove('running', 'done'); pressWrap.hidden = true; }
      clearAsyncActivity(actKey, 'COMPACT FAILED', true);
      setStatus('Compact failed: ' + err.message, true, 4000);
    }
  }

  async function retitleChatById(chatId, triggerBtn) {
    const id = chatId || state.activeChatId;
    if (!id) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    const actKey = 'retitle-' + id;
    return withPixelBusy(triggerBtn, 'RETITLING…', async function () {
      setAsyncActivity(actKey, { label: 'RETITLING CHAT…', pct: null, state: 'busy' });
      setStatus('Retitling…', false, 3000);
      try {
        const res = await apiJson('/api/chats/' + encodeURIComponent(id) + '/retitle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ force: true })
        });
        if (res && res.scheduled) {
          clearAsyncActivity(actKey, 'RETITLE QUEUED');
          setStatus('Retitling in background…', false, 2500);
          scheduleLivePoll(700);
        } else {
          clearAsyncActivity(actKey, 'NEED 1 REPLY TO RETITLE', true);
          setStatus('Need at least 1 reply to retitle.', true, 3000);
        }
      } catch (err) {
        clearAsyncActivity(actKey, 'RETITLE FAILED', true);
        setStatus('Retitle failed: ' + err.message, true, 3500);
      }
    });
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
  const SLASH_MAX_VISIBLE = 8;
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
    currentStatus: function () { return (state.selectedEffort || 'high').toUpperCase() + ' ✓'; },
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
    currentStatus: function () { return (state.webMode || 'auto').toUpperCase() + ' ✓'; },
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
    openForkModal(msgId);
    return true;
  }

  function openForkModal(msgId) {
    const modal = el('fork-modal');
    if (!modal || !state.activeChatId || !msgId) return;
    state.pendingForkMsgId = String(msgId);
    const sel = el('fork-adapter-select');
    const curLora = state.activeChat ? state.activeChat.lora_adapter : null;
    populateAdapterSelect(sel, curLora === undefined ? null : curLora);
    modal.hidden = false;
    loadAdapters(false).then(function () {
      if (!modal.hidden) populateAdapterSelect(sel, sel ? sel.value : curLora);
    });
    if (sel) sel.focus();
  }

  function closeForkModal() {
    state.pendingForkMsgId = null;
    closePixelModal(el('fork-modal'));
  }

  async function confirmForkChat() {
    const msgId = state.pendingForkMsgId;
    const cid = state.activeChatId;
    if (!cid || !msgId) return false;
    const sel = el('fork-adapter-select');
    const pickedLora = readAdapterSelectValue(sel);
    const payload = { message_id: msgId, lora_adapter: pickedLora };
    return withPixelBusy(el('btn-fork-confirm'), 'FORKING…', async function () {
      setAsyncActivity('fork', { label: 'FORKING CHAT…', pct: null, state: 'busy' });
      try {
        const res = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/branch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (!res || !res.chat || !res.chat.id) {
          clearAsyncActivity('fork');
          return false;
        }
        closeForkModal();
        if (res.draft) {
          saveDraftForChat(res.chat.id, res.draft.content || '', Array.isArray(res.draft.attachments) ? res.draft.attachments : []);
        }
        await loadChats();
        await openChat(res.chat.id);
        playFx(el('tape-glyph'), 'branch');
        clearAsyncActivity('fork', 'FORKED CHAT');
        setStatus('Forked chat', false, 2000);
        if (el('composer-input')) el('composer-input').focus();
        return true;
      } catch (_) {
        clearAsyncActivity('fork', 'FORK FAILED', true);
        setStatus("Couldn't save. Try again.", true, 4000);
        return false;
      }
    });
  }

  function openProjectEditModal(projId) {
    const p = state.projects.find(function (x) { return x.id === projId; });
    const modal = el('project-edit-modal');
    if (!p || !modal) return;
    state.editingProjectId = p.id;
    const nameInp = el('proj-edit-name');
    const descInp = el('proj-edit-desc');
    const sumInp = el('proj-edit-summary');
    if (nameInp) nameInp.value = String(p.name || '');
    if (descInp) descInp.value = String(p.description || '');
    if (sumInp) sumInp.value = String(p.pinned_summary || '');
    modal.hidden = false;
    if (nameInp) nameInp.focus();
  }

  function closeProjectEditModal() {
    state.editingProjectId = null;
    closePixelModal(el('project-edit-modal'));
  }

  function openMemoryEditModal(memId) {
    const m = state.memories.find(function (x) { return x.id === memId; });
    const modal = el('memory-edit-modal');
    if (!m || !modal) return;
    state.editingMemoryId = m.id;
    const titleInp = el('mem-edit-title');
    const contentInp = el('mem-edit-content');
    if (titleInp) titleInp.value = String(m.title || '');
    if (contentInp) contentInp.value = String(m.content || '');
    modal.hidden = false;
    if (titleInp) titleInp.focus();
  }

  function closeMemoryEditModal() {
    state.editingMemoryId = null;
    closePixelModal(el('memory-edit-modal'));
  }

  async function openEpochModal() {
    const cid = state.activeChatId;
    const modal = el('epoch-modal');
    const body = el('epoch-modal-body');
    if (!cid || !modal || !body) return;
    body.innerHTML = '<div class="tier1-empty">Loading compaction epochs…</div>';
    modal.hidden = false;
    try {
      const info = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/compaction');
      state.compactionInfo = info;
      renderEpochBadge();
      const epochs = Array.isArray(info.epochs) ? info.epochs : [];
      if (epochs.length === 0) {
        body.innerHTML = '<div class="tier1-empty">No compaction epochs recorded for this chat yet.</div>';
        return;
      }
      body.innerHTML = epochs.map(function (ep, idx) {
        const items = Array.isArray(ep.items) ? ep.items : [];
        const ops = Array.isArray(ep.ops) ? ep.ops : [];
        const dropped = ops.filter(function (o) {
          const opName = String(o.op || '').toUpperCase();
          return opName === 'DROP' || opName === 'SUPERSEDE';
        });
        const keptHtml = items.length
          ? items.map(function (it) {
              return (
                '<div class="epoch-item kept">' +
                  '<span class="epoch-item-kind">' + R.escHtml(String(it.kind || 'ITEM').toUpperCase()) + '</span>' +
                  '<span class="epoch-item-txt">' + R.escHtml(String(it.text || '')) + '</span>' +
                '</div>'
              );
            }).join('')
          : '<div class="tier1-empty-sm">No kept items.</div>';
        const droppedHtml = dropped.length
          ? dropped.map(function (op) {
              return (
                '<div class="epoch-item dropped">' +
                  '<span class="epoch-item-kind drop">' + R.escHtml(String(op.op || 'DROP').toUpperCase()) + '</span>' +
                  '<span class="epoch-item-txt">' + R.escHtml(String(op.text || op.item_id || '')) + '</span>' +
                '</div>'
              );
            }).join('')
          : '<div class="tier1-empty-sm">No dropped or superseded items.</div>';
        return (
          '<section class="epoch-card">' +
            '<div class="epoch-card-hd">' +
              '<strong>EPOCH #' + (idx + 1) + '</strong>' +
              '<span class="epoch-meta">cut_seq=' + Number(ep.cut_seq || 0) +
                ' · status=' + R.escHtml(String(ep.status || '')) +
                ' · kept=' + items.length +
                ' · overflow=' + Number(ep.overflow_count || 0) +
                ' · taint=' + Number(ep.ctx_taint || 0) + '</span>' +
            '</div>' +
            '<div class="epoch-col-grid">' +
              '<div class="epoch-col"><div class="epoch-col-lbl">KEPT (' + items.length + ')</div>' + keptHtml + '</div>' +
              '<div class="epoch-col"><div class="epoch-col-lbl">DROPPED / SUPERSEDED (' + dropped.length + ')</div>' + droppedHtml + '</div>' +
            '</div>' +
          '</section>'
        );
      }).join('');
    } catch (err) {
      body.innerHTML = '<div class="tier1-empty">Failed to load epochs: ' + R.escHtml(err.message) + '</div>';
    }
  }

  function closeEpochModal() {
    closePixelModal(el('epoch-modal'));
  }

  // ---- Prompt Library (CRUD + cursor-position insert) ----
  async function loadPrompts() {
    try {
      const data = await apiJson('/api/prompts');
      state.promptTemplates = (data && Array.isArray(data.prompts)) ? data.prompts : [];
    } catch (_) {
      state.promptTemplates = [];
    }
    const modal = el('prompts-modal');
    if (modal && !modal.hidden) renderPromptsList();
  }

  function renderPromptsList() {
    const host = el('prompts-list');
    if (!host) return;
    const list = Array.isArray(state.promptTemplates) ? state.promptTemplates : [];
    if (!list.length) {
      host.innerHTML = '<div class="tier1-empty">No prompt templates yet. Click <strong>+ NEW</strong> to create one.</div>';
      return;
    }
    host.innerHTML = list.map(function (tpl) {
      const preview = String(tpl.body || '').replace(/\s+/g, ' ').trim();
      const clipped = preview.length > 140 ? preview.slice(0, 139) + '…' : preview;
      return (
        '<div class="prompt-row" data-prompt-id="' + R.escHtml(tpl.id) + '">' +
          '<div class="prompt-row-info">' +
            '<div class="prompt-row-top">' +
              '<span class="prompt-slug-tag">/' + R.escHtml(tpl.slug) + '</span>' +
              '<span class="prompt-row-title">' + R.escHtml(tpl.title) + '</span>' +
            '</div>' +
            '<div class="prompt-row-preview">' + R.escHtml(clipped) + '</div>' +
          '</div>' +
          '<div class="prompt-row-acts">' +
            '<button type="button" class="cc-btn pin-on" data-prompt-act="insert" data-prompt-id="' + R.escHtml(tpl.id) + '" title="Insert at current cursor position">INSERT</button>' +
            '<button type="button" class="cc-btn" data-prompt-act="edit" data-prompt-id="' + R.escHtml(tpl.id) + '">EDIT</button>' +
            '<button type="button" class="cc-btn" data-prompt-act="delete" data-prompt-id="' + R.escHtml(tpl.id) + '">DEL</button>' +
          '</div>' +
        '</div>'
      );
    }).join('');
  }

  function openPromptEditor(tpl) {
    const form = el('prompts-editor-form');
    if (!form) return;
    state.editingPromptId = tpl ? tpl.id : null;
    const slugInp = el('prompt-slug-input');
    const titleInp = el('prompt-title-input');
    const bodyInp = el('prompt-body-input');
    if (slugInp) slugInp.value = tpl ? String(tpl.slug || '') : '';
    if (titleInp) titleInp.value = tpl ? String(tpl.title || '') : '';
    if (bodyInp) bodyInp.value = tpl ? String(tpl.body || '') : '';
    form.hidden = false;
    if (slugInp) slugInp.focus();
  }

  function closePromptEditor() {
    state.editingPromptId = null;
    const form = el('prompts-editor-form');
    if (form) form.hidden = true;
  }

  function openPromptsModal() {
    const modal = el('prompts-modal');
    if (!modal) return;
    const ta = el('composer-input');
    if (ta) {
      const start = typeof ta.selectionStart === 'number' ? ta.selectionStart : (ta.value || '').length;
      const end = typeof ta.selectionEnd === 'number' ? ta.selectionEnd : start;
      state.savedComposerRange = { start: start, end: end };
    } else {
      state.savedComposerRange = null;
    }
    closePromptEditor();
    renderPromptsList();
    modal.hidden = false;
    loadPrompts();
  }

  function closePromptsModal() {
    closePromptEditor();
    closePixelModal(el('prompts-modal'));
  }

  function insertPromptTemplate(tpl, replaceStart, replaceEnd) {
    const ta = el('composer-input');
    if (!tpl || !ta) return;
    const useStart = typeof replaceStart === 'number'
      ? replaceStart
      : (state.savedComposerRange ? state.savedComposerRange.start : undefined);
    const useEnd = typeof replaceEnd === 'number'
      ? replaceEnd
      : (state.savedComposerRange ? state.savedComposerRange.end : undefined);
    state.savedComposerRange = null;
    insertTextAtCursor(ta, String(tpl.body || ''), useStart, useEnd);
    setStatus('Inserted /' + tpl.slug, false, 1800);
  }

  async function executeRollbackToMessage(cid, msgId, planTok, touchesMemories, triggerBtn) {
    return withPixelBusy(triggerBtn, 'REWINDING…', async function () {
      setAsyncActivity('rewind', { label: 'REWINDING CHAT…', pct: null, state: 'busy' });
      try {
        const resp = await fetch('/api/chats/' + encodeURIComponent(cid) + '/rollback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message_id: msgId, plan: planTok })
        });
        const data = await resp.json().catch(function () { return {}; });
        if (resp.status === 409) {
          clearAsyncActivity('rewind');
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
        clearAsyncActivity('rewind', 'REWOUND CHAT');
        if (cmp) cmp.focus();
        return true;
      } catch (err) {
        clearAsyncActivity('rewind', 'REWIND FAILED', true);
        throw err;
      }
    });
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
    name: 'edit',
    cat: 'CHAT',
    priority: 6.5,
    desc: 'Edit last prompt in-place (keeps prior answer versions)',
    aliases: ['edit-prompt', 'bearbeiten', 'ab'],
    run: function () {
      const lastU = getLastPersistedUserMsg();
      if (!lastU) {
        setStatus('No sent prompt to edit yet.', true, 2500);
        return;
      }
      openLastUserEdit(lastU.id);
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
  function setPersistLiveUi(visible, info) {
    const pill = el('persist-live-pill');
    const btn = el('btn-persist-finish-now');
    if (pill) {
      if (!visible) {
        pill.hidden = true;
        pill.textContent = '';
      } else {
        const elapsed = info && typeof info.elapsed_s === 'number' ? info.elapsed_s : ((state.sendStartMs > 0) ? ((performance.now() - state.sendStartMs) / 1000) : 0);
        const totTok = (info && typeof info.think_tokens === 'number' ? info.think_tokens : Number(state.lastTurnThinkTokens || 0))
          + (info && typeof info.answer_tokens === 'number' ? info.answer_tokens : Number(state.lastTurnAnswerTokens || 0));
        const parts = ['PERSIST', Math.round(elapsed) + 's'];
        if (totTok > 0) parts.push(totTok + ' tok');
        if (info && info.incumbent_ready) parts.push('DRAFT READY');
        pill.textContent = parts.join(' · ');
        pill.hidden = false;
      }
    }
    if (btn) {
      btn.hidden = !visible;
      if (visible) btn.disabled = false;
    }
    renderPersistInlineBars();
    syncPersistUiTimer();
  }

  async function requestPersistFinishNow() {
    if (!state.streaming || !state.activeChatId) return;
    const current = state.messages.find(function (m) { return m && m.id === state.activeStreamMsgId; });
    if (current) current._persist_finish_requested = true;
    renderPersistInlineBars();
    const btn = el('btn-persist-finish-now');
    if (btn) btn.disabled = true;
    try {
      await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/finish-now', {
        method: 'POST',
        body: JSON.stringify({})
      });
      sendEngineControl('close-think');
      setStatus('Fertigstellen angefordert — übernehme beste Antwort…', false, 3500);
    } catch (err) {
      if (btn) btn.disabled = false;
      setStatus('Finish-now fehlgeschlagen: ' + (err && err.message ? err.message : err), true, 3000);
    }
  }

  registerSlashCommand({
    name: 'finish',
    cat: 'LIVE',
    priority: 9.5,
    desc: 'Finish PERSIST turn now with best answer so far',
    aliases: ['finish-now', 'fertig', 'jetzt-fertigstellen'],
    allowWhileStreaming: true,
    run: function () { return requestPersistFinishNow(); }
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
    name: 'theme',
    cat: 'UI',
    priority: 12,
    usage: 'dark|light',
    desc: 'Switch chat theme (dark or light daylight mode)',
    aliases: ['light', 'dark', 'hell', 'dunkel'],
    allowWhileStreaming: true,
    argOptions: function () {
      return [
        { value: 'dark', desc: 'Dark retro CRT reading theme', active: state.chatTheme === 'dark' },
        { value: 'light', desc: 'High-contrast light daylight reading theme', active: state.chatTheme === 'light' }
      ];
    },
    run: function (arg) {
      const a = String(arg || '').trim().toLowerCase();
      if (a === 'light' || a === 'hell') { setChatTheme('light', true); return; }
      if (a === 'dark' || a === 'dunkel') { setChatTheme('dark', true); return; }
      setChatTheme(state.chatTheme === 'light' ? 'dark' : 'light', true);
    }
  });
  registerSlashCommand({
    name: 'focus',
    cat: 'UI',
    priority: 12,
    desc: 'Toggle reading focus mode and hide side rails',
    aliases: ['reading', 'zen', 'breit'],
    allowWhileStreaming: true,
    currentStatus: function () { return state.focusMode ? 'ON ✓' : ''; },
    run: function () { setFocusMode(!state.focusMode, true); }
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
  registerSlashCommand({
    name: 'storage',
    cat: 'UI',
    priority: 12,
    desc: 'Configure SSD archive & database paths',
    aliases: ['pfad', 'speicher', 'archive-path', 'paths'],
    allowWhileStreaming: true,
    run: function () { openSettingsModal('storage'); }
  });
  registerSlashCommand({
    name: 'archive',
    cat: 'CHAT',
    priority: 13,
    desc: 'Pack & shrink this chat .msarc archive on SSD',
    aliases: ['shrink', 'archiv', 'pack'],
    allowWhileStreaming: false,
    run: async function () {
      if (!state.activeChatId) { setStatus('Open a chat first.', true, 2500); return; }
      setStatus('Compressing chat archive…');
      try {
        const r = await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/archive/compact', { method: 'POST' });
        const st = r.archive_stats || {};
        setStatus('Archive updated · ' + fmtBytes(st.raw_bytes || 0) + ' → ' + fmtBytes(st.file_bytes || 0) + ' (-' + (st.saved_pct || 0) + '%)', false, 4000);
        await openChat(state.activeChatId);
      } catch (err) {
        setStatus('Archive failed: ' + err.message, true, 4000);
      }
    }
  });

  // ---- Tool Packs & Mounted Folders Slash Commands ----
  // NOTE: the slash palette test asserts a strict single-match prefix query; keep new command
  // names, aliases, descriptions and argOptions clear of that tested prefix substring.
  const TOOL_PACK_LABELS = { web: 'Web', recall: 'Recall', docs: 'Docs', table: 'SQL', compute: 'Python' };

  function normalizeToolsStatus(data) {
    const packs = { web: false, recall: false, docs: false, table: false, compute: false };
    const d = (data && typeof data === 'object') ? data : {};
    const applyEntry = function (key, val) {
      const k = String(key || '').toLowerCase();
      if (Object.prototype.hasOwnProperty.call(packs, k)) packs[k] = !!val;
    };
    if (Array.isArray(d.packs)) {
      d.packs.forEach(function (p) { applyEntry(p, true); });
    } else if (d.packs && typeof d.packs === 'object') {
      Object.keys(d.packs).forEach(function (k) { applyEntry(k, d.packs[k]); });
    }
    if (Array.isArray(d.active_packs)) {
      d.active_packs.forEach(function (p) { applyEntry(p, true); });
    } else if (d.active_packs && typeof d.active_packs === 'object') {
      Object.keys(d.active_packs).forEach(function (k) { applyEntry(k, d.active_packs[k]); });
    }
    Object.keys(packs).forEach(function (k) {
      if (typeof d[k] === 'boolean') packs[k] = d[k];
    });
    return {
      packs: packs,
      promptVersion: Number(d.prompt_version || 0),
      sandboxVerified: !!d.sandbox_verified,
      reprefillTokens: Number(d.estimated_reprefill_tokens || 0)
    };
  }

  async function slashFolderRun(arg) {
    const cid = state.activeChatId;
    if (!cid) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    const raw = String(arg || '').trim();
    const low = raw.toLowerCase();
    const base = '/api/chats/' + encodeURIComponent(cid) + '/folders';
    if (!raw) {
      openFolderMountModal();
      return;
    }
    try {
      if (low === 'list') {
        await loadMountedFolders(cid);
        const folders = state.mountedFolders;
        if (!folders.length) {
          setStatus('No mounted folders', false, 3000);
          return;
        }
        setStatus('Folders: ' + folders.map(function (f) {
          return f.name + ' (' + f.file_count + (f.file_count === 1 ? ' file' : ' files') + ')';
        }).join(', '), false, 6000);
        return;
      }
      if (low === 'clear') {
        await apiJson(base, {
          method: 'DELETE',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ all: true })
        });
        await loadMountedFolders(cid);
        setStatus('Cleared all mounted folders', false, 2500);
        return;
      }
      await mountFolderWithProgress(raw, { preloadFull: false });
    } catch (err) {
      setStatus('Folder failed: ' + err.message, true, 4000);
    }
  }

  async function slashToolsRun(arg) {
    const cid = state.activeChatId;
    if (!cid) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    const raw = String(arg || '').trim().toLowerCase();
    const base = '/api/chats/' + encodeURIComponent(cid) + '/tools';
    try {
      if (!raw || raw === 'status') {
        const st = normalizeToolsStatus(await apiJson(base));
        const active = Object.keys(st.packs).filter(function (k) { return st.packs[k]; })
          .map(function (k) { return TOOL_PACK_LABELS[k] || k; });
        const parts = [
          'Packs: ' + (active.length ? active.join(', ') : 'none'),
          'prompt v' + (st.promptVersion || '?'),
          'sandbox ' + (st.sandboxVerified ? 'OK' : 'unverified')
        ];
        if (st.reprefillTokens > 0) parts.push('~' + fmtK(st.reprefillTokens) + ' re-prefill');
        setStatus(parts.join(' · '), false, 6000);
        return;
      }
      let pack = '';
      let mode = 'now';
      let enabled = true;
      if (raw === 'python' || raw === 'python-fork') {
        pack = 'compute';
        mode = raw === 'python-fork' ? 'fork' : 'now';
        enabled = true;
      } else if (raw === 'web' || raw === 'table' || raw === 'docs') {
        pack = raw;
        const st = normalizeToolsStatus(await apiJson(base));
        enabled = !st.packs[pack];
      } else {
        setStatus('Usage: /tools status | python | python-fork | web | table | docs', true, 3500);
        return;
      }
      const res = await apiJson(base, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pack: pack, enabled: enabled, mode: mode })
      });
      if (mode === 'fork' && res && res.chat && res.chat.id) {
        await loadChats();
        await openChat(res.chat.id);
        setStatus('Forked chat · ' + (TOOL_PACK_LABELS[pack] || pack) + ' pack ON', false, 3000);
        return;
      }
      if (res && res.chat && state.activeChatId === cid) {
        state.activeChat = Object.assign({}, state.activeChat || {}, res.chat);
        if (res.packs && typeof res.packs === 'object') state.activeChat.active_packs = res.packs;
        renderToolPackBadges();
      }
      setStatus((TOOL_PACK_LABELS[pack] || pack) + ' pack: ' + (enabled ? 'ON' : 'OFF'), false, 2500);
    } catch (err) {
      setStatus('Tools failed: ' + err.message, true, 4000);
    }
  }

  registerSlashCommand({
    name: 'folder',
    usage: '<path>|list|clear',
    cat: 'DOCS',
    priority: 14,
    desc: 'Mount read-only local folder into doc search',
    aliases: ['mount', 'dir', 'ordner'],
    requiresArg: true,
    run: slashFolderRun
  });
  registerSlashCommand({
    name: 'tools',
    usage: '[pack]',
    cat: 'TOOLS',
    priority: 14,
    desc: 'Inspect or toggle chat tool packs (now or fork)',
    aliases: ['packs', 'python', 'sandbox', 'sql'],
    argOptions: function () {
      return [
        { value: 'status', desc: 'Show active tool packs and sandbox state' },
        { value: 'python', desc: 'Enable Python sandbox in this chat now' },
        { value: 'python-fork', desc: 'Enable Python sandbox on a forked chat' },
        { value: 'web', desc: 'Toggle web search pack' },
        { value: 'table', desc: 'Toggle SQL table pack' },
        { value: 'docs', desc: 'Toggle document search pack' }
      ];
    },
    run: slashToolsRun
  });

  async function slashDocsRun() {
    const cid = state.activeChatId;
    if (!cid) {
      setStatus('Open a chat first.', true, 2500);
      return;
    }
    try {
      const data = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/corpus');
      renderCorpusModal(data);
      const t = (data && data.totals) || {};
      setStatus(
        'Corpus: ' + Number(t.docs || 0) + (Number(t.docs || 0) === 1 ? ' doc' : ' docs') +
        ' · ' + Number(t.chunks || 0) + ' chunks · ' + Number(t.blocks_32k || 0) + '×32K · ' +
        fmtBytes(t.bytes || 0),
        false, 4000
      );
    } catch (err) {
      setStatus('Corpus failed: ' + err.message, true, 4000);
    }
  }

  function renderCorpusModal(data) {
    const modal = el('corpus-modal');
    if (!modal) return;
    const d = (data && typeof data === 'object') ? data : {};
    const docs = Array.isArray(d.docs) ? d.docs : [];
    const folders = Array.isArray(d.folders) ? d.folders : [];
    const t = (d.totals && typeof d.totals === 'object') ? d.totals : {};
    if (state.activeChat) {
      state.activeChat.corpus_doc_count = Number(t.docs || 0);
      renderToolPackBadges();
    }
    const totals = el('corpus-totals');
    if (totals) {
      totals.textContent =
        Number(t.docs || 0) + ' docs · ' + Number(t.chunks || 0) + ' chunks · ' +
        Number(t.blocks_32k || 0) + ' 32K blocks · ' + fmtBytes(t.bytes || 0) +
        ' · ' + Number(t.chars || 0) + ' chars · ~' + fmtK(t.est_tokens || 0) + ' tokens';
    }
    const folderBox = el('corpus-folders');
    if (folderBox) {
      const globalCtx = Number(d.ctx_max || (state.engineStatus && state.engineStatus.ctx_max) || 512000);
      folderBox.innerHTML = folders.map(function (f) {
        const fCtx = Number(f.ctx_max || globalCtx);
        const fTok = Number(f.est_tokens || 0);
        const pOn = !!f.preload_full;
        const pCls = 'folder-preload-btn' + (pOn ? ' is-on' : '') + (f.fits_context === false ? ' is-over' : '');
        return (
          '<span class="corpus-folder-chip">' +
            '<span>' + R.escHtml(String(f.name || f.path || '')) + ' (' + Number(f.file_count || 0) + ') · ~' +
            fmtTokenPrecise(fTok) + ' / ' + fmtTokenCap(fCtx) + ' tok</span>' +
            (f.id
              ? ' <button type="button" class="' + pCls + '" data-preload-folder="' + R.escHtml(String(f.id)) + '" data-preload-next="' + (pOn ? '0' : '1') + '">' +
                (pOn ? '[PRELOAD FULL]' : '[SEARCH ONLY]') + '</button>'
              : '') +
          '</span>'
        );
      }).join('');
    }
    const rows = el('corpus-doc-rows');
    if (rows) {
      rows.innerHTML = docs.map(function (doc) {
        return '<tr>' +
          '<td class="corpus-doc-name">' + R.escHtml(String(doc.filename || '')) + '</td>' +
          '<td>' + R.escHtml(String(doc.source || 'attachment')) + '</td>' +
          '<td>' + Number(doc.chunk_count || 0) + '</td>' +
          '<td>' + Number(doc.block_32k_count || 0) + '</td>' +
          '<td>' + fmtBytes(Number(doc.total_bytes || 0)) + '</td>' +
          '<td>~' + fmtK(Number(doc.est_tokens || 0)) + '</td>' +
          '</tr>';
      }).join('');
    }
    const empty = el('corpus-empty');
    if (empty) empty.hidden = docs.length > 0;
    modal.hidden = false;
  }

  function closeCorpusModal() {
    const modal = el('corpus-modal');
    if (modal) modal.hidden = true;
  }

  registerSlashCommand({
    name: 'docs',
    usage: '',
    cat: 'DOCS',
    priority: 14,
    desc: 'List indexed corpus documents & folders',
    aliases: ['corpus', 'index'],
    run: slashDocsRun
  });
  registerSlashCommand({
    name: 'prompts',
    usage: '',
    cat: 'TPL',
    priority: 15,
    desc: 'Open Prompt Library (insert templates at cursor)',
    aliases: ['prompt', 'templates', 'tpl'],
    allowWhileStreaming: true,
    run: function () { openPromptsModal(); }
  });
  registerSlashCommand({
    name: 'jobs',
    usage: '',
    cat: 'QUEUE',
    priority: 16,
    desc: 'Open sequential Job Queue',
    aliases: ['queue'],
    allowWhileStreaming: true,
    run: function () { openJobsModal(); }
  });
  registerSlashCommand({
    name: 'tree',
    usage: '',
    cat: 'BRANCH',
    priority: 17,
    desc: 'Open Branch Tree map',
    aliases: ['branches', 'forks'],
    allowWhileStreaming: true,
    run: function () { openBranchModal('tree'); }
  });
  registerSlashCommand({
    name: 'ab',
    usage: '',
    cat: 'BRANCH',
    priority: 18,
    desc: 'Open multi-variant A/B Comparison runner',
    aliases: ['compare'],
    allowWhileStreaming: true,
    run: function () { openBranchModal('ab'); }
  });
  registerSlashCommand({
    name: 'backup',
    usage: '',
    cat: 'DATA',
    priority: 19,
    desc: 'Open Backup, Restore & Portable Bundle dialog',
    aliases: ['restore', 'bundle', 'export'],
    allowWhileStreaming: true,
    run: function () { openBackupModal(); }
  });
  registerSlashCommand({
    name: 'autocomplete',
    usage: '<mode>',
    cat: 'UI',
    priority: 20,
    desc: 'Set composer autocomplete (local/hybrid/off)',
    aliases: ['ac', 'ghost'],
    requiresArg: true,
    allowWhileStreaming: true,
    currentStatus: function () { return (state.autocompleteMode || 'local').toUpperCase() + ' ✓'; },
    argOptions: function () {
      return [
        { value: 'local', desc: '0% GPU local prefix & n-gram (default)', active: state.autocompleteMode === 'local' },
        { value: 'hybrid', desc: 'Local while typing + idle guest post-turn', active: state.autocompleteMode === 'hybrid' },
        { value: 'off', desc: 'Disable composer ghost-text autocomplete', active: state.autocompleteMode === 'off' }
      ];
    },
    run: function (arg) {
      const val = String(arg || '').trim().toLowerCase();
      if (!['local', 'hybrid', 'off'].includes(val)) {
        setStatus('Usage: /autocomplete local | hybrid | off', true, 3000);
        return;
      }
      return setAutocompleteMode(val, true);
    }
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
      const curHtml = item.curStatus ? '<span class="slash-cur">' + R.escHtml(item.curStatus) + '</span>' : '';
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
          curHtml +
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
    clearGhost();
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
    const caret = typeof ta.selectionStart === 'number' ? ta.selectionStart : raw.length;
    const beforeCaret = raw.slice(0, caret);
    state.slashReplaceRange = null;

    // Support `/<slug>` prompt template palette at the current cursor (anywhere after whitespace or start).
    const inlineSlash = /(?:^|\s)(\/([^\s/]*))$/.exec(beforeCaret);
    if (inlineSlash && (!raw.startsWith('/') || raw.includes('\n') || inlineSlash.index > 0 || beforeCaret !== raw)) {
      const tokenStr = inlineSlash[1];
      const qTpl = inlineSlash[2].toLowerCase();
      const tplStart = caret - tokenStr.length;
      const matches = (state.promptTemplates || []).filter(function (tpl) {
        if (!qTpl) return true;
        return String(tpl.slug || '').toLowerCase().includes(qTpl)
          || String(tpl.title || '').toLowerCase().includes(qTpl);
      });
      if (!matches.length) {
        closeSlashMenu();
        return;
      }
      state.slashReplaceRange = { start: tplStart, end: caret };
      state.slashMode = 'prompt';
      state.slashItems = matches.map(function (tpl) {
        return {
          mode: 'prompt',
          template: tpl,
          label: '/' + tpl.slug,
          usage: '',
          desc: tpl.title || 'Prompt template',
          cat: 'TPL',
          tag: 'TPL',
          tagActive: true
        };
      });
      state.slashActiveIdx = 0;
      renderSlashMenu('PROMPT TEMPLATES');
      return;
    }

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
    const qLow = qCmd.toLowerCase();
    const tplMatches = (state.promptTemplates || []).filter(function (tpl) {
      if (!qLow) return true;
      return String(tpl.slug || '').toLowerCase().includes(qLow)
        || String(tpl.title || '').toLowerCase().includes(qLow);
    });
    if (!allMatches.length && !tplMatches.length) {
      closeSlashMenu();
      return;
    }
    state.slashMode = 'cmd';
    state.slashItems = allMatches.map(function (cmd) {
      let curSt = '';
      if (typeof cmd.currentStatus === 'function') {
        try { curSt = String(cmd.currentStatus() || ''); } catch (_) {}
      } else if (cmd.name === 'theme') {
        curSt = (state.chatTheme || 'dark').toUpperCase() + ' ✓';
      }
      return {
        mode: 'cmd',
        cmd: cmd,
        argValue: '',
        label: '/' + cmd.name,
        usage: cmd.usage || '',
        desc: cmd.desc || '',
        curStatus: curSt,
        cat: cmd.cat,
        tag: cmd.cat,
        tagActive: false
      };
    }).concat(tplMatches.map(function (tpl) {
      return {
        mode: 'prompt',
        template: tpl,
        argValue: '',
        label: '/' + tpl.slug,
        usage: '',
        desc: tpl.title || 'Prompt template',
        curStatus: '',
        cat: 'TPL',
        tag: 'TPL',
        tagActive: true
      };
    }));
    state.slashActiveIdx = 0;
    renderSlashMenu('COMMANDS & TEMPLATES');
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
    if (item.mode === 'prompt' && item.template) {
      const rng = state.slashReplaceRange;
      const start = rng ? rng.start : 0;
      const end = rng ? rng.end : (ta.value || '').length;
      state.slashReplaceRange = null;
      closeSlashMenu();
      insertPromptTemplate(item.template, start, end);
      return;
    }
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
    if (!cmd) {
      const tpl = (state.promptTemplates || []).find(function (t) {
        return String(t.slug || '').toLowerCase() === String(m[1] || '').toLowerCase();
      });
      if (tpl) {
        const ta = el('composer-input');
        insertPromptTemplate(tpl, 0, ta ? (ta.value || '').length : 0);
        return true;
      }
      return false;
    }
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

  function playPersistEarcon(kind) {
    if (!document.hidden) return;
    try {
      if (localStorage.getItem('megaslot_studio_mute_earcons') === '1') return;
    } catch (_) {}
    const freqs = kind === 'incomplete'
      ? [659.25, 659.25]
      : (kind === 'error' ? [392.00, 329.63] : [523.25, 783.99]);
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      let t = ctx.currentTime + 0.01;
      freqs.forEach(function (f, i) {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.value = f;
        const dur = i === freqs.length - 1 ? 0.16 : 0.11;
        g.gain.setValueAtTime(0.001, t);
        g.gain.exponentialRampToValueAtTime(0.07, t + 0.02);
        g.gain.exponentialRampToValueAtTime(0.001, t + dur);
        osc.connect(g);
        g.connect(ctx.destination);
        osc.start(t);
        osc.stop(t + dur + 0.02);
        t += dur + 0.02;
      });
    } catch (_) {}
  }

  function updateCrossWindowSignals(kind, label) {
    const baseTitle = 'MegaSlot Studio';
    const colors = { active: '#28CBF3', done: '#2DD4BF', incomplete: '#F5B041', error: '#FF5C8A', idle: '#39d353' };
    const prefixes = { active: '◐ ', done: '✓ ', incomplete: '◔ ', error: '! ', idle: '' };
    if (kind === 'idle' || (!document.hidden && kind !== 'active')) {
      document.title = baseTitle;
    } else {
      document.title = (prefixes[kind] || '') + (label ? (label + ' · ') : '') + baseTitle;
    }
    const c = colors[kind] || colors.idle;
    let link = document.querySelector('link[rel="icon"]');
    if (!link) {
      link = document.createElement('link');
      link.rel = 'icon';
      document.head.appendChild(link);
    }
    link.href = 'data:image/svg+xml,' + encodeURIComponent(
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" fill="#0d1116"/><rect x="3" y="3" width="10" height="10" fill="' + c + '"/></svg>'
    );
    if (kind === 'done' || kind === 'incomplete' || kind === 'error') {
      playPersistEarcon(kind);
    }
  }

  document.addEventListener('visibilitychange', function () {
    if (!document.hidden && !state.streaming) {
      updateCrossWindowSignals('idle', '');
    }
  });

  function setCrtStatusToast(msg) {
    const node = el('status-msg');
    if (!node) return;
    const text = String(msg || '').trim();
    if (!text) return;
    setStatus(text, false, 3500);
    node.className = 'toast status-evt';
  }

  async function attachToActiveTurn(chatId, activeTurn) {
    if (!chatId || !activeTurn) return;
    const asstId = String(activeTurn.assistant_message_id || ('turn_' + (activeTurn.turn_id || Date.now())));
    let asstMsg = state.messages.find(function (m) { return m && m.id === asstId; });
    let asstNode = null;
    if (asstMsg) {
      asstMsg.content = '';
      asstMsg.reasoning_content = '';
      asstMsg.tool_records = [];
      asstMsg._streaming = true;
      asstMsg._thinkingActive = false;
      asstMsg._error = '';
      state.streamFrozenKeys.delete(asstId);
      const list = el('msg-list');
      asstNode = list ? list.querySelector(msgArticleSelector(asstId)) : null;
      if (asstNode) patchAssistantNode(asstNode, asstMsg);
    } else {
      asstMsg = {
        id: asstId,
        role: 'assistant',
        content: '',
        reasoning_content: '',
        tool_records: [],
        effort_used: activeTurn.effort_used || state.selectedEffort || 'high',
        think_tokens: 0,
        answer_tokens: 0,
        think_ms: 0,
        decode_tps: 0,
        prompt_tokens: 0,
        cached_tokens: 0,
        created_at: activeTurn.started_at || (Date.now() / 1000),
        _streaming: true,
        _thinkingActive: false,
        _error: '',
        _persist_active: false,
        _persist_status: '',
        _incomplete_reason: '',
        _persist_open_items: [],
        _cache_hit_pct: null,
        _persist_finish_requested: false
      };
      state.messages.push(asstMsg);
      asstNode = appendMessageNode(asstMsg);
    }
    state.activeStreamMsgId = asstMsg.id;
    state.activeTurnChatIds.add(String(chatId));
    renderChatList();
    applyAutoScroll();
    setCrtStatusToast('Re-attached to active turn…');
    const lastUser = state.messages.slice().reverse().find(function (m) { return m && m.role === 'user'; }) || { id: '', content: '' };
    const list = el('msg-list');
    const userNode = (list && lastUser.id) ? list.querySelector(msgArticleSelector(lastUser.id)) : null;
    await runChatStream({
      url: '/api/chats/' + encodeURIComponent(chatId) + '/stream?after=0',
      method: 'GET',
      attachMode: true,
      chatId: chatId,
      userMsg: lastUser,
      userNode: userNode,
      asstMsg: asstMsg,
      asstNode: asstNode,
      isEdit: false
    });
  }

  async function runChatStream(opts) {
    const url = opts.url;
    const method = opts.method || 'POST';
    const body = opts.body || null;
    const attachMode = !!opts.attachMode;
    const chatId = opts.chatId;
    const userMsg = opts.userMsg;
    const userNode = opts.userNode;
    const asstMsg = opts.asstMsg;
    const asstNode = opts.asstNode;
    const isEdit = !!opts.isEdit;
    const onPreStreamError = opts.onPreStreamError || null;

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
    if (body && body.max_runtime_s > 0) startRuntimeCountdown(body.max_runtime_s);

    let streamStarted = false;
    try {
      const fetchOpts = {
        method: method,
        headers: method === 'GET'
          ? { 'Accept': 'text/event-stream' }
          : { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        signal: myAbort.signal
      };
      if (method !== 'GET' && body !== null) {
        fetchOpts.body = JSON.stringify(body);
      }
      const resp = await fetch(url, fetchOpts);
      if (myGen !== state.streamGen) return;
      if (attachMode && resp.status === 404) {
        // Turn completed right as we opened the chat — reload transcript cleanly.
        if (state.activeChatId === chatId) openChat(chatId);
        return;
      }
      if (!resp.ok || !resp.body) {
        const errJson = await resp.json().catch(function () { return {}; });
        throw new Error(errJson.error || ('HTTP ' + resp.status));
      }
      streamStarted = true;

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
            if (!attachMode && payload.user_message && userNode) {
              userMsg.id = payload.user_message.id;
              if (payload.user_message.effort_used) userMsg.effort_used = payload.user_message.effort_used;
              userNode.dataset.msgId = userMsg.id;
              userNode.querySelectorAll('[data-msg-id]').forEach(function (n) {
                n.dataset.msgId = userMsg.id;
              });
              userNode.querySelectorAll('.js-msg-rewind').forEach(function (n) {
                n.hidden = false;
              });
              patchUserNode(userNode, userMsg);
              syncLastUserEditButton();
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
            if (payload.persistent) {
              applyPersistProgress(asstMsg, { elapsed_s: 0, think_tokens: 0, answer_tokens: 0 });
              setPersistLiveUi(true, { elapsed_s: 0, think_tokens: 0, answer_tokens: 0 });
            } else {
              asstMsg._persist_active = false;
              setPersistLiveUi(false);
            }
            if (Array.isArray(payload.injected_memory_ids) && payload.injected_memory_ids.length > 0) {
              asstMsg._memcards_injected = payload.injected_memory_ids.length;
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
          } else if (evtName === 'persist_progress') {
            applyPersistProgress(asstMsg, payload || {});
            setPersistLiveUi(true, payload || {});
            const mins = Math.max(0, Math.floor(Number((payload && payload.elapsed_s) || 0) / 60));
            updateCrossWindowSignals('active', mins + 'm · PERSIST');
          } else if (evtName === 'runtime_cap') {
            state.runtimeCapPhase = payload.phase || 'close-think';
            renderRuntimeCountdown();
            setStatus(payload.message || 'MAX RUN reached', true, 5000);
          } else if (evtName === 'status') {
            const stMsg = String((payload && (payload.message || payload.phase)) || '').trim();
            if (stMsg) setCrtStatusToast(stMsg);
          } else if (evtName === 'tool_call') {
            state.activeToolCount++;
            if (!state.activeToolStartMs) state.activeToolStartMs = performance.now();
            state.activeToolProvider = (payload.name === 'chat_recall' || payload.name === 'memory_recall')
              ? 'RECALL'
              : ((payload.name === 'doc_search' || payload.name === 'doc_read_range') ? 'DOCS'
                : (payload.name === 'table_query' ? 'SQL'
                  : (payload.name === 'run_python' ? 'PY' : (payload.provider_label || payload.provider || 'WEB'))));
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
            if (state.lastEffortRef === 'persist') setPersistLiveUi(true, {});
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
          } else if (evtName === 'content_replace') {
            asstMsg.content = String((payload && payload.content) || '');
            state.streamFrozenKeys.delete(asstMsg.id);
            // Trap #1: Clear existing .js-frozen-blocks / .js-tail-block before patching non-empty
            // trimmed replacements so frozen streaming blocks are never duplicated!
            if (asstNode) {
              const fb = asstNode.querySelector('.js-frozen-blocks');
              const tb = asstNode.querySelector('.js-tail-block');
              if (fb) fb.innerHTML = '';
              if (tb) tb.innerHTML = '';
            }
            patchAssistantNow(asstMsg, { meta: false, think: false, tools: false, answer: true });
          } else if (evtName === 'content_delta') {
            if (state.firstDeltaMs === null && state.sendStartMs > 0) {
              state.firstDeltaMs = performance.now() - state.sendStartMs;
            }
            state.ssePhase = 'decoding';
            const wasEmpty = !asstMsg.content;
            const wasThinking = !!asstMsg._thinkingActive;
            asstMsg.content += String(payload.delta || '');
            state.lastTurnAnswerTokens = Math.max(1, Math.round(asstMsg.content.length / 4));
            if (state.lastEffortRef === 'persist') {
              applyPersistProgress(asstMsg, { incumbent_ready: true });
              setPersistLiveUi(true, { incumbent_ready: true });
            }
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
            asstMsg._justCompleted = true;
            if (payload.user_message) {
              Object.assign(userMsg, payload.user_message);
              if (userNode) patchUserNode(userNode, userMsg);
            }
            if (payload.message) {
              Object.assign(asstMsg, payload.message);
            }
            if (typeof payload.memcards_injected === 'number' && payload.memcards_injected > 0) {
              asstMsg._memcards_injected = payload.memcards_injected;
            }
            if (payload.persist_timings && typeof payload.persist_timings === 'object') {
              asstMsg._persist_timings = payload.persist_timings;
            }
            if (payload.version_meta) {
              userMsg.version_meta = payload.version_meta;
              asstMsg.version_meta = payload.version_meta;
            }
            applyDonePersistAndCache(asstMsg, payload);
            if (payload.artifacts_created > 0 && state.activeChatId) {
              loadArtifacts(state.activeChatId, { pulseLed: true });
            }
            if (payload.chat) {
              state.activeChat = Object.assign({}, state.activeChat || {}, payload.chat);
              updateActiveHeader();
            }
            patchAssistantNow(asstMsg);
            syncLastUserEditButton();
            if (asstNode) playFx(asstNode.querySelector('.msg-footer'), 'done-flash');
            setPersistLiveUi(false);
            updateCrossWindowSignals(
              payload.persist_status === 'incomplete' ? 'incomplete' : 'done',
              payload.persist_status === 'incomplete' ? 'Teilstand' : 'Fertig'
            );
            renderEffortControls();
            setChonkSticky('done', 1400);
            const incStatus = (payload.persist_status === 'incomplete')
              ? ('Incomplete (' + (payload.incomplete_reason || 'deadline') + ')'
                + (Array.isArray(payload.persist_open_items) && payload.persist_open_items.length
                  ? (' · ' + payload.persist_open_items.length + ' open')
                  : ''))
              : '';
            setStatus(
              incStatus || (isEdit && payload.version_meta
                ? ('Version ' + payload.version_meta.active_version + ' / ' + payload.version_meta.version_count + ' ready')
                : 'Done'),
              false,
              incStatus ? 4500 : 2200
            );
          } else if (evtName === 'error') {
            asstMsg._persist_active = false;
            setPersistLiveUi(false);
            updateCrossWindowSignals('error', 'Fehler');
            asstMsg._thinkingActive = false;
            asstMsg._streaming = false;
            asstMsg._error = payload.message || payload.error || 'Upstream error';
            if (payload.user_message) {
              Object.assign(userMsg, payload.user_message);
              if (userNode) patchUserNode(userNode, userMsg);
            }
            if (payload.saved_message) {
              Object.assign(asstMsg, payload.saved_message);
            }
            if (payload.version_meta) {
              userMsg.version_meta = payload.version_meta;
              asstMsg.version_meta = payload.version_meta;
            }
            patchAssistantNow(asstMsg);
            syncLastUserEditButton();
            setChonkSticky('error', 1500);
            setStatus('Error: ' + asstMsg._error, true, 5000);
          }
        }
      }
    } catch (err) {
      if (myGen !== state.streamGen) return;
      asstMsg._thinkingActive = false;
      asstMsg._streaming = false;
      if (!streamStarted && typeof onPreStreamError === 'function') {
        onPreStreamError(err);
        setChonkSticky('error', 1500);
        setStatus('Error: ' + String(err.message || err), true, 5000);
      } else {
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
      }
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
        asstMsg._persist_active = false;
        if (asstNode) patchPersistInline(asstNode, asstMsg);
        setPersistLiveUi(false);
        state.activeStreamMsgId = null;
        state.streamAbort = null;
        stopRuntimeCountdown();
        setStreamingUi(false);
        syncLastUserEditButton();
        renderLiveHud();
        if (!state.engineBusy) pollEngineStatus();
        scheduleLivePoll(150);
        loadChats();
        if (state.activeChatId) loadCompactionStatus(state.activeChatId);
        if (!asstMsg._error && !asstMsg._cancelled && state.autocompleteMode === 'hybrid') {
          schedulePostTurnGhostPoll();
        }
      }
    }
  }

  async function sendEditedLastMessage(userMsgId, newContent, newEffort) {
    if (state.streaming || !state.activeChatId || !userMsgId) return;
    const chatId = state.activeChatId;
    const uIdx = state.messages.findIndex(function (m) { return m.id === userMsgId && m.role === 'user'; });
    if (uIdx < 0) return;

    const userMsg = state.messages[uIdx];
    const list = el('msg-list');
    const userNode = list ? list.querySelector('article[data-msg-id="' + String(userMsgId).replace(/"/g, '\\"') + '"]') : null;
    cancelLastUserEdit(true);

    const prevUserSnap = {
      content: userMsg.content,
      effort_used: userMsg.effort_used
    };

    userMsg.content = newContent;
    userMsg.effort_used = newEffort;
    if (userNode) {
      patchUserNode(userNode, userMsg);
      playFx(userNode, 'msg-in');
    }

    let asstMsg = (uIdx + 1 < state.messages.length && state.messages[uIdx + 1].role === 'assistant')
      ? state.messages[uIdx + 1]
      : null;
    let asstNode = null;
    let prevAsstSnap = null;
    let createdPlaceholder = false;

    if (asstMsg) {
      prevAsstSnap = Object.assign({}, asstMsg, {
        tool_records: Array.isArray(asstMsg.tool_records) ? asstMsg.tool_records.slice() : []
      });
      asstMsg.content = '';
      asstMsg.reasoning_content = '';
      asstMsg.tool_records = [];
      asstMsg.effort_used = newEffort;
      asstMsg.think_tokens = 0;
      asstMsg.answer_tokens = 0;
      asstMsg.think_ms = 0;
      asstMsg.tool_ms = 0;
      asstMsg.total_ms = 0;
      asstMsg.decode_tps = 0;
      asstMsg.prompt_tokens = 0;
      asstMsg.cached_tokens = 0;
      asstMsg._streaming = true;
      asstMsg._thinkingActive = false;
      asstMsg._error = '';
      asstMsg._persist_active = false;
      asstMsg._persist_status = '';
      asstMsg._incomplete_reason = '';
      asstMsg._persist_open_items = [];
      asstMsg._cache_hit_pct = null;
      asstMsg._persist_finish_requested = false;
      state.streamFrozenKeys.delete(asstMsg.id);
      state.thinkOpenOverride.delete(asstMsg.id);
      state.thinkFullExpanded.delete(asstMsg.id);
      state.thinkScrollPaused.delete(asstMsg.id);
      state.toolGroupOpenOverride.delete(asstMsg.id);
      state.toolGroupShowAll.delete(asstMsg.id);
      state.toolGroupWheelScroll.delete(asstMsg.id);
      state.toolBodyScrollTop.delete(asstMsg.id);
      asstNode = list ? list.querySelector('article[data-msg-id="' + String(asstMsg.id).replace(/"/g, '\\"') + '"]') : null;
      if (asstNode) {
        const fBox = asstNode.querySelector('.js-frozen-blocks');
        const tBox = asstNode.querySelector('.js-tail-block');
        if (fBox) fBox.innerHTML = '';
        if (tBox) tBox.innerHTML = '';
        patchAssistantNode(asstNode, asstMsg);
      }
    } else {
      createdPlaceholder = true;
      asstMsg = {
        id: 'tmp-asst-' + Date.now(),
        role: 'assistant',
        content: '',
        reasoning_content: '',
        effort_used: newEffort,
        think_tokens: 0,
        answer_tokens: 0,
        think_ms: 0,
        decode_tps: 0,
        prompt_tokens: 0,
        cached_tokens: 0,
        created_at: Date.now() / 1000,
        _streaming: true,
        _thinkingActive: false,
        _error: '',
        _persist_active: false,
        _persist_status: '',
        _incomplete_reason: '',
        _persist_open_items: [],
        _cache_hit_pct: null,
        _persist_finish_requested: false
      };
      state.messages.push(asstMsg);
      asstNode = appendMessageNode(asstMsg);
    }

    state.activeUserMsgId = userMsg.id;
    state.activeStreamMsgId = asstMsg.id;
    state.autoScrollPaused = false;
    renderAutoScrollBtn();
    applyAutoScroll();

    const body = {
      content: newContent,
      effort: newEffort,
      temperature: state.temperature,
      max_runtime_s: Number(state.maxRuntimeS || 0),
      web_mode: state.webMode || 'off',
      client_timezone: (state.ctxPrefs && state.ctxPrefs.timezone) || state.inferredTz || '',
      client_location: (state.ctxPrefs && state.ctxPrefs.location) || state.inferredLocation || ''
    };

    await runChatStream({
      url: '/api/chats/' + encodeURIComponent(chatId) + '/messages/' + encodeURIComponent(userMsgId) + '/edit',
      body: body,
      chatId: chatId,
      userMsg: userMsg,
      userNode: userNode,
      asstMsg: asstMsg,
      asstNode: asstNode,
      isEdit: true,
      onPreStreamError: function () {
        userMsg.content = prevUserSnap.content;
        userMsg.effort_used = prevUserSnap.effort_used;
        if (userNode) patchUserNode(userNode, userMsg);
        if (createdPlaceholder) {
          const rmIdx = state.messages.indexOf(asstMsg);
          if (rmIdx >= 0) state.messages.splice(rmIdx, 1);
          if (asstNode) asstNode.remove();
        } else if (prevAsstSnap) {
          Object.assign(asstMsg, prevAsstSnap);
          asstMsg._streaming = false;
          asstMsg._thinkingActive = false;
          state.streamFrozenKeys.delete(asstMsg.id);
          if (asstNode) patchAssistantNode(asstNode, asstMsg);
        }
        syncLastUserEditButton();
      }
    });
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

    cancelGhostFetch();
    state.ghostDismissedVal = null;
    clearGhost();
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
    state.activeUserMsgId = userMsg.id;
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
      _error: '',
      _persist_active: false,
      _persist_status: '',
      _incomplete_reason: '',
      _persist_open_items: [],
      _cache_hit_pct: null,
      _persist_finish_requested: false
    };
    state.messages.push(asstMsg);
    state.activeStreamMsgId = asstMsg.id;
    const asstNode = appendMessageNode(asstMsg);
    applyAutoScroll();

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

    await runChatStream({
      url: '/api/chats/' + encodeURIComponent(chatId) + '/messages',
      body: body,
      chatId: chatId,
      userMsg: userMsg,
      userNode: userNode,
      asstMsg: asstMsg,
      asstNode: asstNode,
      isEdit: false
    });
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
    // F8: Same-tab CRT Channel-Flip on topbar cross-app links (no new tabs!)
    document.querySelectorAll('a[data-channel-flip="1"]').forEach(function (lnk) {
      lnk.addEventListener('click', function (ev) {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey || ev.button !== 0) return;
        const href = lnk.getAttribute('href');
        if (!href) return;
        ev.preventDefault();
        navigateWithChannelFlip(href);
      });
    });
    const viewPopBtn = el('btn-view-pop');
    if (viewPopBtn) {
      viewPopBtn.addEventListener('click', function (ev) {
        ev.stopPropagation();
        toggleViewPopover();
      });
    }
    const focusBtn = el('btn-focus-toggle');
    if (focusBtn) {
      focusBtn.addEventListener('click', function () {
        setFocusMode(!state.focusMode, true);
        toggleViewPopover(false);
      });
    }
    const focusToolbarBtn = el('btn-focus-toolbar');
    if (focusToolbarBtn) {
      focusToolbarBtn.addEventListener('click', function () { setFocusMode(!state.focusMode, true); });
    }
    const docsBadgeBtn = el('btn-docs-badge');
    if (docsBadgeBtn) docsBadgeBtn.addEventListener('click', function () { slashDocsRun(); });
    const hudCompBtn = el('btn-hud-compact');
    if (hudCompBtn) {
      hudCompBtn.addEventListener('click', function () {
        compactChatById(state.activeChatId);
      });
    }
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
    const chatThemeBtn = el('btn-chat-theme');
    if (chatThemeBtn) {
      chatThemeBtn.addEventListener('click', function () {
        setChatTheme(state.chatTheme === 'light' ? 'dark' : 'light', true);
      });
    }
    const chatThemeSeg = el('settings-chat-theme-seg');
    if (chatThemeSeg) {
      chatThemeSeg.addEventListener('click', function (ev) {
        const b = ev.target.closest('button[data-chat-theme-opt]');
        if (!b) return;
        setChatTheme(b.dataset.chatThemeOpt, true);
      });
    }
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
      const editBtn = ev.target.closest('button[data-proj-edit]');
      if (editBtn) {
        ev.stopPropagation();
        openProjectEditModal(editBtn.dataset.projEdit);
        return;
      }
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
      document.body.classList.toggle('idle-fx-paused', !!document.hidden);
      if (!document.hidden) {
        bumpChonkActivity();
        if (state.streaming || state.engineBusy || state.engineQueued) {
          scheduleLivePoll(50);
        }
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
      const ogCtrl = ev.target.closest('button[data-mem-og]');
      if (ogCtrl) {
        ev.stopPropagation();
        const k = ogCtrl.dataset.memOg;
        if (k === 'read') state.memReadOn = !state.memReadOn;
        else if (k === 'write') state.memWriteMode = state.memWriteMode === 'propose' ? 'off' : 'propose';
        else if (k === 'bind') {
          state.memBinding = state.memBinding === 'strict' ? 'balanced' : (state.memBinding === 'balanced' ? 'fresh' : 'strict');
        }
        renderMemories();
        return;
      }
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
      const bulkBtn = ev.target.closest('button[data-mem-bulk]');
      if (bulkBtn) {
        ev.stopPropagation();
        const bulkAct = bulkBtn.dataset.memBulk;
        const reviewIds = state.memories
          .filter(function (m) { return m.status === 'proposed' || m.status === 'conflict_review'; })
          .map(function (m) { return m.id; });
        if (!reviewIds.length) return;
        bulkBtn.disabled = true;
        try {
          const res = await apiJson('/api/memories/bulk-review', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: bulkAct, ids: reviewIds })
          });
          memAccess('write');
          setStatus(
            (res.processed || 0) + ' Vorschläge ' + (bulkAct === 'approve' ? 'angenommen' : 'abgelehnt'),
            false,
            2500
          );
          await loadMemories();
          await loadProjects();
        } catch (err) {
          bulkBtn.disabled = false;
          setStatus('Bulk-Aktion fehlgeschlagen: ' + err.message, true, 3500);
        }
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
          if (act === 'edit') {
            openMemoryEditModal(mid);
            return;
          }
          if (act === 'soft-hide') {
            if (state.softHiddenMemIds.has(mid)) state.softHiddenMemIds.delete(mid);
            else state.softHiddenMemIds.add(mid);
            renderMemories();
            return;
          }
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
    const finNowBtn = el('btn-persist-finish-now');
    if (finNowBtn) finNowBtn.addEventListener('click', function () { requestPersistFinishNow(); });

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
    const versionCompareModal = el('version-compare-modal');
    const versionCompareClose = el('btn-version-compare-close');
    if (versionCompareClose) versionCompareClose.addEventListener('click', closeVersionCompareModal);
    if (versionCompareModal) {
      versionCompareModal.addEventListener('click', function (ev) {
        if (ev.target === versionCompareModal) closeVersionCompareModal();
      });
    }
    const corpusModal = el('corpus-modal');
    const corpusModalClose = el('btn-corpus-modal-close');
    if (corpusModalClose) corpusModalClose.addEventListener('click', closeCorpusModal);
    if (corpusModal) {
      corpusModal.addEventListener('click', function (ev) {
        if (ev.target === corpusModal) { closeCorpusModal(); return; }
        const preBtn = ev.target.closest('button[data-preload-folder]');
        if (preBtn) {
          toggleFolderPreload(preBtn.dataset.preloadFolder, preBtn.dataset.preloadNext === '1', preBtn);
        }
      });
    }
    const archToggleBtn = el('btn-toggle-archived');
    if (archToggleBtn) {
      archToggleBtn.addEventListener('click', async function () {
        state.showArchived = !state.showArchived;
        archToggleBtn.classList.toggle('pin-on', state.showArchived);
        archToggleBtn.setAttribute('aria-pressed', state.showArchived ? 'true' : 'false');
        archToggleBtn.textContent = state.showArchived ? 'ARCH ✓' : 'ARCH';
        await loadChats();
      });
    }
    const sfxBtn = el('btn-sfx-toggle');
    if (sfxBtn) sfxBtn.addEventListener('click', toggleSfxMute);
    const epochBadge = el('epoch-badge');
    if (epochBadge) {
      epochBadge.addEventListener('click', function () { openEpochModal(); });
    }
    const epochModal = el('epoch-modal');
    const epochClose = el('btn-epoch-modal-close');
    if (epochClose) epochClose.addEventListener('click', closeEpochModal);
    if (epochModal) {
      epochModal.addEventListener('click', function (ev) {
        if (ev.target === epochModal) closeEpochModal();
      });
    }
    // Project Edit Modal
    const projEditModal = el('project-edit-modal');
    const projEditForm = el('project-edit-form');
    const projEditClose = el('btn-proj-edit-close');
    const projEditCancel = el('btn-proj-edit-cancel');
    if (projEditClose) projEditClose.addEventListener('click', closeProjectEditModal);
    if (projEditCancel) projEditCancel.addEventListener('click', closeProjectEditModal);
    if (projEditModal) {
      projEditModal.addEventListener('click', function (ev) {
        if (ev.target === projEditModal) closeProjectEditModal();
      });
    }
    if (projEditForm) {
      projEditForm.addEventListener('submit', async function (ev) {
        ev.preventDefault();
        const pid = state.editingProjectId;
        if (!pid) return;
        const name = (el('proj-edit-name').value || '').trim();
        const description = (el('proj-edit-desc').value || '').trim();
        const pinned_summary = (el('proj-edit-summary').value || '').trim();
        if (!name) return;
        try {
          await apiJson('/api/projects/' + encodeURIComponent(pid), {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: name, description: description, pinned_summary: pinned_summary })
          });
          closeProjectEditModal();
          await loadProjects();
          await loadMemories();
          setStatus('Project updated', false, 2200);
        } catch (err) {
          setStatus('Update project failed: ' + err.message, true, 3500);
        }
      });
    }
    // Memory Edit Modal
    const memEditModal = el('memory-edit-modal');
    const memEditForm = el('memory-edit-form');
    const memEditClose = el('btn-mem-edit-close');
    const memEditCancel = el('btn-mem-edit-cancel');
    if (memEditClose) memEditClose.addEventListener('click', closeMemoryEditModal);
    if (memEditCancel) memEditCancel.addEventListener('click', closeMemoryEditModal);
    if (memEditModal) {
      memEditModal.addEventListener('click', function (ev) {
        if (ev.target === memEditModal) closeMemoryEditModal();
      });
    }
    if (memEditForm) {
      memEditForm.addEventListener('submit', async function (ev) {
        ev.preventDefault();
        const mid = state.editingMemoryId;
        if (!mid) return;
        const title = (el('mem-edit-title').value || '').trim();
        const content = (el('mem-edit-content').value || '').trim();
        if (!title || !content) return;
        try {
          await apiJson('/api/memories/' + encodeURIComponent(mid), {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title: title, content: content })
          });
          closeMemoryEditModal();
          memAccess('write');
          await loadMemories();
          await loadProjects();
          setStatus('Memory updated', false, 2200);
        } catch (err) {
          setStatus('Update memory failed: ' + err.message, true, 3500);
        }
      });
    }
    // Fork Modal
    const forkModal = el('fork-modal');
    const forkForm = el('fork-form');
    const forkCancel = el('btn-fork-cancel');
    const forkClose2 = el('btn-fork-close2');
    if (forkCancel) forkCancel.addEventListener('click', closeForkModal);
    if (forkClose2) forkClose2.addEventListener('click', closeForkModal);
    if (forkModal) {
      forkModal.addEventListener('click', function (ev) {
        if (ev.target === forkModal) closeForkModal();
      });
    }
    if (forkForm) {
      forkForm.addEventListener('submit', function (ev) {
        ev.preventDefault();
        confirmForkChat();
      });
    }
    // Prompt Library Modal
    const promptsBtn = el('btn-prompts-modal');
    if (promptsBtn) promptsBtn.addEventListener('click', openPromptsModal);
    const promptsModal = el('prompts-modal');
    const promptsClose = el('btn-prompts-close');
    const promptNewBtn = el('btn-prompt-new');
    const promptEditCancel = el('btn-prompt-edit-cancel');
    const promptEditorForm = el('prompts-editor-form');
    const promptsList = el('prompts-list');
    if (promptsClose) promptsClose.addEventListener('click', closePromptsModal);
    if (promptNewBtn) promptNewBtn.addEventListener('click', function () { openPromptEditor(null); });
    if (promptEditCancel) promptEditCancel.addEventListener('click', closePromptEditor);
    if (promptsModal) {
      promptsModal.addEventListener('click', function (ev) {
        if (ev.target === promptsModal) closePromptsModal();
      });
    }
    if (promptsList) {
      promptsList.addEventListener('click', async function (ev) {
        const actBtn = ev.target.closest('button[data-prompt-act]');
        if (!actBtn) return;
        const pid = actBtn.dataset.promptId;
        const act = actBtn.dataset.promptAct;
        const tpl = (state.promptTemplates || []).find(function (t) { return t.id === pid; });
        if (act === 'insert' && tpl) {
          closePromptsModal();
          insertPromptTemplate(tpl);
        } else if (act === 'edit' && tpl) {
          openPromptEditor(tpl);
        } else if (act === 'delete' && pid) {
          try {
            await apiJson('/api/prompts/' + encodeURIComponent(pid), { method: 'DELETE' });
            await loadPrompts();
            setStatus('Template deleted', false, 2000);
          } catch (err) {
            setStatus('Delete failed: ' + err.message, true, 3000);
          }
        }
      });
    }
    if (promptEditorForm) {
      promptEditorForm.addEventListener('submit', async function (ev) {
        ev.preventDefault();
        const slug = (el('prompt-slug-input').value || '').trim();
        const title = (el('prompt-title-input').value || '').trim();
        const body = String(el('prompt-body-input').value || '');
        if (!slug || !title || !body.trim()) return;
        try {
          if (state.editingPromptId) {
            await apiJson('/api/prompts/' + encodeURIComponent(state.editingPromptId), {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ slug: slug, title: title, body: body })
            });
            setStatus('Template updated', false, 2000);
          } else {
            await apiJson('/api/prompts', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ slug: slug, title: title, body: body })
            });
            setStatus('Template created', false, 2000);
          }
          closePromptEditor();
          await loadPrompts();
        } catch (err) {
          setStatus('Save template failed: ' + err.message, true, 3500);
        }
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
        } else if (act === 'archive') {
          state.openMenuChatId = null;
          const target = state.chats.find(function (c) { return c.id === id; });
          const nextArch = target ? !target.archived : true;
          try {
            await apiJson('/api/chats/' + encodeURIComponent(id), {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ archived: nextArch })
            });
            await loadChats();
            setStatus(nextArch ? 'Chat archived' : 'Chat restored', false, 2000);
          } catch (err) {
            setStatus('Archive failed: ' + err.message, true, 3500);
          }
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

        const isLightTheme = state.chatTheme === 'light';
        // Card backdrop (matches active Dark / Light chat theme)
        ctx.fillStyle = isLightTheme ? '#ffffff' : '#0d1116';
        ctx.fillRect(0, 0, logicalW, logicalH);

        let curY = margin;
        let bodyIdx = 0;
        ctx.textBaseline = 'middle';
        for (const row of laidRows) {
          const rowFill = isLightTheme
            ? (row.isHead ? '#e2e8f0' : (bodyIdx % 2 === 0 ? '#ffffff' : '#f8fafc'))
            : (row.isHead ? '#1a212a' : (bodyIdx % 2 === 0 ? '#0f141a' : '#131922'));
          if (!row.isHead) bodyIdx++;
          ctx.font = row.isHead ? headFont : bodyFont;
          const textColor = isLightTheme
            ? (row.isHead ? '#0f172a' : '#111827')
            : (row.isHead ? '#9cc6ff' : '#dfe9e5');

          let curX = margin;
          for (let c = 0; c < colCount; c++) {
            const cw = colWidths[c];
            const cell = row.cells[c];
            ctx.fillStyle = rowFill;
            ctx.fillRect(curX, curY, cw, row.h);

            ctx.strokeStyle = isLightTheme ? '#cbd5e1' : '#263240';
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
          card.dataset.userMode = mode;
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
      const scaleDiagBtn = ev.target.closest('button[data-scale-diagram]');
      if (scaleDiagBtn) {
        const card = scaleDiagBtn.closest('.diagram-card');
        if (card && R && typeof R.applyMermaidScaleMode === 'function') {
          const nextMode = card.dataset.scaleMode === 'fit' ? 'readable' : 'fit';
          R.applyMermaidScaleMode(card, nextMode);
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
          clone.setAttribute('width', String(Math.max(640, Math.round(vb[2] * 1.15))));
          clone.setAttribute('height', String(Math.max(300, Math.round(vb[3] * 1.15))));
        }
        const xml = new XMLSerializer().serializeToString(clone);
        const blob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
        const objUrl = URL.createObjectURL(blob);
        const kindLbl = (card.querySelector('.code-lang') && card.querySelector('.code-lang').textContent) || 'DIAGRAM';
        openLightbox(objUrl, kindLbl, true, { panMode: true });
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
          card.classList.remove('is-auto-collapsed');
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

      // Wave 2 (#6): Tap-to-Inspect domain pill before [ALLOW FETCH]
      const inspBtn = ev.target.closest('button[data-inspect-domain]');
      if (inspBtn) {
        const dom = inspBtn.dataset.inspectDomain || '';
        inspBtn.classList.add('inspected');
        inspBtn.textContent = '✓ ' + dom;
        setStatus('Ziel-Domain geprüft: ' + dom, false, 2000);
        return;
      }

      // [ALLOW FETCH] provenance-gate approval for blocked web_fetch URLs
      const approveFetchBtn = ev.target.closest('button[data-approve-fetch-url]');
      if (approveFetchBtn) {
        if (approveFetchBtn.disabled) return; // already approved or approval in flight
        const approveUrl = String(approveFetchBtn.dataset.approveFetchUrl || '');
        const cid = String(approveFetchBtn.dataset.chatId || state.activeChatId || '');
        if (!approveUrl || !cid) return;
        approveFetchBtn.disabled = true;
        apiJson('/api/chats/' + encodeURIComponent(cid) + '/approve-url', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: approveUrl })
        }).then(function () {
          markFetchUrlApprovedForChat(cid, approveUrl);
          approveFetchBtn.textContent = '✓ ALLOWED';
          approveFetchBtn.classList.add('allowed');
          approveFetchBtn.classList.remove('err');
          setStatus('URL approved — retry or continue', false, 3000);
        }).catch(function (err) {
          approveFetchBtn.disabled = false;
          approveFetchBtn.classList.add('err');
          setStatus('Approve failed: ' + err.message, true, 3500);
        });
        return;
      }

      // Dedicated .tool-row toggle & [SAVE MEMCARD]
      const saveToolBtn = ev.target.closest('button[data-save-tool-mem]');
      if (saveToolBtn) {
        const tid = saveToolBtn.dataset.saveToolMem;
        let mid = saveToolBtn.dataset.msgId;
        let msgObj = state.messages.find(function (m) { return m.id === mid; });
        let tr = msgObj && Array.isArray(msgObj.tool_records)
          ? msgObj.tool_records.find(function (x) { return x.id === tid; })
          : null;
        // Fallback if data-msg-id still held the pre-done tmp-... id: match tool record by tid!
        if (!tr) {
          for (let i = state.messages.length - 1; i >= 0; i--) {
            const mCand = state.messages[i];
            if (!mCand || !Array.isArray(mCand.tool_records)) continue;
            const foundTr = mCand.tool_records.find(function (x) { return x.id === tid; });
            if (foundTr) {
              msgObj = mCand;
              mid = mCand.id;
              tr = foundTr;
              break;
            }
          }
        }
        if (!tr) {
          setStatus('Tool-Eintrag nicht gefunden — bitte kurz neu laden.', true, 3000);
          return;
        }
        saveToolBtn.disabled = true;
        saveToolBtn.classList.remove('err');
        saveToolBtn.textContent = '…';
        let srcUrl = (tr.urls && tr.urls[0]) || (tr.arguments && tr.arguments.url) || '';
        let title = (tr.arguments && (tr.arguments.query || tr.arguments.url)) || 'Web Result';
        let text = tr.content || '';
        try {
          const parsed = JSON.parse(text);
          if (parsed && typeof parsed === 'object') {
            const unwrapped = parsed.text || parsed.slice || parsed.markdown || parsed.content
              || (Array.isArray(parsed.results) && parsed.results[0] && (parsed.results[0].markdown || parsed.results[0].text || parsed.results[0].snippet || parsed.results[0].content));
            if (typeof unwrapped === 'string' && unwrapped.trim()) {
              text = unwrapped.trim();
            }
          }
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
          setStatus('Als Memory gespeichert', false, 2000);
          loadMemories();
          loadProjects();
        }).catch(function (err) {
          saveToolBtn.classList.add('err');
          saveToolBtn.textContent = '⚠ BLOCKED';
          saveToolBtn.title = String(err.message || err);
          setStatus('Memory blockiert: ' + String(err.message || err), true, 4500);
          setTimeout(function () { saveToolBtn.disabled = false; }, 1800);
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

      // Expand/collapse grounded photo strip (+N MORE)
      const photoMoreBtn = ev.target.closest('button[data-expand-photos]');
      if (photoMoreBtn) {
        const mid = photoMoreBtn.dataset.expandPhotos;
        if (state.expandedPhotoStrips.has(mid)) state.expandedPhotoStrips.delete(mid);
        else state.expandedPhotoStrips.add(mid);
        const msgObj = state.messages.find(function (m) { return m.id === mid; });
        const art = el('msg-list').querySelector('article[data-msg-id="' + String(mid).replace(/"/g, '\\"') + '"]');
        if (msgObj && art) patchPhotoStrip(art, msgObj);
        return;
      }

      // Sent attachment & grounded photo lightbox & expandable document preview
      const thumbBtn = ev.target.closest('button[data-lightbox-src]');
      if (thumbBtn) {
        openLightbox(thumbBtn.dataset.lightboxSrc, thumbBtn.dataset.lightboxTitle, false, {
          sourceUrl: thumbBtn.dataset.lightboxSource || ''
        });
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

      const compareVersionsBtn = ev.target.closest('button[data-action="compare-versions"]');
      if (compareVersionsBtn) {
        openVersionCompare(compareVersionsBtn.dataset.userMsgId, compareVersionsBtn.dataset.msgId);
        return;
      }

      // Answer version switcher (◄ X / Y ►)
      const verNavBtn = ev.target.closest('button[data-ver-nav]');
      if (verNavBtn) {
        const uid = verNavBtn.dataset.userMsgId;
        const delta = Number(verNavBtn.dataset.verNav || 0);
        if (uid && delta) selectTurnVersion(uid, { delta: delta });
        return;
      }

      // Inline last-user edit effort picker
      const editEffBtn = ev.target.closest('button[data-edit-effort]');
      if (editEffBtn) {
        const effVal = String(editEffBtn.dataset.editEffort || 'high').toLowerCase();
        state.editSelectedEffort = effVal;
        const seg = editEffBtn.closest('.msg-edit-effort-seg');
        if (seg) {
          seg.querySelectorAll('button[data-edit-effort]').forEach(function (b) {
            b.classList.toggle('active', b === editEffBtn);
          });
        }
        return;
      }

      const actBtn = ev.target.closest('button[data-action]');
      if (!actBtn) return;
      const msgId = actBtn.dataset.msgId;
      if (actBtn.dataset.action === 'edit-last') {
        openLastUserEdit(msgId);
        return;
      }
      if (actBtn.dataset.action === 'cancel-edit') {
        cancelLastUserEdit();
        return;
      }
      if (actBtn.dataset.action === 'submit-edit') {
        submitLastUserEdit(msgId);
        return;
      }
      const msg = state.messages.find(function (m) { return m.id === msgId; });
      if (!msg) return;

      if (actBtn.dataset.action === 'finish-persist-now') {
        requestPersistFinishNow();
        return;
      }
      if (actBtn.dataset.action === 'continue-open-items') {
        continuePersistOpenItems(msg);
        return;
      }
      if (actBtn.dataset.action === 'rewind') {
        if (state.streaming || !state.activeChatId) return;
        const cid = state.activeChatId;
        if (state.armedRewind && state.armedRewind.chatId === cid && state.armedRewind.msgId === msgId) {
          const planTok = state.armedRewind.plan;
          const touchesMemories = state.armedRewind.memories > 0 || state.armedRewind.restored > 0;
          disarmRewind();
          executeRollbackToMessage(cid, msgId, planTok, touchesMemories, actBtn).catch(function () {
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

    el('msg-list').addEventListener('keydown', function (ev) {
      const editTa = ev.target.closest('.msg-edit-textarea');
      if (editTa) {
        if (ev.key === 'Escape') {
          ev.preventDefault();
          cancelLastUserEdit();
          return;
        }
        if (ev.key === 'Enter' && (!ev.shiftKey || ev.ctrlKey || ev.metaKey)) {
          ev.preventDefault();
          const box = editTa.closest('.msg-edit-box');
          submitLastUserEdit(box ? box.dataset.msgId : state.editingUserMsgId);
          return;
        }
      }
      const verBtn = ev.target.closest('button[data-ver-nav]');
      if (verBtn && (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight')) {
        ev.preventDefault();
        const uid = verBtn.dataset.userMsgId;
        if (uid) selectTurnVersion(uid, { delta: ev.key === 'ArrowLeft' ? -1 : 1 });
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

    // Scroll pause detection + On-the-Fly Archive Scroll-Up Lazy Decompression!
    const scroller = el('chat-scroll');
    const stickyPromptBar = el('sticky-prompt-bar');
    if (stickyPromptBar) {
      stickyPromptBar.addEventListener('click', function () {
        const userId = stickyPromptBar.dataset.userMsgId || state.stickyPromptUserId;
        if (!userId) return;
        const art = el('msg-list') && el('msg-list').querySelector(msgArticleSelector(userId));
        if (art) art.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }
    scroller.addEventListener('scroll', function () {
      if (scroller.clientHeight <= 0) return;
      scheduleStickyPromptUpdate();
      if (
        scroller.scrollTop <= 240 &&
        state.activeChatId &&
        state.activeChatHasMoreBefore &&
        !state.loadingOlderMessages &&
        !state.streaming
      ) {
        loadOlderMessages();
      }
      if (!state.autoScroll) return;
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

    const loadOlderBtn = el('btn-load-older');
    if (loadOlderBtn) {
      loadOlderBtn.addEventListener('click', function () { loadOlderMessages(); });
    }
    const jumpLatestBtn = el('btn-jump-latest');
    if (jumpLatestBtn) {
      jumpLatestBtn.addEventListener('click', function () {
        if (state.activeChatId) openChat(state.activeChatId);
      });
    }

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
        refreshAllPhotoStrips();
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
    const storageSaveBtn = el('btn-storage-save');
    if (storageSaveBtn) {
      storageSaveBtn.addEventListener('click', function () { saveStorageSettings(); });
    }
    const storageArchiveAllBtn = el('btn-storage-archive-all');
    if (storageArchiveAllBtn) {
      storageArchiveAllBtn.addEventListener('click', function () { archiveAllStorageNow(); });
    }
    const compSeg = el('settings-comp-profile-seg');
    if (compSeg) {
      compSeg.addEventListener('click', function (ev) {
        const b = ev.target.closest('button[data-comp-profile]');
        if (!b) return;
        const prof = b.dataset.compProfile;
        if (!prof) return;
        saveStorageSettings({ compression_profile: prof });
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
    const folderMountBtn = el('btn-folder-mount');
    if (folderMountBtn) {
      folderMountBtn.addEventListener('click', function () { openFolderMountModal(); });
    }
    const folderMountModal = el('folder-mount-modal');
    const folderMountForm = el('folder-mount-form');
    const folderMountClose = el('btn-folder-mount-close');
    const folderMountCancel = el('btn-folder-mount-cancel');
    const folderMountRecents = el('folder-mount-recents');
    if (folderMountClose) folderMountClose.addEventListener('click', closeFolderMountModal);
    if (folderMountCancel) folderMountCancel.addEventListener('click', closeFolderMountModal);
    if (folderMountModal) {
      folderMountModal.addEventListener('click', function (ev) {
        if (ev.target === folderMountModal) closeFolderMountModal();
      });
    }
    if (folderMountRecents) {
      folderMountRecents.addEventListener('click', function (ev) {
        const chip = ev.target.closest('button[data-recent-folder]');
        if (!chip) return;
        const inp = el('folder-mount-path');
        if (inp) {
          inp.value = String(chip.dataset.recentFolder || '');
          inp.focus();
        }
      });
    }
    if (folderMountForm) {
      folderMountForm.addEventListener('submit', function (ev) {
        ev.preventDefault();
        const inp = el('folder-mount-path');
        const pre = el('folder-mount-preload');
        const p = inp ? String(inp.value || '').trim() : '';
        if (!p) {
          if (inp) inp.focus();
          return;
        }
        const wantPreload = !!(pre && pre.checked);
        closeFolderMountModal();
        mountFolderWithProgress(p, { preloadFull: wantPreload });
      });
    }
    const mountedFoldersBar = el('mounted-folders-bar');
    if (mountedFoldersBar) {
      mountedFoldersBar.addEventListener('click', async function (ev) {
        const preBtn = ev.target.closest('button[data-preload-folder]');
        if (preBtn) {
          toggleFolderPreload(preBtn.dataset.preloadFolder, preBtn.dataset.preloadNext === '1', preBtn);
          return;
        }
        const rm = ev.target.closest('button[data-rm-folder]');
        if (!rm) return;
        const cid = state.activeChatId;
        const path = String(rm.dataset.rmFolder || '');
        if (!cid || !path) return;
        rm.disabled = true;
        try {
          await apiJson('/api/chats/' + encodeURIComponent(cid) + '/folders', {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path: path })
          });
          await loadMountedFolders(cid);
          setStatus('Unmounted folder', false, 2200);
        } catch (err) {
          rm.disabled = false;
          setStatus('Unmount failed: ' + err.message, true, 3500);
        }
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
    const lbScaleBtn = el('btn-lightbox-scale');
    const lbBody = el('lightbox-body');
    if (lbScaleBtn && lbBody) {
      lbScaleBtn.addEventListener('click', function () {
        const pan = lbBody.classList.toggle('pan-mode');
        lbScaleBtn.textContent = pan ? 'FIT' : '1:1';
      });
      let dragStart = null;
      lbBody.addEventListener('mousedown', function (ev) {
        if (!lbBody.classList.contains('pan-mode') || ev.button !== 0) return;
        dragStart = { x: ev.clientX, y: ev.clientY, sl: lbBody.scrollLeft, st: lbBody.scrollTop };
        lbBody.classList.add('is-dragging');
      });
      window.addEventListener('mousemove', function (ev) {
        if (!dragStart) return;
        lbBody.scrollLeft = dragStart.sl - (ev.clientX - dragStart.x);
        lbBody.scrollTop = dragStart.st - (ev.clientY - dragStart.y);
      });
      window.addEventListener('mouseup', function () {
        if (!dragStart) return;
        dragStart = null;
        lbBody.classList.remove('is-dragging');
      });
    }
    document.addEventListener('keydown', function (ev) {
      const inEditable = !!(ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'TEXTAREA' || ev.target.tagName === 'SELECT' || ev.target.isContentEditable));
      if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && (ev.key === 'f' || ev.key === 'F')) {
        ev.preventDefault();
        setFocusMode(!state.focusMode, true);
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && (ev.key === 'k' || ev.key === 'K')) {
        ev.preventDefault();
        if (state.focusMode) setFocusMode(false, false);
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
      // Ctrl+Shift+C: Copy last assistant answer
      if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && (ev.key === 'c' || ev.key === 'C')) {
        const lastA = getLastAssistantMsg();
        if (lastA && lastA.content) {
          ev.preventDefault();
          copyText(String(lastA.content)).then(function () { setStatus('Copied last answer', false, 1800); }).catch(function () {});
        }
        return;
      }
      // Alt+ArrowUp / Alt+ArrowDown: jump between messages
      if (ev.altKey && (ev.key === 'ArrowUp' || ev.key === 'ArrowDown')) {
        const blocks = Array.from(document.querySelectorAll('#msg-list .msg-block'));
        const sc = el('chat-scroll');
        if (blocks.length > 0 && sc) {
          ev.preventDefault();
          const scTop = sc.getBoundingClientRect().top + 8;
          let target = null;
          if (ev.key === 'ArrowUp') {
            for (let i = blocks.length - 1; i >= 0; i--) {
              if (blocks[i].getBoundingClientRect().top < scTop - 12) { target = blocks[i]; break; }
            }
            if (!target) target = blocks[0];
          } else {
            for (let i = 0; i < blocks.length; i++) {
              if (blocks[i].getBoundingClientRect().top > scTop + 16) { target = blocks[i]; break; }
            }
            if (!target) target = blocks[blocks.length - 1];
          }
          if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
        return;
      }
      // '[' and ']': toggle left history rail / right telemetry+memory rail (when not typing)
      if (!inEditable && !ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.key === '[' || ev.key === ']')) {
        ev.preventDefault();
        if (ev.key === '[') {
          state.railCollapsed = !state.railCollapsed;
          try { localStorage.setItem(RAIL_KEY, state.railCollapsed ? '1' : '0'); } catch (_) {}
          applyRailState();
        } else {
          state.memCollapsed = !state.memCollapsed;
          state.memExplicitPref = true;
          try { localStorage.setItem(MEM_COLLAPSED_KEY, state.memCollapsed ? '1' : '0'); } catch (_) {}
          applyRailState();
        }
        return;
      }
      if (ev.key === 'Escape') {
        const vp = el('view-popover');
        if (vp && !vp.hidden) { toggleViewPopover(false); return; }
        if (state.slashOpen) { closeSlashMenu(); return; }
        const versionCompareModal = el('version-compare-modal');
        if (versionCompareModal && !versionCompareModal.hidden) { closeVersionCompareModal(); return; }
        if (lb && !lb.hidden) { closeLightbox(); return; }
        const sysM = el('sys-prompt-modal');
        if (sysM && !sysM.hidden) { closeSysPromptModal(); return; }
        const corpM = el('corpus-modal');
        if (corpM && !corpM.hidden) { closeCorpusModal(); return; }
        const prmM = el('prompts-modal');
        if (prmM && !prmM.hidden) { closePromptsModal(); return; }
        const epM = el('epoch-modal');
        if (epM && !epM.hidden) { closeEpochModal(); return; }
        const peM = el('project-edit-modal');
        if (peM && !peM.hidden) { closeProjectEditModal(); return; }
        const meM = el('memory-edit-modal');
        if (meM && !meM.hidden) { closeMemoryEditModal(); return; }
        const fkM = el('fork-modal');
        if (fkM && !fkM.hidden) { closeForkModal(); return; }
        const fldM = el('folder-mount-modal');
        if (fldM && !fldM.hidden) { closeFolderMountModal(); return; }
        const jobsM = el('jobs-modal');
        if (jobsM && !jobsM.hidden) { closeJobsModal(); return; }
        const brM = el('branch-modal');
        if (brM && !brM.hidden) { closeBranchModal(); return; }
        const bakM = el('backup-modal');
        if (bakM && !bakM.hidden) { closeBackupModal(); return; }
        if (mcpModal && !mcpModal.hidden) { mcpModal.hidden = true; return; }
        if (state.focusMode) { setFocusMode(false, true); return; }
        if (state.openMenuChatId || state.armedDeleteId) {
          state.openMenuChatId = null;
          disarmDelete(false);
          renderChatList();
        }
      }
    });
    document.addEventListener('click', function (ev) {
      let dirty = false;
      const vp = el('view-popover');
      if (vp && !vp.hidden && !ev.target.closest('.view-pop-wrap')) {
        toggleViewPopover(false);
      }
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
    const acToggleBtn = el('btn-ac-toggle');
    if (acToggleBtn) {
      acToggleBtn.addEventListener('click', function () {
        const order = ['local', 'hybrid', 'off'];
        const curIdx = order.indexOf(state.autocompleteMode || 'local');
        const nextMode = order[(curIdx + 1) % order.length];
        setAutocompleteMode(nextMode, true);
      });
    }
    const ta = el('composer-input');
    ta.setAttribute('aria-controls', 'slash-menu');
    ta.setAttribute('aria-expanded', 'false');
    ta.addEventListener('compositionstart', function () {
      state.ghostComposing = true;
      cancelGhostFetch();
      clearGhost();
    });
    ta.addEventListener('compositionend', function () {
      state.ghostComposing = false;
      scheduleGhostSuggest();
    });
    ta.addEventListener('input', function () {
      autoResizeComposer();
      saveDraftForChat(state.activeChatId, ta.value, state.pendingAttachments);
      if (state.ghostDismissedVal !== null && state.ghostDismissedVal !== ta.value) {
        state.ghostDismissedVal = null;
      }
      clearGhost();
      updateSlashMenu();
      if (!state.slashOpen) {
        scheduleGhostSuggest();
      } else {
        cancelGhostFetch();
      }
    });
    ta.addEventListener('scroll', syncGhostScroll, { passive: true });
    ta.addEventListener('focus', function () {
      if (state.ghostText && state.ghostInputVal === ta.value) {
        renderGhost();
      } else if (!ta.value && state.autocompleteMode === 'hybrid' && state.activeChatId && !state.streaming) {
        scheduleGhostSuggest({ delayMs: 60, forceMode: 'next' });
      }
    });
    ta.addEventListener('blur', function () {
      clearGhost();
    });
    ['click', 'keyup', 'select'].forEach(function (evName) {
      ta.addEventListener(evName, function () {
        if (!isGhostCaretValid(ta)) {
          clearGhost();
        } else if (state.ghostText && state.ghostInputVal === ta.value && !state.slashOpen) {
          renderGhost();
        }
      });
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
      if (isGhostVisible()) {
        if (ev.key === 'Tab' && !ev.shiftKey && !ev.ctrlKey && !ev.altKey && !ev.metaKey) {
          ev.preventDefault();
          acceptGhostFull();
          return;
        }
        if (ev.key === 'ArrowRight' && ev.ctrlKey && !ev.altKey && !ev.metaKey) {
          ev.preventDefault();
          acceptGhostWord();
          return;
        }
        if (ev.key === 'Escape') {
          ev.preventDefault();
          state.ghostDismissedVal = ta.value;
          clearGhost();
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
    bindTier2AControls();
    bindTier2BControls();
    document.addEventListener('keydown', bumpChonkActivity, { passive: true });
    document.addEventListener('pointerdown', bumpChonkActivity, { passive: true });
  }

  /* ========================================================================
   * Tier 2A: Artifact Sidepanel & Sequential Job Queue
   * ======================================================================== */

  function escText(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatBytesShort(n) {
    const b = Number(n || 0);
    if (b >= 1024 * 1024) return (b / (1024 * 1024)).toFixed(1) + ' MB';
    if (b >= 1024) return (b / 1024).toFixed(1) + ' KB';
    return b + ' B';
  }

  function pulseArtifactLed() {
    const led = el('art-led');
    if (!led) return;
    led.classList.add('g', 'blink');
    setTimeout(function () {
      if (!state.artOpen) led.classList.remove('blink');
    }, 2000);
  }

  function updateArtifactBadges() {
    const cnt = Array.isArray(state.artList) ? state.artList.length : 0;
    const navBadge = el('art-nav-badge');
    const dockCnt = el('art-dock-count');
    if (navBadge) navBadge.textContent = String(cnt);
    if (dockCnt) dockCnt.textContent = String(cnt);
    const btn = el('btn-toggle-artifacts');
    if (btn) btn.classList.toggle('active', !!state.artOpen);
  }

  async function openArtifactDock(focusArtId) {
    const main = el('studio-main');
    const dock = el('artifact-dock');
    if (!main || !dock) return;
    state.artAnimGen++;
    state.artOpen = true;
    main.classList.add('art-open');
    dock.hidden = false;
    updateArtifactBadges();
    playFx(dock, 'dock-in');
    if (state.activeChatId) {
      await loadArtifacts(state.activeChatId, { focusArtId: focusArtId || state.artActiveId });
    }
  }

  async function closeArtifactDock() {
    const main = el('studio-main');
    const dock = el('artifact-dock');
    if (!main || !dock || dock.hidden) return;
    const gen = ++state.artAnimGen;
    state.artOpen = false;
    updateArtifactBadges();
    await playFx(dock, 'dock-out');
    if (gen !== state.artAnimGen) return;
    dock.hidden = true;
    main.classList.remove('art-open');
  }

  async function loadArtifacts(chatId, opts) {
    const o = opts || {};
    if (!chatId) {
      state.artList = [];
      state.artActiveId = null;
      state.artDetail = null;
      state.artVersionData = null;
      updateArtifactBadges();
      renderArtifactTabs();
      renderArtifactBody();
      return;
    }
    try {
      const data = await apiJson('/api/chats/' + encodeURIComponent(chatId) + '/artifacts');
      if (state.activeChatId !== chatId) return;
      state.artList = Array.isArray(data.artifacts) ? data.artifacts : [];
      updateArtifactBadges();
      if (o.pulseLed) pulseArtifactLed();
      if (state.artOpen) {
        const wantId = o.focusArtId || state.artActiveId;
        const found = state.artList.find(function (a) { return a.id === wantId; }) || state.artList[0] || null;
        renderArtifactTabs();
        if (found) {
          await selectArtifact(found.id, { preserveMode: !!o.preserveMode });
        } else {
          state.artActiveId = null;
          state.artDetail = null;
          state.artVersionData = null;
          renderArtifactBody();
        }
      }
    } catch (_) {}
  }

  function renderArtifactTabs() {
    const box = el('art-tabs');
    if (!box) return;
    if (!state.artList.length) {
      box.innerHTML = '';
      return;
    }
    box.innerHTML = state.artList.map(function (a) {
      const active = a.id === state.artActiveId;
      const pinMark = a.pinned ? '★ ' : '';
      const lbl = a.filename || a.title || 'artifact';
      const verTag = a.head_version > 1 ? (' <span class="art-tab-ver">v' + a.head_version + '</span>') : '';
      return '<button type="button" class="art-tab' + (active ? ' active' : '') + '" data-art-id="' + escText(a.id) + '" role="tab">' +
        pinMark + escText(lbl) + verTag + '</button>';
    }).join('');
  }

  async function selectArtifact(artId, opts) {
    const o = opts || {};
    const cid = state.activeChatId;
    if (!cid || !artId) return;
    try {
      const detail = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/artifacts/' + encodeURIComponent(artId));
      if (state.activeChatId !== cid) return;
      state.artActiveId = artId;
      state.artDetail = detail;
      state.artActiveVer = Number(detail.head_version || 1);
      state.artDiffFrom = Math.max(1, state.artActiveVer - 1);
      state.artDiffTo = state.artActiveVer;
      if (!o.preserveMode) state.artMode = 'code';
      renderArtifactTabs();
      populateArtifactMergeSelect();
      await loadArtifactVersion(artId, state.artActiveVer);
    } catch (err) {
      setStatus('Artifact load failed: ' + err.message, true, 3000);
    }
  }

  function populateArtifactMergeSelect() {
    const sel = el('art-merge-select');
    if (!sel) return;
    const others = state.artList.filter(function (a) { return a.id !== state.artActiveId; });
    sel.innerHTML = '<option value="">MERGE…</option>' + others.map(function (a) {
      return '<option value="' + escText(a.id) + '">' + escText(a.filename || a.title) + '</option>';
    }).join('');
    sel.hidden = others.length === 0;
  }

  async function loadArtifactVersion(artId, verNum) {
    const cid = state.activeChatId;
    if (!cid || !artId) return;
    try {
      const vdata = await apiJson(
        '/api/chats/' + encodeURIComponent(cid) + '/artifacts/' + encodeURIComponent(artId) + '/versions/' + Number(verNum)
      );
      if (state.activeChatId !== cid || state.artActiveId !== artId) return;
      state.artActiveVer = Number(vdata.version_num || verNum);
      state.artVersionData = vdata;
      renderArtifactBody();
    } catch (err) {
      setStatus('Artifact version failed: ' + err.message, true, 3000);
    }
  }

  function renderArtifactBody() {
    const empty = el('art-empty');
    const toolbar = el('art-toolbar');
    const foot = el('art-foot');
    const codeWrap = el('art-code-wrap');
    const viewWrap = el('art-view-wrap');
    const diffWrap = el('art-diff-wrap');
    const editWrap = el('art-edit-wrap');
    const detail = state.artDetail;
    const vdata = state.artVersionData;

    if (!detail || !vdata) {
      if (empty) empty.hidden = false;
      if (toolbar) toolbar.hidden = true;
      if (foot) foot.hidden = true;
      if (codeWrap) codeWrap.hidden = true;
      if (viewWrap) viewWrap.hidden = true;
      if (diffWrap) diffWrap.hidden = true;
      if (editWrap) editWrap.hidden = true;
      return;
    }
    if (empty) empty.hidden = true;
    if (toolbar) toolbar.hidden = false;
    if (foot) foot.hidden = false;

    const headV = Number(detail.head_version || 1);
    const curV = Number(state.artActiveVer || headV);
    const verLbl = el('art-ver-label');
    if (verLbl) verLbl.textContent = 'v' + curV + '/' + headV;
    const prevBtn = el('btn-art-ver-prev');
    const nextBtn = el('btn-art-ver-next');
    if (prevBtn) prevBtn.disabled = curV <= 1;
    if (nextBtn) nextBtn.disabled = curV >= headV;

    const pinBtn = el('btn-art-pin');
    if (pinBtn) {
      pinBtn.textContent = detail.pinned ? '★ PIN' : 'PIN';
      pinBtn.classList.toggle('pin-on', !!detail.pinned);
    }

    const taintBadge = el('art-taint-badge');
    const taintVal = Number(vdata.taint || 0);
    if (taintBadge) {
      taintBadge.hidden = taintVal < 3;
      if (taintVal >= 3) taintBadge.textContent = taintVal >= 4 ? 'WEB T4' : 'DOC T3';
    }

    const modeSeg = document.querySelectorAll('.art-mode-seg button[data-art-mode]');
    modeSeg.forEach(function (b) { b.classList.toggle('active', b.dataset.artMode === state.artMode); });

    if (codeWrap) codeWrap.hidden = state.artMode !== 'code';
    if (viewWrap) viewWrap.hidden = state.artMode !== 'view';
    if (diffWrap) diffWrap.hidden = state.artMode !== 'diff';
    if (editWrap) editWrap.hidden = state.artMode !== 'edit';

    const text = String(vdata.content_text || '');
    const lang = String(vdata.lang || '').toLowerCase();
    const kind = String(vdata.kind || 'code');

    if (state.artMode === 'code') {
      const codeEl = el('art-code-el');
      if (codeEl) {
        if (vdata.source_kind === 'file' && !text) {
          codeEl.className = '';
          codeEl.textContent = '[Binary/Generated file: ' + (vdata.filename || detail.title) + ' · ' + formatBytesShort(vdata.size_bytes) + ']\nUse SAVE to download.';
        } else if (window.hljs && text.length <= 200 * 1024 && lang && window.hljs.getLanguage && window.hljs.getLanguage(lang)) {
          try {
            codeEl.className = 'hljs language-' + lang;
            codeEl.innerHTML = window.hljs.highlight(text, { language: lang }).value;
          } catch (_) {
            codeEl.className = '';
            codeEl.textContent = text;
          }
        } else {
          // Above 200 KB (or unknown lang): strictly plain text for speed & safety.
          codeEl.className = '';
          codeEl.textContent = text;
        }
      }
    } else if (state.artMode === 'view') {
      if (viewWrap) {
        // Security invariant: HTML and SVG are NEVER rendered as live DOM — always source text!
        const isUnsafeMarkup = lang === 'html' || lang === 'htm' || lang === 'svg' || lang === 'xml';
        if (!isUnsafeMarkup && (lang === 'md' || lang === 'markdown') && window.MegaSlotRender && typeof window.MegaSlotRender.renderInto === 'function') {
          window.MegaSlotRender.renderInto(viewWrap, text, { finalize: true });
        } else {
          viewWrap.innerHTML = '';
          const pre = document.createElement('pre');
          pre.className = 'art-pre';
          pre.textContent = isUnsafeMarkup ? ('[SOURCE ONLY — HTML/SVG SANDBOXED]\n' + text) : (kind === 'file' && !text ? '[Use SAVE to download file]' : text);
          viewWrap.appendChild(pre);
        }
      }
    } else if (state.artMode === 'diff') {
      populateDiffSelects();
      loadArtifactDiff();
    } else if (state.artMode === 'edit') {
      const ta = el('art-edit-textarea');
      if (ta) ta.value = text;
      const hint = el('art-edit-hint');
      if (hint) hint.textContent = 'Base v' + headV + (taintVal >= 3 ? (' · inherits taint T' + taintVal) : '');
    }

    const metaLine = el('art-meta-line');
    if (metaLine) {
      const src = String(vdata.source_kind || 'fence').toUpperCase();
      metaLine.textContent = '● ' + src + ' · ' + formatBytesShort(vdata.size_bytes) + (lang ? (' · ' + lang.toUpperCase()) : '');
    }
    const editBtn = el('btn-art-edit');
    if (editBtn) editBtn.disabled = vdata.source_kind === 'file';
  }

  function populateDiffSelects() {
    const detail = state.artDetail;
    const selF = el('art-diff-from');
    const selT = el('art-diff-to');
    if (!detail || !selF || !selT) return;
    const vers = Array.isArray(detail.versions) ? detail.versions : [];
    const opts = vers.map(function (v) {
      return '<option value="' + v.version_num + '">v' + v.version_num + '</option>';
    }).join('');
    selF.innerHTML = opts;
    selT.innerHTML = opts;
    selF.value = String(state.artDiffFrom || 1);
    selT.value = String(state.artDiffTo || detail.head_version || 1);
  }

  async function loadArtifactDiff() {
    const cid = state.activeChatId;
    const aid = state.artActiveId;
    const box = el('art-diff-lines');
    const stats = el('art-diff-stats');
    if (!cid || !aid || !box) return;
    box.innerHTML = '<div class="art-diff-loading">' + PX_SPIN_HTML + '<span>Loading diff…</span></div>';
    try {
      const data = await apiJson(
        '/api/chats/' + encodeURIComponent(cid) + '/artifacts/' + encodeURIComponent(aid) +
        '/diff?from=' + Number(state.artDiffFrom) + '&to=' + Number(state.artDiffTo)
      );
      if (stats) stats.textContent = '+' + data.added + ' / -' + data.deleted;
      const lines = Array.isArray(data.lines) ? data.lines : [];
      if (!lines.length) {
        box.innerHTML = '<div class="art-empty">No differences between v' + state.artDiffFrom + ' and v' + state.artDiffTo + '.</div>';
        return;
      }
      box.innerHTML = lines.map(function (ln) {
        const op = ln.op || 'equal';
        const sym = op === 'add' ? '+' : (op === 'del' ? '-' : (op === 'hunk' ? '@' : ' '));
        const ol = ln.old_line != null ? ln.old_line : '';
        const nl = ln.new_line != null ? ln.new_line : '';
        return '<div class="art-diff-row op-' + escText(op) + '">' +
          '<span class="art-diff-ln">' + escText(ol) + '</span>' +
          '<span class="art-diff-ln">' + escText(nl) + '</span>' +
          '<span class="art-diff-sym">' + sym + '</span>' +
          '<span class="art-diff-txt">' + escText(ln.text) + '</span></div>';
      }).join('');
    } catch (err) {
      if (stats) stats.textContent = '';
      box.textContent = 'Diff error: ' + err.message;
    }
  }

  async function saveArtifactEdit() {
    const cid = state.activeChatId;
    const aid = state.artActiveId;
    const detail = state.artDetail;
    const ta = el('art-edit-textarea');
    if (!cid || !aid || !detail || !ta) return;
    return withPixelBusy(el('btn-art-edit-save'), 'SAVING…', async function () {
      try {
        const created = await apiJson(
          '/api/chats/' + encodeURIComponent(cid) + '/artifacts/' + encodeURIComponent(aid) + '/versions',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              base_version: Number(detail.head_version || 1),
              content_text: ta.value
            })
          }
        );
        await loadArtifacts(cid, { focusArtId: aid });
        state.artMode = 'code';
        if (created && created.version_num) {
          state.artActiveVer = Number(created.version_num);
          await loadArtifactVersion(aid, state.artActiveVer);
          playFx(el('art-ver-label'), 'stamp');
        }
        setStatus('Saved artifact v' + created.version_num, false, 2000);
      } catch (err) {
        setStatus('Edit save failed: ' + err.message, true, 4000);
      }
    });
  }

  async function promoteArtifactToDraft() {
    const cid = state.activeChatId;
    const aid = state.artActiveId;
    if (!cid || !aid) return;
    try {
      const att = await apiJson(
        '/api/chats/' + encodeURIComponent(cid) + '/artifacts/' + encodeURIComponent(aid) + '/to-draft',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ version_num: Number(state.artActiveVer || 1) })
        }
      );
      state.pendingAttachments.push(att);
      renderPendingAttachments();
      saveDraftForChat(cid, (el('composer-input') || {}).value || '', state.pendingAttachments);
      setStatus('Attached ' + (att.filename || 'artifact') + ' to composer', false, 2200);
    } catch (err) {
      setStatus('To-draft failed: ' + err.message, true, 3500);
    }
  }

  async function pinMessageFence(msgId, fenceIdx, openAfter) {
    const cid = state.activeChatId;
    if (!cid || !msgId) return;
    try {
      const art = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/artifacts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message_id: msgId, fence_idx: Number(fenceIdx || 0) })
      });
      await loadArtifacts(cid, { focusArtId: art.id, pulseLed: !openAfter });
      if (openAfter) await openArtifactDock(art.id);
      else setStatus('Pinned artifact: ' + (art.title || 'snippet'), false, 2000);
    } catch (err) {
      setStatus('Pin failed: ' + err.message, true, 3500);
    }
  }

  // Inject [PIN] and [PANEL ▸] buttons post-sanitization without touching render.js!
  function decorateArtifactButtons(msgNode, msg) {
    if (!msgNode || !msg || msg.role !== 'assistant' || !msg.id) return;
    const cards = msgNode.querySelectorAll('.code-card, .diagram-card');
    cards.forEach(function (card, idx) {
      const actions = card.querySelector('.code-actions');
      if (!actions) return;
      card.dataset.artFenceIdx = String(idx);
      card.dataset.artMsgId = String(msg.id);
      if (!actions.querySelector('.js-art-pin-btn')) {
        const pinB = document.createElement('button');
        pinB.type = 'button';
        pinB.className = 'code-btn js-art-pin-btn';
        pinB.textContent = '[PIN]';
        pinB.title = 'Pin block to Artifacts';
        actions.appendChild(pinB);
      }
      if (!actions.querySelector('.js-art-panel-btn')) {
        const panB = document.createElement('button');
        panB.type = 'button';
        panB.className = 'code-btn js-art-panel-btn';
        panB.textContent = '[PANEL ▸]';
        panB.title = 'Open block in Artifacts sidepanel';
        actions.appendChild(panB);
      }
    });
  }

  // ---- Job Queue ----
  function updateJobsBadges() {
    const jobs = Array.isArray(state.jobsList) ? state.jobsList : [];
    const activeCnt = jobs.filter(function (j) { return j.state === 'running' || j.state === 'queued'; }).length;
    const running = jobs.some(function (j) { return j.state === 'running'; });
    const hasErr = jobs.some(function (j) { return j.state === 'failed' || j.state === 'blocked'; });
    const hasOpen = jobs.some(function (j) { return j.state === 'incomplete' || j.state === 'interrupted'; });
    const badge = el('jobs-nav-badge');
    if (badge) badge.textContent = String(activeCnt);
    const led = el('jobs-led');
    const mLed = el('jobs-modal-led');
    [led, mLed].forEach(function (l) {
      if (!l) return;
      l.className = 'led';
      if (running) l.classList.add('g', 'blink');
      else if (hasErr) l.classList.add('r');
      else if (hasOpen) l.classList.add('a');
    });
    const pill = el('jobs-summary-pill');
    if (pill) {
      if (state.jobsSettings && state.jobsSettings.paused) pill.textContent = 'PAUSED · ' + activeCnt;
      else if (running) pill.textContent = 'RUNNING · ' + activeCnt;
      else pill.textContent = activeCnt ? ('QUEUED · ' + activeCnt) : 'IDLE';
    }
    const pauseBtn = el('btn-jobs-pause');
    if (pauseBtn) {
      pauseBtn.textContent = (state.jobsSettings && state.jobsSettings.paused) ? 'RESUME' : 'PAUSE';
      pauseBtn.className = 'ctl-btn ' + ((state.jobsSettings && state.jobsSettings.paused) ? 'ok' : 'neutral');
    }
  }

  async function loadJobs(syncInputs) {
    try {
      const data = await apiJson('/api/jobs');
      state.jobsList = Array.isArray(data.jobs) ? data.jobs : [];
      state.jobsSettings = data.settings || state.jobsSettings;
      state.jobsRev = Number(data.rev || (state.jobsSettings && state.jobsSettings.rev) || 0);
      if (syncInputs) {
        const ws = el('jobs-win-start');
        const we = el('jobs-win-end');
        if (ws) ws.value = state.jobsSettings.window_start || '';
        if (we) we.value = state.jobsSettings.window_end || '';
      }
      updateJobsBadges();
      renderJobsList();
    } catch (_) {}
  }

  function renderJobsList() {
    const box = el('jobs-list');
    if (!box) return;
    const jobs = state.jobsList || [];
    if (!jobs.length) {
      box.innerHTML = '<div class="tier1-empty">No queued jobs.</div>';
      return;
    }
    const stateLabels = {
      running: ['g blink', 'RUN'],
      queued: ['', 'WAIT'],
      done: ['g', 'DONE'],
      incomplete: ['a', 'OPEN'],
      interrupted: ['a', 'INT'],
      failed: ['r', 'FAIL'],
      blocked: ['r', 'BLKD'],
      cancelled: ['', 'CNCL']
    };
    box.innerHTML = jobs.map(function (j, idx) {
      const stInfo = stateLabels[j.state] || ['', j.state.toUpperCase()];
      const spec = j.spec || {};
      const eff = String(spec.effort || 'high').toUpperCase();
      const preview = String(spec.content || '').replace(/\s+/g, ' ').slice(0, 96);
      const coldBadge = j.cold_warning ? '<span class="job-cold-badge">⚠COLD</span>' : '';
      const errLine = j.error ? ('<div class="job-err-line">' + escText(j.error) + '</div>') : '';
      const openInfo = (Array.isArray(j.open_items) && j.open_items.length)
        ? ('<div class="job-prompt-preview">' + j.open_items.length + ' open item(s)</div>') : '';
      const acts = [];
      if (j.state === 'queued') {
        acts.push('<button type="button" class="cc-btn" data-job-move="up" data-job-id="' + escText(j.id) + '" title="Move up">▲</button>');
        acts.push('<button type="button" class="cc-btn" data-job-move="down" data-job-id="' + escText(j.id) + '" title="Move down">▼</button>');
      }
      if (j.state === 'incomplete' || j.state === 'interrupted') {
        acts.push('<button type="button" class="cc-btn pin-on" data-job-act="continue" data-job-id="' + escText(j.id) + '">CONTINUE</button>');
        acts.push('<button type="button" class="cc-btn" data-job-act="dismiss" data-job-id="' + escText(j.id) + '">DISMISS</button>');
      }
      if (j.state === 'failed' || j.state === 'blocked' || j.state === 'cancelled') {
        acts.push('<button type="button" class="cc-btn" data-job-act="retry" data-job-id="' + escText(j.id) + '">RETRY</button>');
      }
      if (j.state === 'queued' || j.state === 'running') {
        acts.push('<button type="button" class="cc-btn danger" data-job-act="cancel" data-job-id="' + escText(j.id) + '">[■]</button>');
      }
      return '<div class="job-row state-' + escText(j.state) + '" data-job-row="' + escText(j.id) + '">' +
        '<span class="job-state-tag"><span class="led ' + stInfo[0] + '"></span>' + stInfo[1] + '</span>' +
        '<div class="job-main">' +
          '<div class="job-title-line"><span>' + String(idx + 1).padStart(2, '0') + ' ' + escText(j.chat_title || 'Chat') + '</span>' +
          '<span class="job-eff-badge">' + escText(eff) + '</span>' + coldBadge + '</div>' +
          '<div class="job-prompt-preview">' + escText(preview) + '</div>' +
          openInfo + errLine +
        '</div>' +
        '<div class="job-actions">' + acts.join('') + '</div>' +
      '</div>';
    }).join('');
  }

  async function openJobsModal() {
    const modal = el('jobs-modal');
    if (!modal) return;
    modal.hidden = false;
    await loadJobs(true);
    clearInterval(state.jobsPollTimer);
    state.jobsPollTimer = setInterval(function () {
      if (modal.hidden) {
        clearInterval(state.jobsPollTimer);
        state.jobsPollTimer = null;
        return;
      }
      loadJobs(false);
    }, 2000);
  }

  function closeJobsModal() {
    clearInterval(state.jobsPollTimer);
    state.jobsPollTimer = null;
    closePixelModal(el('jobs-modal'));
  }

  async function enqueueJobFromComposer() {
    const ta = el('composer-input');
    const content = ta ? ta.value.trim() : '';
    const attIds = state.pendingAttachments.map(function (a) { return a.id; }).filter(Boolean);
    if (!content && !attIds.length) {
      openJobsModal();
      return;
    }
    let cid = state.activeChatId;
    if (!cid) {
      const created = await apiJson('/api/chats', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
      cid = created.id;
      await loadChats();
      await openChat(cid);
    }
    try {
      const job = await apiJson('/api/chats/' + encodeURIComponent(cid) + '/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          content: content,
          attachment_ids: attIds,
          effort: state.selectedEffort || 'high',
          temperature: state.temperature,
          max_runtime_s: state.maxRuntimeS || 0,
          web_mode: state.webMode || 'off',
          priority: 'background'
        })
      });
      if (ta) { ta.value = ''; autoResizeComposer(); }
      state.pendingAttachments = [];
      renderPendingAttachments();
      saveDraftForChat(cid, '', []);
      await loadJobs(false);
      playFx(el('btn-open-jobs'), 'stamp');
      setStatus('Queued job #' + job.position, false, 2200);
    } catch (err) {
      setStatus('Queue failed: ' + err.message, true, 3500);
    }
  }

  async function moveQueuedJob(jobId, dir) {
    const queued = (state.jobsList || []).filter(function (j) { return j.state === 'queued'; });
    const idx = queued.findIndex(function (j) { return j.id === jobId; });
    if (idx < 0) return;
    const swapIdx = dir === 'up' ? idx - 1 : idx + 1;
    if (swapIdx < 0 || swapIdx >= queued.length) return;
    const ids = queued.map(function (j) { return j.id; });
    const tmp = ids[idx];
    ids[idx] = ids[swapIdx];
    ids[swapIdx] = tmp;
    try {
      const res = await apiJson('/api/jobs/reorder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ordered_ids: ids, rev: state.jobsRev })
      });
      state.jobsList = res.jobs || [];
      state.jobsSettings = res.settings || state.jobsSettings;
      state.jobsRev = Number(res.rev || 0);
      updateJobsBadges();
      renderJobsList();
    } catch (err) {
      setStatus('Reorder conflict: ' + err.message, true, 3500);
      await loadJobs(false);
    }
  }

  function bindTier2AControls() {
    const artToggle = el('btn-toggle-artifacts');
    if (artToggle) {
      artToggle.addEventListener('click', function () {
        if (state.artOpen) closeArtifactDock();
        else openArtifactDock();
      });
    }
    const artClose = el('btn-art-close');
    if (artClose) artClose.addEventListener('click', closeArtifactDock);

    const artTabs = el('art-tabs');
    if (artTabs) {
      artTabs.addEventListener('click', function (ev) {
        const btn = ev.target.closest('button[data-art-id]');
        if (btn) selectArtifact(btn.dataset.artId);
      });
    }
    const verPrev = el('btn-art-ver-prev');
    if (verPrev) {
      verPrev.addEventListener('click', function () {
        if (state.artActiveId && state.artActiveVer > 1) loadArtifactVersion(state.artActiveId, state.artActiveVer - 1);
      });
    }
    const verNext = el('btn-art-ver-next');
    if (verNext) {
      verNext.addEventListener('click', function () {
        const headV = state.artDetail ? Number(state.artDetail.head_version || 1) : 1;
        if (state.artActiveId && state.artActiveVer < headV) loadArtifactVersion(state.artActiveId, state.artActiveVer + 1);
      });
    }
    document.querySelectorAll('.art-mode-seg button[data-art-mode]').forEach(function (b) {
      b.addEventListener('click', function () {
        state.artMode = b.dataset.artMode || 'code';
        renderArtifactBody();
      });
    });
    const diffF = el('art-diff-from');
    const diffT = el('art-diff-to');
    if (diffF) diffF.addEventListener('change', function () { state.artDiffFrom = Number(diffF.value); loadArtifactDiff(); });
    if (diffT) diffT.addEventListener('change', function () { state.artDiffTo = Number(diffT.value); loadArtifactDiff(); });

    const pinBtn = el('btn-art-pin');
    if (pinBtn) {
      pinBtn.addEventListener('click', async function () {
        if (!state.activeChatId || !state.artActiveId || !state.artDetail) return;
        const nextPin = !state.artDetail.pinned;
        try {
          await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/artifacts/' + encodeURIComponent(state.artActiveId), {
            method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pinned: nextPin })
          });
          await loadArtifacts(state.activeChatId, { focusArtId: state.artActiveId, preserveMode: true });
        } catch (err) {
          setStatus('Pin toggle failed: ' + err.message, true, 3000);
        }
      });
    }
    const mergeSel = el('art-merge-select');
    if (mergeSel) {
      mergeSel.addEventListener('change', async function () {
        const dst = mergeSel.value;
        mergeSel.value = '';
        if (!dst || !state.activeChatId || !state.artActiveId) return;
        try {
          await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/artifacts/' + encodeURIComponent(state.artActiveId), {
            method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ merge_into_id: dst })
          });
          await loadArtifacts(state.activeChatId, { focusArtId: dst });
          setStatus('Merged artifact versions', false, 2000);
        } catch (err) {
          setStatus('Merge failed: ' + err.message, true, 3000);
        }
      });
    }
    const delBtn = el('btn-art-delete');
    if (delBtn) {
      delBtn.addEventListener('click', async function () {
        if (!state.activeChatId || !state.artActiveId) return;
        try {
          await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/artifacts/' + encodeURIComponent(state.artActiveId), { method: 'DELETE' });
          state.artActiveId = null;
          await loadArtifacts(state.activeChatId);
          setStatus('Deleted artifact', false, 1800);
        } catch (err) {
          setStatus('Delete failed: ' + err.message, true, 3000);
        }
      });
    }
    const copyArtBtn = el('btn-art-copy');
    if (copyArtBtn) {
      copyArtBtn.addEventListener('click', function () {
        const txt = state.artVersionData ? String(state.artVersionData.content_text || '') : '';
        copyWithFeedback(copyArtBtn, txt, 'COPY');
      });
    }
    const saveArtBtn = el('btn-art-save');
    if (saveArtBtn) {
      saveArtBtn.addEventListener('click', function () {
        if (!state.activeChatId || !state.artActiveId) return;
        const url = '/api/chats/' + encodeURIComponent(state.activeChatId) + '/artifacts/' +
          encodeURIComponent(state.artActiveId) + '/versions/' + Number(state.artActiveVer || 1) + '/raw';
        const a = document.createElement('a');
        a.href = url;
        a.download = '';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      });
    }
    const editArtBtn = el('btn-art-edit');
    if (editArtBtn) editArtBtn.addEventListener('click', function () { state.artMode = 'edit'; renderArtifactBody(); });
    const editCancelBtn = el('btn-art-edit-cancel');
    if (editCancelBtn) editCancelBtn.addEventListener('click', function () { state.artMode = 'code'; renderArtifactBody(); });
    const editSaveBtn = el('btn-art-edit-save');
    if (editSaveBtn) editSaveBtn.addEventListener('click', saveArtifactEdit);
    const toDraftBtn = el('btn-art-to-draft');
    if (toDraftBtn) toDraftBtn.addEventListener('click', promoteArtifactToDraft);

    // Delegated [PIN] and [PANEL ▸] clicks inside transcript code/diagram cards
    const msgList = el('msg-list');
    if (msgList) {
      msgList.addEventListener('click', function (ev) {
        const pinC = ev.target.closest('.js-art-pin-btn');
        if (pinC) {
          const card = pinC.closest('.code-card, .diagram-card');
          if (card) pinMessageFence(card.dataset.artMsgId, Number(card.dataset.artFenceIdx || 0), false);
          return;
        }
        const panC = ev.target.closest('.js-art-panel-btn');
        if (panC) {
          const card = panC.closest('.code-card, .diagram-card');
          if (card) pinMessageFence(card.dataset.artMsgId, Number(card.dataset.artFenceIdx || 0), true);
        }
      });
    }

    // Job Queue controls
    const jobsOpen = el('btn-open-jobs');
    if (jobsOpen) jobsOpen.addEventListener('click', openJobsModal);
    const jobsClose = el('btn-jobs-close');
    if (jobsClose) jobsClose.addEventListener('click', closeJobsModal);
    const qSend = el('btn-queue-send');
    if (qSend) qSend.addEventListener('click', enqueueJobFromComposer);

    const jobsModal = el('jobs-modal');
    if (jobsModal) {
      jobsModal.addEventListener('click', function (ev) {
        if (ev.target === jobsModal) closeJobsModal();
      });
    }
    const targetSel = el('jobs-target-select');
    const newChatInp = el('jobs-new-chat-title');
    if (targetSel && newChatInp) {
      targetSel.addEventListener('change', function () {
        newChatInp.hidden = targetSel.value !== 'new';
      });
    }
    const pauseBtn = el('btn-jobs-pause');
    if (pauseBtn) {
      pauseBtn.addEventListener('click', async function () {
        const nextPaused = !(state.jobsSettings && state.jobsSettings.paused);
        try {
          await apiJson('/api/jobs/settings', {
            method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ paused: nextPaused })
          });
          await loadJobs(false);
        } catch (err) {
          setStatus('Queue pause toggle failed: ' + err.message, true, 3000);
        }
      });
    }
    const winSave = el('btn-jobs-win-save');
    if (winSave) {
      winSave.addEventListener('click', async function () {
        const ws = (el('jobs-win-start') || {}).value || '';
        const we = (el('jobs-win-end') || {}).value || '';
        try {
          await apiJson('/api/jobs/settings', {
            method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ window_start: ws, window_end: we })
          });
          await loadJobs(true);
          setStatus(ws && we ? ('Window set: ' + ws + '–' + we) : 'Window cleared (24/7)', false, 2000);
        } catch (err) {
          setStatus('Window error: ' + err.message, true, 3500);
        }
      });
    }
    const enqForm = el('jobs-enqueue-form');
    if (enqForm) {
      enqForm.addEventListener('submit', async function (ev) {
        ev.preventDefault();
        const promptTa = el('jobs-prompt-input');
        const text = promptTa ? promptTa.value.trim() : '';
        if (!text) return;
        let cid = state.activeChatId;
        const target = targetSel ? targetSel.value : 'current';
        try {
          if (target === 'new' || !cid) {
            const title = (newChatInp && newChatInp.value.trim()) || 'Queued Job';
            const ch = await apiJson('/api/chats', {
              method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title: title })
            });
            cid = ch.id;
            if (newChatInp) newChatInp.value = '';
            await loadChats();
          }
          await apiJson('/api/chats/' + encodeURIComponent(cid) + '/jobs', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              content: text,
              effort: (el('jobs-effort-select') || {}).value || 'high',
              priority: (el('jobs-priority-select') || {}).value || 'background',
              max_runtime_s: Number((el('jobs-maxrun-select') || {}).value || 0),
              auto_continue_limit: Number((el('jobs-autocont-input') || {}).value || 0)
            })
          });
          if (promptTa) promptTa.value = '';
          await loadJobs(false);
        } catch (err) {
          setStatus('Enqueue failed: ' + err.message, true, 3500);
        }
      });
    }
    const jobsListEl = el('jobs-list');
    if (jobsListEl) {
      jobsListEl.addEventListener('click', async function (ev) {
        const mvBtn = ev.target.closest('button[data-job-move]');
        if (mvBtn) {
          await moveQueuedJob(mvBtn.dataset.jobId, mvBtn.dataset.jobMove);
          return;
        }
        const actBtn = ev.target.closest('button[data-job-act]');
        if (!actBtn) return;
        const jid = actBtn.dataset.jobId;
        const act = actBtn.dataset.jobAct;
        try {
          if (act === 'dismiss') {
            await apiJson('/api/jobs/' + encodeURIComponent(jid) + '/continue', {
              method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dismiss: true })
            });
          } else {
            await apiJson('/api/jobs/' + encodeURIComponent(jid) + '/' + act, { method: 'POST' });
          }
          await loadJobs(false);
        } catch (err) {
          setStatus('Job action failed: ' + err.message, true, 3000);
        }
      });
    }
  }

  // --------------------------------------------------------------------------
  // Tier 2B: Branch Tree, Multi-Variant A/B Comparison & Backup/Restore/Bundles
  // --------------------------------------------------------------------------

  function fmtByteSize(n) {
    const b = Number(n || 0);
    if (b >= 1024 * 1024) return (b / (1024 * 1024)).toFixed(2) + ' MB';
    if (b >= 1024) return (b / 1024).toFixed(1) + ' KB';
    return b + ' B';
  }

  function setBranchTab(tab) {
    const treePane = el('branch-pane-tree');
    const abPane = el('branch-pane-ab');
    const btnTree = el('btn-branch-tab-tree');
    const btnAb = el('btn-branch-tab-ab');
    const isAb = tab === 'ab';
    if (treePane) treePane.hidden = isAb;
    if (abPane) abPane.hidden = !isAb;
    if (btnTree) btnTree.classList.toggle('active', !isAb);
    if (btnAb) btnAb.classList.toggle('active', isAb);
    if (isAb) {
      renderAbVariantInputs();
      loadAbRuns();
    } else {
      loadBranchTree();
    }
  }

  function openBranchModal(tab) {
    const modal = el('branch-modal');
    if (!modal) return;
    modal.hidden = false;
    setBranchTab(tab === 'ab' ? 'ab' : 'tree');
    clearInterval(state.abPollTimer);
    state.abPollTimer = setInterval(function () {
      if (modal.hidden) {
        clearInterval(state.abPollTimer);
        state.abPollTimer = null;
        return;
      }
      const anyRunning = (state.abRuns || []).some(function (r) {
        return r.state === 'running' || r.state === 'preparing';
      });
      if (anyRunning) loadAbRuns();
    }, 1500);
  }

  function closeBranchModal() {
    clearInterval(state.abPollTimer);
    state.abPollTimer = null;
    closePixelModal(el('branch-modal'));
  }

  async function loadBranchTree() {
    const host = el('branch-tree-list');
    const meta = el('branch-tree-meta');
    if (!state.activeChatId) {
      if (host) host.innerHTML = '<div class="tier1-empty">Open a chat first to inspect its branch tree.</div>';
      return;
    }
    if (meta) {
      meta.innerHTML = '<span class="branch-meta-busy">' + PX_SPIN_HTML + '<span>Loading branch tree…</span></span>';
    }
    if (host) {
      host.innerHTML = '<div class="tier1-empty branch-meta-busy">' + PX_SPIN_HTML + '<span>Loading branch tree…</span></div>';
    }
    try {
      const data = await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/tree');
      state.branchTree = data;
      if (meta) {
        meta.textContent = data.node_count + ' branch node(s)' + (data.truncated ? ' (truncated)' : '') + ' · click to switch · ↑/↓ navigate';
      }
      renderBranchTree();
    } catch (err) {
      if (meta) meta.textContent = 'Select a branch to switch immediately. Arrow keys navigate.';
      if (host) host.innerHTML = '<div class="tier1-empty">Failed to load tree: ' + R.escHtml(err.message) + '</div>';
    }
  }

  function flattenTreeRows(node, prefix, isLast, isRoot, out) {
    if (!node) return;
    const glyph = isRoot ? '■ ' : (prefix + (isLast ? '└─ ' : '├─ '));
    out.push({ node: node, glyph: glyph });
    const children = Array.isArray(node.children) ? node.children : [];
    const nextPrefix = isRoot ? '  ' : (prefix + (isLast ? '   ' : '│  '));
    children.forEach(function (ch, idx) {
      flattenTreeRows(ch, nextPrefix, idx === children.length - 1, false, out);
    });
  }

  function renderBranchTree() {
    const host = el('branch-tree-list');
    if (!host || !state.branchTree || !state.branchTree.tree) return;
    const rows = [];
    flattenTreeRows(state.branchTree.tree, '', true, true, rows);
    if (!rows.length) {
      host.innerHTML = '<div class="tier1-empty">No branches found.</div>';
      return;
    }
    host.innerHTML = rows.map(function (r) {
      const n = r.node;
      const cls = ['branch-node-btn'];
      if (n.is_current) cls.push('is-current');
      if (n.archived) cls.push('is-archived');
      const badges = [];
      if (n.parent_deleted) badges.push('<span class="px-badge warn">PARENT DELETED</span>');
      if (n.effort) badges.push('<span class="px-badge">' + R.escHtml(String(n.effort).toUpperCase()) + '</span>');
      if (n.lora_adapter !== null && n.lora_adapter !== undefined) {
        badges.push('<span class="px-badge">' + R.escHtml(n.lora_adapter === '' ? 'BASE' : n.lora_adapter) + '</span>');
      }
      badges.push('<span class="px-badge">' + Number(n.message_count || 0) + ' MSG</span>');
      if (n.archived) badges.push('<span class="px-badge warn">ARCH</span>');
      if (n.is_current) badges.push('<span class="px-badge ok">ACTIVE</span>');
      return (
        '<button type="button" class="' + cls.join(' ') + '" role="treeitem" data-branch-cid="' + R.escHtml(n.id) + '">' +
        '<span class="branch-node-left"><span class="branch-glyph">' + R.escHtml(r.glyph) + '</span>' +
        '<span class="branch-title">' + R.escHtml(n.title || 'Chat') + '</span></span>' +
        '<span class="branch-badges">' + badges.join('') + '</span></button>'
      );
    }).join('');
  }

  function renderAbVariantInputs() {
    const grid = el('ab-variants-grid');
    if (!grid) return;
    const labels = ['A', 'B', 'C', 'D'];
    const efforts = ['low', 'medium', 'high', 'max', 'persist'];
    const adapterOpts = ['<option value="__inherit__">(default)</option>', '<option value="__base__">(base model)</option>'];
    const knownAdapters = Array.isArray(state.adapters) ? state.adapters : [];
    knownAdapters.forEach(function (a) {
      adapterOpts.push('<option value="' + R.escHtml(a) + '">' + R.escHtml(a) + '</option>');
    });
    grid.innerHTML = state.abVariantsDraft.map(function (v, idx) {
      const effOpts = efforts.map(function (e) {
        return '<option value="' + e + '"' + (v.effort === e ? ' selected' : '') + '>' + e.toUpperCase() + '</option>';
      }).join('');
      const selAdapter = v.lora_adapter === null ? '__inherit__' : (v.lora_adapter === '' ? '__base__' : v.lora_adapter);
      return (
        '<div class="ab-variant-card" data-var-idx="' + idx + '">' +
        '<div class="ab-variant-card-hd"><span>ARM ' + labels[idx] + '</span></div>' +
        '<label>EFFORT <select data-var-field="effort">' + effOpts + '</select></label>' +
        '<label>TEMP <input type="number" step="0.1" min="0" max="2" data-var-field="temperature" value="' + Number(v.temperature).toFixed(1) + '"></label>' +
        '<label>ADAPTER <select data-var-field="lora_adapter">' + adapterOpts.join('').replace('value="' + R.escHtml(selAdapter) + '"', 'value="' + R.escHtml(selAdapter) + '" selected') + '</select></label>' +
        '</div>'
      );
    }).join('');
  }

  function syncAbVariantDraftFromDom() {
    const cards = document.querySelectorAll('#ab-variants-grid .ab-variant-card');
    cards.forEach(function (card, idx) {
      if (!state.abVariantsDraft[idx]) return;
      const effSel = card.querySelector('[data-var-field="effort"]');
      const tempInp = card.querySelector('[data-var-field="temperature"]');
      const adSel = card.querySelector('[data-var-field="lora_adapter"]');
      if (effSel) state.abVariantsDraft[idx].effort = effSel.value;
      if (tempInp) state.abVariantsDraft[idx].temperature = Number(tempInp.value);
      if (adSel) {
        if (adSel.value === '__inherit__') state.abVariantsDraft[idx].lora_adapter = null;
        else if (adSel.value === '__base__') state.abVariantsDraft[idx].lora_adapter = '';
        else state.abVariantsDraft[idx].lora_adapter = adSel.value;
      }
    });
  }

  let abWasRunning = false;

  async function loadAbRuns() {
    const host = el('ab-runs-list');
    const led = el('branch-modal-led');
    const treeLed = el('tree-led');
    const cancelBtn = el('btn-ab-cancel');
    const runBtn = el('btn-ab-run');
    if (!state.activeChatId) {
      if (host) host.innerHTML = '<div class="tier1-empty">Open a chat first to run A/B comparisons.</div>';
      return;
    }
    try {
      const data = await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/ab');
      state.abRuns = Array.isArray(data.runs) ? data.runs : [];
      const activeRun = state.abRuns.find(function (r) { return r.state === 'running' || r.state === 'preparing'; });
      [led, treeLed].forEach(function (l) {
        if (!l) return;
        l.classList.toggle('blink', !!activeRun);
        l.classList.toggle('g', !!activeRun);
      });
      if (cancelBtn) {
        cancelBtn.hidden = !activeRun;
        cancelBtn.dataset.runId = activeRun ? activeRun.id : '';
      }
      if (runBtn) {
        if (activeRun) {
          runBtn.disabled = true;
          runBtn.classList.add('px-busy');
          runBtn.setAttribute('aria-busy', 'true');
          runBtn.innerHTML = PX_SPIN_HTML + 'RUNNING A/B VARIANTS…';
        } else if (runBtn.dataset.pxBusy !== '1') {
          runBtn.disabled = false;
          runBtn.classList.remove('px-busy');
          runBtn.removeAttribute('aria-busy');
          runBtn.textContent = '▶ RUN A/B';
        }
      }
      if (activeRun) {
        abWasRunning = true;
        setAsyncActivity('ab-run', { label: 'RUNNING A/B VARIANTS…', pct: null, state: 'busy' });
      } else if (abWasRunning) {
        abWasRunning = false;
        const latest = state.abRuns[0];
        const failed = latest && (latest.state === 'failed' || latest.state === 'cancelled');
        clearAsyncActivity('ab-run', failed ? ('A/B RUN ' + String(latest.state).toUpperCase()) : 'A/B RUN COMPLETE', !!failed);
      }
      renderAbRunsList();
    } catch (err) {
      if (host) host.innerHTML = '<div class="tier1-empty">Failed to load A/B runs: ' + R.escHtml(err.message) + '</div>';
    }
  }

  function renderAbRunsList() {
    const host = el('ab-runs-list');
    if (!host) return;
    if (!state.abRuns.length) {
      host.innerHTML = '<div class="tier1-empty">No A/B runs yet for this chat.</div>';
      return;
    }
    host.innerHTML = state.abRuns.map(function (run) {
      const stCls = run.state === 'decided' ? 'ok' : (run.state === 'failed' || run.state === 'cancelled' ? 'err' : 'warn');
      const armsHtml = (run.arms || []).map(function (arm) {
        const m = arm.metrics || {};
        const hitPct = m.prefix_hit_pct !== undefined ? m.prefix_hit_pct : 0;
        const tps = Number(m.decode_tps || 0).toFixed(1);
        const adapterLbl = arm.lora_adapter === null || arm.lora_adapter === undefined ? 'default' : (arm.lora_adapter === '' ? 'BASE' : arm.lora_adapter);
        const isWin = run.winner_arm_id && run.winner_arm_id === arm.id;
        const dChars = arm.delta_chars_vs_base ? (' · Δ' + (arm.delta_chars_vs_base > 0 ? '+' : '') + arm.delta_chars_vs_base + 'c') : '';
        const cacheBadge = arm.cache_hint ? ('<span class="px-badge' + (String(arm.cache_hint).startsWith('COLD') ? ' warn' : '') + '">' + R.escHtml(arm.cache_hint) + '</span>') : '';
        const adoptBtn = (arm.chat_id && run.state !== 'decided')
          ? '<button type="button" class="ctl-btn ok js-ab-adopt" data-run-id="' + R.escHtml(run.id) + '" data-arm-id="' + R.escHtml(arm.id) + '">[ADOPT]</button>'
          : (isWin ? '<span class="px-badge ok">WINNER</span>' : '');
        return (
          '<div class="ab-arm-col' + (isWin ? ' is-winner' : '') + '">' +
          '<div class="ab-arm-hd"><strong>ARM ' + R.escHtml(arm.label) + '</strong> ' +
          '<span class="px-badge">' + R.escHtml(String(arm.effort).toUpperCase()) + '</span>' +
          '<span class="px-badge">T' + Number(arm.temperature || 0).toFixed(1) + '</span>' +
          '<span class="px-badge">' + R.escHtml(adapterLbl) + '</span>' +
          cacheBadge +
          (arm.n_note ? '<span class="px-badge warn">' + R.escHtml(arm.n_note) + '</span>' : '') +
          '</div>' +
          '<div class="ab-arm-metrics">' + R.escHtml(arm.state.toUpperCase()) + ' · ' + tps + ' tok/s · HIT ' + hitPct + '% · ' + (m.think_tokens || 0) + 'T/' + (m.answer_tokens || 0) + 'A' + dChars + '</div>' +
          '<div class="ab-arm-content">' + R.escHtml(arm.error ? ('ERROR: ' + arm.error) : (arm.content || '(pending…)')) + '</div>' +
          '<div style="display:flex;justify-content:flex-end;gap:4px;">' + adoptBtn + '</div>' +
          '</div>'
        );
      }).join('');
      return (
        '<div class="ab-run-card">' +
        '<div class="ab-run-hd"><span><strong>A/B</strong> ' + R.escHtml((run.prompt_text || '').slice(0, 90)) + '</span>' +
        '<span class="px-badge ' + stCls + '">' + R.escHtml(run.state.toUpperCase()) + '</span></div>' +
        '<div class="ab-arms-grid">' + armsHtml + '</div></div>'
      );
    }).join('');
  }

  async function submitAbRun(ev) {
    ev.preventDefault();
    if (!state.activeChatId) return;
    syncAbVariantDraftFromDom();
    const promptTxt = (el('ab-prompt-input') || {}).value || '';
    const incEx = !!((el('ab-inc-existing') || {}).checked);
    await withPixelBusy(el('btn-ab-run'), 'STARTING…', async function () {
      setAsyncActivity('ab-run', { label: 'RUNNING A/B VARIANTS…', pct: null, state: 'busy' });
      try {
        await apiJson('/api/chats/' + encodeURIComponent(state.activeChatId) + '/ab-run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: promptTxt.trim() || undefined,
            variants: state.abVariantsDraft,
            include_existing: incEx,
            async: true
          })
        });
        abWasRunning = true;
        setStatus('A/B run started sequentially', false, 2200);
      } catch (err) {
        clearAsyncActivity('ab-run', 'A/B LAUNCH FAILED', true);
        setStatus('A/B launch failed: ' + err.message, true, 3500);
      }
    });
    await loadAbRuns();
  }

  function openBackupModal() {
    const modal = el('backup-modal');
    if (!modal) return;
    modal.hidden = false;
    const impRes = el('backup-import-result');
    if (impRes) impRes.hidden = true;
    setBackupInlineStatus('backup', { text: 'Ready.', showBar: false });
    setBackupInlineStatus('bundle', { hidden: true, showBar: false });
    const projBtn = el('btn-bundle-export-project');
    if (projBtn) projBtn.disabled = !state.activeProjectId;
    loadBackups();
  }

  function closeBackupModal() {
    closePixelModal(el('backup-modal'));
  }

  async function loadBackups() {
    const listEl = el('backup-list');
    try {
      const data = await apiJson('/api/backup/list');
      state.backupList = Array.isArray(data.backups) ? data.backups : [];
      if (!listEl) return;
      if (!state.backupList.length) {
        listEl.innerHTML = '<div class="tier1-empty">No backups saved yet.</div>';
        return;
      }
      listEl.innerHTML = state.backupList.map(function (b) {
        const dt = b.created_at ? new Date(b.created_at * 1000).toLocaleString() : '';
        const cnts = b.counts || {};
        const sum = Object.keys(cnts).length ? (cnts.chats || 0) + ' chats · ' + (cnts.messages || 0) + ' msgs' : '';
        return (
          '<div class="backup-row">' +
          '<div class="backup-row-info"><strong>' + R.escHtml(b.name) + '</strong>' +
          '<span style="color:#9eb2ac;font-size:10px;">' + R.escHtml(dt + ' · ' + fmtByteSize(b.size_bytes) + (sum ? ' · ' + sum : '')) + '</span></div>' +
          '<div class="backup-row-actions">' +
          '<a class="ctl-btn neutral" href="/api/backup/' + encodeURIComponent(b.name) + '/download" download>DL</a>' +
          '<button type="button" class="ctl-btn warn js-backup-restore" data-bak-name="' + R.escHtml(b.name) + '">RESTORE</button>' +
          '</div></div>'
        );
      }).join('');
    } catch (err) {
      if (listEl) listEl.innerHTML = '<div class="tier1-empty">Failed to list backups: ' + R.escHtml(err.message) + '</div>';
    }
  }

  async function createBackupNow() {
    const led = el('backup-modal-led');
    const btn = el('btn-backup-create');
    return withPixelBusy(btn, 'BACKING UP…', async function () {
      if (led) led.classList.add('blink', 'g');
      setBackupInlineStatus('backup', { state: 'busy', text: 'Creating verified SQLite snapshot…', showBar: true, pct: null });
      setAsyncActivity('backup', { label: 'BACKING UP DATABASE…', pct: null, state: 'busy' });
      try {
        const res = await apiJson('/api/backup/create', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        setBackupInlineStatus('backup', { state: 'done', text: 'OK: ' + res.name + ' (' + fmtByteSize(res.size_bytes) + ')', showBar: false });
        clearAsyncActivity('backup', 'BACKUP SAVED');
        playFx(btn, 'stamp');
        await loadBackups();
      } catch (err) {
        setBackupInlineStatus('backup', { state: 'error', text: 'ERROR: ' + err.message, showBar: false });
        clearAsyncActivity('backup', 'BACKUP FAILED', true);
      } finally {
        if (led) led.classList.remove('blink', 'g');
      }
    });
  }

  async function restoreBackupByName(name, triggerBtn) {
    const conf = ((el('backup-restore-confirm') || {}).value || '').trim().toUpperCase();
    if (conf !== 'RESTORE') {
      setBackupInlineStatus('backup', { state: 'error', text: 'Type RESTORE in the confirmation box first.', showBar: false });
      return;
    }
    const led = el('backup-modal-led');
    return withPixelBusy(triggerBtn, 'RESTORING…', async function () {
      if (led) led.classList.add('blink', 'g');
      setBackupInlineStatus('backup', { state: 'busy', text: 'Restoring ' + name + '… DO NOT POWER OFF', showBar: true, pct: null });
      setAsyncActivity('backup-restore', { label: 'RESTORING ' + name + '…', pct: null, state: 'busy' });
      try {
        const res = await apiJson('/api/backup/restore', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: name })
        });
        setBackupInlineStatus('backup', { state: 'done', text: 'Restored OK (safety copy: ' + (res.safety_backup || 'saved') + '). Reloaded.', showBar: false });
        clearAsyncActivity('backup-restore', 'RESTORED BACKUP');
        await loadProjects();
        await loadChats();
      } catch (err) {
        setBackupInlineStatus('backup', { state: 'error', text: 'Restore failed: ' + err.message, showBar: false });
        clearAsyncActivity('backup-restore', 'RESTORE FAILED', true);
      } finally {
        if (led) led.classList.remove('blink', 'g');
      }
    });
  }

  async function uploadBundleImport(file) {
    if (!file) return;
    const outBox = el('backup-import-result');
    const lbl = el('lbl-bundle-import-file');
    const lblTxt = el('lbl-bundle-import-file-txt');
    const inp = el('bundle-import-file');
    const led = el('backup-modal-led');
    if (lbl) lbl.classList.add('is-busy');
    if (inp) inp.disabled = true;
    return withPixelBusy(lblTxt, 'IMPORTING…', async function () {
      if (led) led.classList.add('blink', 'g');
      setBackupInlineStatus('bundle', { state: 'busy', text: 'Uploading ' + file.name + ' · 0%', showBar: true, pct: 0 });
      setAsyncActivity('bundle-import', { label: 'UPLOADING ' + file.name + ' · 0%', pct: 0, state: 'busy' });
      try {
        const fd = new FormData();
        fd.append('file', file);
        const res = await xhrUploadWithProgress('/api/import/bundle', fd, {
          onUploadProgress: function (pct) {
            setBackupInlineStatus('bundle', { state: 'busy', text: 'Uploading ' + file.name + ' · ' + pct + '%', showBar: true, pct: pct });
            setAsyncActivity('bundle-import', { label: 'UPLOADING ' + file.name + ' · ' + pct + '%', pct: pct, state: 'busy' });
          },
          onUploadDone: function () {
            setBackupInlineStatus('bundle', { state: 'busy', text: 'Importing ' + file.name + '…', showBar: true, pct: null });
            setAsyncActivity('bundle-import', { label: 'IMPORTING ' + file.name + '…', pct: null, state: 'busy' });
          }
        });
        const data = res.data || {};
        if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
        setBackupInlineStatus('bundle', { state: 'done', text: 'Imported ' + file.name + ' successfully.', showBar: false });
        clearAsyncActivity('bundle-import', 'BUNDLE IMPORTED');
        if (outBox) {
          outBox.hidden = false;
          outBox.textContent =
            'IMPORTED (' + (data.trusted ? 'TRUSTED' : 'UNTRUSTED') + '): ' +
            JSON.stringify(data.counts || {}) +
            ((data.warnings && data.warnings.length) ? ('\nWarnings: ' + data.warnings.join('; ')) : '');
        }
        playFx(outBox, 'stamp');
        await loadProjects();
        await loadChats();
      } catch (err) {
        setBackupInlineStatus('bundle', { state: 'error', text: 'Import failed: ' + err.message, showBar: false });
        clearAsyncActivity('bundle-import', 'IMPORT FAILED', true);
        if (outBox) {
          outBox.hidden = false;
          outBox.textContent = 'Import failed: ' + err.message;
        }
      } finally {
        if (led) led.classList.remove('blink', 'g');
        if (lbl) lbl.classList.remove('is-busy');
        if (inp) inp.disabled = false;
      }
    });
  }

  async function uploadBackupRestoreFile(file) {
    if (!file) return;
    const conf = ((el('backup-restore-confirm') || {}).value || '').trim().toUpperCase();
    if (conf !== 'RESTORE') {
      setBackupInlineStatus('backup', { state: 'error', text: 'Type RESTORE in the confirmation box first.', showBar: false });
      return;
    }
    const lbl = el('lbl-backup-restore-file');
    const lblTxt = el('lbl-backup-restore-file-txt');
    const inp = el('backup-restore-file');
    const led = el('backup-modal-led');
    if (lbl) lbl.classList.add('is-busy');
    if (inp) inp.disabled = true;
    return withPixelBusy(lblTxt, 'RESTORING…', async function () {
      if (led) led.classList.add('blink', 'g');
      setBackupInlineStatus('backup', { state: 'busy', text: 'Uploading ' + file.name + ' · 0%', showBar: true, pct: 0 });
      setAsyncActivity('backup-restore', { label: 'UPLOADING ' + file.name + ' · 0%', pct: 0, state: 'busy' });
      try {
        const fd = new FormData();
        fd.append('file', file);
        const res = await xhrUploadWithProgress('/api/backup/restore', fd, {
          onUploadProgress: function (pct) {
            setBackupInlineStatus('backup', { state: 'busy', text: 'Uploading ' + file.name + ' · ' + pct + '%', showBar: true, pct: pct });
            setAsyncActivity('backup-restore', { label: 'UPLOADING ' + file.name + ' · ' + pct + '%', pct: pct, state: 'busy' });
          },
          onUploadDone: function () {
            setBackupInlineStatus('backup', { state: 'busy', text: 'Restoring ' + file.name + '… DO NOT POWER OFF', showBar: true, pct: null });
            setAsyncActivity('backup-restore', { label: 'RESTORING ' + file.name + '…', pct: null, state: 'busy' });
          }
        });
        const data = res.data || {};
        if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
        setBackupInlineStatus('backup', { state: 'done', text: 'Restored from file OK (safety copy: ' + (data.safety_backup || 'saved') + ').', showBar: false });
        clearAsyncActivity('backup-restore', 'RESTORED FROM FILE');
        await loadProjects();
        await loadChats();
      } catch (err) {
        setBackupInlineStatus('backup', { state: 'error', text: 'Restore failed: ' + err.message, showBar: false });
        clearAsyncActivity('backup-restore', 'RESTORE FAILED', true);
      } finally {
        if (led) led.classList.remove('blink', 'g');
        if (lbl) lbl.classList.remove('is-busy');
        if (inp) inp.disabled = false;
      }
    });
  }

  function bindTier2BControls() {
    const openTree = el('btn-open-tree');
    if (openTree) openTree.addEventListener('click', function () { openBranchModal('tree'); });
    const closeTree = el('btn-branch-close');
    if (closeTree) closeTree.addEventListener('click', closeBranchModal);
    const bm = el('branch-modal');
    if (bm) bm.addEventListener('click', function (ev) { if (ev.target === bm) closeBranchModal(); });
    const tabTree = el('btn-branch-tab-tree');
    if (tabTree) tabTree.addEventListener('click', function () { setBranchTab('tree'); });
    const tabAb = el('btn-branch-tab-ab');
    if (tabAb) tabAb.addEventListener('click', function () { setBranchTab('ab'); });

    const treeList = el('branch-tree-list');
    if (treeList) {
      treeList.addEventListener('click', function (ev) {
        const btn = ev.target.closest('button[data-branch-cid]');
        if (!btn) return;
        const cid = btn.dataset.branchCid;
        closeBranchModal();
        if (cid && cid !== state.activeChatId) openChat(cid);
      });
      treeList.addEventListener('keydown', function (ev) {
        const btns = Array.prototype.slice.call(treeList.querySelectorAll('button[data-branch-cid]'));
        const idx = btns.indexOf(document.activeElement);
        if (ev.key === 'ArrowDown' && btns.length) {
          ev.preventDefault();
          btns[Math.min(btns.length - 1, idx + 1)].focus();
        } else if (ev.key === 'ArrowUp' && btns.length) {
          ev.preventDefault();
          btns[Math.max(0, idx - 1)].focus();
        }
      });
    }

    const addV = el('btn-ab-add-variant');
    if (addV) {
      addV.addEventListener('click', function () {
        syncAbVariantDraftFromDom();
        if (state.abVariantsDraft.length < 4) {
          state.abVariantsDraft.push({ effort: 'high', temperature: 0.3, lora_adapter: null });
          renderAbVariantInputs();
        }
      });
    }
    const remV = el('btn-ab-rem-variant');
    if (remV) {
      remV.addEventListener('click', function () {
        syncAbVariantDraftFromDom();
        if (state.abVariantsDraft.length > 2) {
          state.abVariantsDraft.pop();
          renderAbVariantInputs();
        }
      });
    }
    const abForm = el('ab-launch-form');
    if (abForm) abForm.addEventListener('submit', submitAbRun);
    const abCancel = el('btn-ab-cancel');
    if (abCancel) {
      abCancel.addEventListener('click', async function () {
        const rid = abCancel.dataset.runId;
        if (!rid) return;
        try {
          await apiJson('/api/ab/' + encodeURIComponent(rid) + '/cancel', { method: 'POST' });
          await loadAbRuns();
        } catch (err) {
          setStatus('Cancel failed: ' + err.message, true, 3000);
        }
      });
    }
    const abRunsEl = el('ab-runs-list');
    if (abRunsEl) {
      abRunsEl.addEventListener('click', async function (ev) {
        const adopt = ev.target.closest('.js-ab-adopt');
        if (!adopt) return;
        const rid = adopt.dataset.runId;
        const aid = adopt.dataset.armId;
        try {
          const res = await apiJson('/api/ab/' + encodeURIComponent(rid) + '/winner', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ arm_id: aid })
          });
          playFx(adopt, 'stamp');
          await loadChats();
          if (res && res.winner_chat_id) {
            closeBranchModal();
            await openChat(res.winner_chat_id);
          } else {
            await loadAbRuns();
          }
        } catch (err) {
          setStatus('Adopt failed: ' + err.message, true, 3500);
        }
      });
    }

    const openBak = el('btn-open-backup');
    if (openBak) openBak.addEventListener('click', openBackupModal);
    const closeBak = el('btn-backup-close');
    if (closeBak) closeBak.addEventListener('click', closeBackupModal);
    const bakModal = el('backup-modal');
    if (bakModal) bakModal.addEventListener('click', function (ev) { if (ev.target === bakModal) closeBackupModal(); });
    const createBak = el('btn-backup-create');
    if (createBak) createBak.addEventListener('click', createBackupNow);
    const bakList = el('backup-list');
    if (bakList) {
      bakList.addEventListener('click', function (ev) {
        const rb = ev.target.closest('.js-backup-restore');
        if (rb && rb.dataset.bakName) restoreBackupByName(rb.dataset.bakName, rb);
      });
    }
    const expChat = el('btn-bundle-export-chat');
    if (expChat) {
      expChat.addEventListener('click', function () {
        if (!state.activeChatId) return;
        window.location.href = '/api/chats/' + encodeURIComponent(state.activeChatId) + '/bundle';
      });
    }
    const expProj = el('btn-bundle-export-project');
    if (expProj) {
      expProj.addEventListener('click', function () {
        if (!state.activeProjectId) return;
        window.location.href = '/api/projects/' + encodeURIComponent(state.activeProjectId) + '/bundle';
      });
    }
    const impFile = el('bundle-import-file');
    if (impFile) {
      impFile.addEventListener('change', function () {
        if (impFile.files && impFile.files[0]) {
          uploadBundleImport(impFile.files[0]);
          impFile.value = '';
        }
      });
    }
    const resFile = el('backup-restore-file');
    if (resFile) {
      resFile.addEventListener('change', function () {
        if (resFile.files && resFile.files[0]) {
          uploadBackupRestoreFile(resFile.files[0]);
          resFile.value = '';
        }
      });
    }
  }

  async function boot() {
    applyPixelFxState();
    bumpChonkActivity();
    playFx(el('crt-screen'), 'power-on');
    inferOfflineTimezoneAndLocation();
    applyUiScale();
    applyReadingFont();
    applyChatSize();
    applyChatTheme(false);
    applyRailState();
    setFocusMode(state.focusMode, false);
    renderAutoScrollBtn();
    renderAutoImgBtn();
    renderSfxToggle();
    renderAutocompleteBtn();
    bindEvents();
    loadMcpStatus();
    loadSystemPromptSettings(true);
    loadAdapters(false);
    loadPrompts();
    loadJobs(true);

    try {
      const cfg = await apiJson('/api/config');
      if (typeof cfg.console_public_url === 'string') {
        state.consolePublicUrl = cfg.console_public_url.trim().replace(/\/+$/, '');
      }
      if (cfg.engine_url) updateEngineNavLinks(cfg.engine_url);
      if (Number(cfg.max_attachments_per_msg) > 0) state.maxAttachmentsPerMsg = Number(cfg.max_attachments_per_msg);
      if (typeof cfg.composer_autocomplete === 'string' && ['local', 'hybrid', 'off'].includes(cfg.composer_autocomplete)) {
        state.autocompleteMode = cfg.composer_autocomplete;
        renderAutocompleteBtn();
      }
    } catch (_) {}

    await loadProjects();
    await loadChats();
    if (state.chats.length > 0) {
      await openChat(state.chats[0].id);
    } else {
      renderEffortControls();
      await loadMemories();
    }
    // Auto-collapse right Memory/HUD drawer only if user has no saved preference, no projects & no notes (frees +312px width!)
    if (!state.memExplicitPref && state.projects.length === 0 && state.memories.length === 0) {
      state.memCollapsed = true;
      applyRailState();
    }
    pollEngineStatus(true);
    pollEngineLive();
  }

  boot();
})();

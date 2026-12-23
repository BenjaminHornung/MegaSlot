/* MegaSlot Studio Chat — Stage M1.1 Offline Rich Renderer
 * Stack: markdown-it (html:false) -> DOMPurify (single innerHTML sink) -> KaTeX (trust:false)
 * Zero CDN requests, zero unsafe-eval, remote images rendered as safe link chips.
 */
(function (global) {
  'use strict';

  const CALLOUT_META = {
    note:      { label: 'NOTE',      icon: 'ℹ' },
    tip:       { label: 'TIP',       icon: '✦' },
    important: { label: 'IMPORTANT', icon: '◆' },
    warning:   { label: 'WARNING',   icon: '▲' },
    caution:   { label: 'CAUTION',   icon: '✖' }
  };

  const LANG_ALIASES = {
    py: 'python', python3: 'python',
    js: 'javascript', jsx: 'javascript', mjs: 'javascript',
    ts: 'typescript', tsx: 'typescript',
    sh: 'bash', zsh: 'bash', shell: 'bash',
    ps1: 'powershell', pwsh: 'powershell',
    hpp: 'cpp', h: 'cpp', cc: 'cpp', cxx: 'cpp', cu: 'cpp', cuda: 'cpp', hip: 'cpp',
    rs: 'rust',
    yml: 'yaml',
    dockerfile: 'dockerfile', docker: 'dockerfile',
    cmake: 'cmake',
    patch: 'diff',
    md: 'markdown'
  };

  const ALLOWED_DATA_ATTRS = new Set([
    'data-tex', 'data-lang', 'data-line-count', 'data-callout',
    'data-copy-code', 'data-wrap-code', 'data-collapse-code',
    'data-copy-tex', 'data-copy-table', 'data-sort-col',
    'data-table-final', 'data-load-img-url', 'data-load-img-alt',
    'data-diagram-kind', 'data-mermaid-state', 'data-chart-state',
    'data-diagram-mode', 'data-zoom-diagram', 'data-png-diagram',
    'data-copy-diagram', 'data-png-table'
  ]);

  const CHART_PALETTE = ['#39d353', '#58a6ff', '#f2c14e', '#ff6b6b', '#b388ff', '#26c6da', '#ff9f43', '#9be9a8'];

  const SVG_PURIFY_CONFIG = {
    USE_PROFILES: { svg: true, svgFilters: true },
    FORBID_TAGS: ['script', 'foreignObject', 'iframe', 'object', 'embed'],
    FORBID_ATTR: ['onload', 'onerror', 'onclick', 'href']
  };

  const PURIFY_CONFIG = {
    ALLOWED_TAGS: [
      'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
      'p', 'br', 'hr',
      'strong', 'b', 'em', 'i', 'del', 's',
      'code', 'pre', 'span', 'div',
      'ul', 'ol', 'li',
      'blockquote',
      'table', 'thead', 'tbody', 'tr', 'th', 'td',
      'a', 'img', 'button', 'input', 'sup', 'sub'
    ],
    ALLOWED_ATTR: [
      'class', 'href', 'src', 'alt', 'title', 'target', 'rel',
      'start', 'colspan', 'rowspan', 'type', 'checked', 'disabled', 'hidden',
      'data-tex', 'data-lang', 'data-line-count', 'data-callout',
      'data-copy-code', 'data-wrap-code', 'data-collapse-code',
      'data-copy-tex', 'data-copy-table', 'data-sort-col',
      'data-table-final', 'data-load-img-url', 'data-load-img-alt',
      'data-diagram-kind', 'data-mermaid-state', 'data-chart-state',
      'data-diagram-mode', 'data-zoom-diagram', 'data-png-diagram',
      'data-copy-diagram', 'data-png-table',
      'role', 'aria-label', 'aria-hidden', 'loading'
    ],
    ADD_URI_SAFE_ATTR: [
      'start', 'colspan', 'rowspan',
      'data-tex', 'data-lang', 'data-line-count', 'data-callout',
      'data-copy-code', 'data-wrap-code', 'data-collapse-code',
      'data-copy-tex', 'data-copy-table', 'data-sort-col',
      'data-table-final', 'data-load-img-url', 'data-load-img-alt',
      'data-diagram-kind', 'data-mermaid-state', 'data-chart-state',
      'data-diagram-mode', 'data-zoom-diagram', 'data-png-diagram',
      'data-copy-diagram', 'data-png-table'
    ],
    ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto|blob):|data:image\/(?:png|jpeg|jpg|gif|webp);base64,|\/(?!\/)|#)/i
  };

  const KATEX_OPTS = {
    trust: false,
    throwOnError: false,
    maxSize: 20,
    maxExpand: 200,
    strict: false
  };

  function escHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return c === '&' ? '&amp;'
        : c === '<' ? '&lt;'
        : c === '>' ? '&gt;'
        : c === '"' ? '&quot;'
        : '&#39;';
    });
  }

  function isSafeHref(raw) {
    const t = String(raw || '').trim();
    if (!t) return false;
    return /^(?:https?:|mailto:|\/(?!\/)|#)/i.test(t);
  }

  function isLocalOrDataImg(raw) {
    const t = String(raw || '').trim();
    if (!t) return false;
    if (/^data:image\/(?:png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=]+$/i.test(t)) return true;
    if (/^blob:/i.test(t)) return true;
    if (/^\/(?!\/)/.test(t)) return true;
    return false;
  }

  function isRemoteUrl(raw) {
    const t = String(raw || '').trim();
    return /^https?:\/\//i.test(t) || /^\/\//.test(t);
  }

  function normLang(raw) {
    const l = String(raw || '').trim().toLowerCase();
    return LANG_ALIASES[l] || l || 'text';
  }

  // Configure DOMPurify defense-in-depth hooks once.
  let purifyHooked = false;
  function ensurePurifyHooks() {
    if (purifyHooked || !global.DOMPurify) return;
    purifyHooked = true;
    global.DOMPurify.addHook('uponSanitizeAttribute', function (_node, data) {
      if (data.attrName && data.attrName.startsWith('data-') && !ALLOWED_DATA_ATTRS.has(data.attrName)) {
        data.keepAttr = false;
      }
    });
    global.DOMPurify.addHook('afterSanitizeAttributes', function (node) {
      if (node.tagName === 'A') {
        const href = node.getAttribute('href') || '';
        if (!isSafeHref(href)) {
          node.removeAttribute('href');
        } else if (/^https?:/i.test(href)) {
          node.setAttribute('target', '_blank');
          node.setAttribute('rel', 'noopener noreferrer');
        }
      }
      if (node.tagName === 'IMG') {
        const src = node.getAttribute('src') || '';
        if (!isLocalOrDataImg(src)) {
          node.removeAttribute('src');
        }
      }
    });
  }

  // ---- Custom markdown-it plugins ----

  // 1. Disable underscore (_) emphasis so __init__, foo_bar_baz never corrupt prose.
  function disableUnderscoreEmphasisPlugin(md) {
    const origInlineEmphasis = md.inline.ruler.__rules__.find(function (r) { return r.name === 'emphasis'; });
    if (!origInlineEmphasis) return;
    const origTokenize = origInlineEmphasis.fn;
    md.inline.ruler.at('emphasis', function customEmphasis(state, silent) {
      if (state.src.charCodeAt(state.pos) === 0x5F /* _ */) {
        return false;
      }
      return origTokenize(state, silent);
    });
    // Also skip _ delimiters in post-process emphasis rule.
    const postRule = md.inline.ruler2.__rules__.find(function (r) { return r.name === 'emphasis'; });
    if (postRule) {
      const origPost = postRule.fn;
      md.inline.ruler2.at('emphasis', function customEmphasisPost(state) {
        if (state.delimiters && state.delimiters.length) {
          state.delimiters = state.delimiters.filter(function (d) { return d.marker !== 0x5F; });
        }
        return origPost(state);
      });
    }
  }

  // 2. Allow literal <br> / <br/> ONLY inside table cells (zero other raw HTML).
  function safeTableBrPlugin(md) {
    md.inline.ruler.before('html_inline', 'table_br', function tableBr(state, silent) {
      const src = state.src;
      const pos = state.pos;
      if (src.charCodeAt(pos) !== 0x3C /* < */) return false;
      const slice = src.slice(pos, pos + 8);
      const m = slice.match(/^<br\s*\/?>/i);
      if (!m) return false;
      if (!silent) {
        const tok = state.push('hardbreak', 'br', 0);
        tok.content = '';
      }
      state.pos += m[0].length;
      return true;
    });
  }

  // 3. Inline & Block TeX Math plugin registered BEFORE escape rule.
  function mathPlugin(md) {
    // Inline math: \( ... \) and $ ... $ (strict currency rejection!)
    md.inline.ruler.before('escape', 'math_inline', function mathInline(state, silent) {
      const src = state.src;
      const pos = state.pos;
      const max = state.posMax;

      // \( ... \)
      if (src.charCodeAt(pos) === 0x5C /* \ */ && src.charCodeAt(pos + 1) === 0x28 /* ( */) {
        let idx = pos + 2;
        while (idx + 1 < max) {
          if (src.charCodeAt(idx) === 0x5C && src.charCodeAt(idx + 1) === 0x5C) {
            idx += 2;
            continue;
          }
          if (src.charCodeAt(idx) === 0x5C && src.charCodeAt(idx + 1) === 0x29 /* ) */) {
            const tex = src.slice(pos + 2, idx).trim();
            if (!tex) return false;
            if (!silent) {
              const tok = state.push('math_inline', 'span', 0);
              tok.content = tex;
            }
            state.pos = idx + 2;
            return true;
          }
          idx++;
        }
        return false;
      }

      // $ ... $ (reject $$, escaped \$, space-padded $ x $, currency $5/$10 / $10-$20 / followed-by-digit)
      if (src.charCodeAt(pos) !== 0x24 /* $ */) return false;
      if (pos + 1 >= max) return false;
      if (src.charCodeAt(pos + 1) === 0x24 /* $$ */) return false;
      if (pos > 0 && src.charCodeAt(pos - 1) === 0x5C /* \$ */) return false;
      const afterOpen = src.charCodeAt(pos + 1);
      if (afterOpen === 0x20 || afterOpen === 0x09 || afterOpen === 0x0A) return false;

      let idx = pos + 1;
      while (idx < max) {
        const ch = src.charCodeAt(idx);
        if (ch === 0x0A /* newline */) return false;
        if (ch === 0x5C /* \ */) {
          idx += 2;
          continue;
        }
        if (ch === 0x24 /* $ */) {
          const beforeClose = src.charCodeAt(idx - 1);
          if (beforeClose === 0x20 || beforeClose === 0x09) return false;
          // Reject closing $ immediately followed by a digit (catches $5/$10, $10-$20, "$5 and $10").
          if (idx + 1 < max) {
            const afterClose = src.charCodeAt(idx + 1);
            if (afterClose >= 0x30 && afterClose <= 0x39) return false;
            // Reject $$ trailing
            if (afterClose === 0x24) return false;
          }
          const tex = src.slice(pos + 1, idx);
          if (!tex) return false;
          // Reject standalone bare integer/decimal currency literals like "$100" if closed by another price.
          if (/^\d+(?:[.,]\d+)?$/.test(tex) && idx + 1 < max && /[\s/\-–—,]/.test(src[idx + 1])) {
            return false;
          }
          if (!silent) {
            const tok = state.push('math_inline', 'span', 0);
            tok.content = tex;
          }
          state.pos = idx + 1;
          return true;
        }
        idx++;
      }
      return false;
    });

    // Block math: $$ ... $$ or \[ ... \]
    md.block.ruler.before('fence', 'math_block', function mathBlock(state, startLine, endLine, silent) {
      let pos = state.bMarks[startLine] + state.tShift[startLine];
      let max = state.eMarks[startLine];
      if (state.sCount[startLine] - state.blkIndent >= 4) return false;

      const line = state.src.slice(pos, max);
      let openDelim = '';
      let closeDelim = '';
      if (line.startsWith('$$')) {
        openDelim = '$$';
        closeDelim = '$$';
      } else if (line.startsWith('\\[')) {
        openDelim = '\\[';
        closeDelim = '\\]';
      } else {
        return false;
      }

      if (silent) return true;

      const afterOpen = line.slice(openDelim.length);
      const sameLineClose = afterOpen.indexOf(closeDelim);
      if (sameLineClose >= 0 && afterOpen.slice(sameLineClose + closeDelim.length).trim() === '') {
        const tok = state.push('math_block', 'div', 0);
        tok.block = true;
        tok.content = afterOpen.slice(0, sameLineClose).trim();
        tok.map = [startLine, startLine + 1];
        tok.meta = { pending: false };
        state.line = startLine + 1;
        return true;
      }

      let nextLine = startLine + 1;
      let found = false;
      const bodyLines = [];
      if (afterOpen.trim()) bodyLines.push(afterOpen);

      while (nextLine < endLine) {
        pos = state.bMarks[nextLine] + state.tShift[nextLine];
        max = state.eMarks[nextLine];
        const ln = state.src.slice(pos, max);
        const closeIdx = ln.indexOf(closeDelim);
        if (closeIdx >= 0) {
          const before = ln.slice(0, closeIdx);
          if (before.trim()) bodyLines.push(before);
          found = true;
          nextLine++;
          break;
        }
        bodyLines.push(ln);
        nextLine++;
      }

      const tok = state.push('math_block', 'div', 0);
      tok.block = true;
      tok.content = bodyLines.join('\n').trim();
      tok.map = [startLine, nextLine];
      tok.meta = { pending: !found };
      state.line = nextLine;
      return true;
    }, { alt: ['paragraph', 'reference', 'blockquote', 'list'] });

    md.renderer.rules.math_inline = function (tokens, idx) {
      const tex = tokens[idx].content;
      return '<span class="ms-math-inline" data-tex="' + escHtml(tex) + '">' + escHtml(tex) + '</span>';
    };

    md.renderer.rules.math_block = function (tokens, idx) {
      const tok = tokens[idx];
      if (tok.meta && tok.meta.pending) {
        return '<div class="math-card math-pending"><span>[MATH…]</span></div>';
      }
      const tex = tok.content;
      return (
        '<div class="math-card">' +
          '<div class="math-card-hd">' +
            '<span>MATH</span>' +
            '<button type="button" class="math-copy-btn" data-copy-tex="1">[COPY TEX]</button>' +
          '</div>' +
          '<div class="ms-math-block" data-tex="' + escHtml(tex) + '">' + escHtml(tex) + '</div>' +
        '</div>'
      );
    };
  }

  // 4. GitHub-style Callouts: > [!NOTE], [!TIP], [!IMPORTANT], [!WARNING], [!CAUTION]
  function calloutPlugin(md) {
    md.core.ruler.after('block', 'github_callouts', function githubCallouts(state) {
      const tokens = state.tokens;
      for (let i = 0; i < tokens.length; i++) {
        if (tokens[i].type !== 'blockquote_open') continue;
        // Look at first inline token inside this blockquote (must be direct child paragraph).
        if (i + 2 >= tokens.length) continue;
        if (tokens[i + 1].type !== 'paragraph_open' || tokens[i + 2].type !== 'inline') continue;
        const inlineTok = tokens[i + 2];
        const m = inlineTok.content.match(/^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:[ \t]*\n|[ \t]+|[ \t]*$)/i);
        if (!m) continue;
        const kind = m[1].toLowerCase();
        const meta = CALLOUT_META[kind];
        if (!meta) continue;

        // Find matching blockquote_close using nesting depth.
        let depth = 1;
        let closeIdx = -1;
        for (let j = i + 1; j < tokens.length; j++) {
          if (tokens[j].type === 'blockquote_open') depth++;
          else if (tokens[j].type === 'blockquote_close') {
            depth--;
            if (depth === 0) { closeIdx = j; break; }
          }
        }
        if (closeIdx < 0) continue;

        // Rewrite opening/closing tokens to callout div.
        tokens[i].type = 'callout_open';
        tokens[i].tag = 'div';
        tokens[i].meta = { kind: kind, label: meta.label, icon: meta.icon };
        tokens[closeIdx].type = 'callout_close';
        tokens[closeIdx].tag = 'div';

        // Strip [!KIND] marker from first inline token and its children.
        inlineTok.content = inlineTok.content.slice(m[0].length);
        if (inlineTok.children && inlineTok.children.length > 0) {
          const first = inlineTok.children[0];
          if (first.type === 'text') {
            const cm = first.content.match(/^\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*$/i);
            if (cm) {
              inlineTok.children.shift();
              if (inlineTok.children.length > 0 && (inlineTok.children[0].type === 'softbreak' || inlineTok.children[0].type === 'hardbreak')) {
                inlineTok.children.shift();
              }
            } else {
              first.content = first.content.replace(/^\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*/i, '');
            }
          }
        }
        // Remove empty leading paragraph ONLY when the [!KIND] tag was alone.
        if (!inlineTok.content.trim() && tokens[i + 3] && tokens[i + 3].type === 'paragraph_close') {
          tokens.splice(i + 1, 3);
        }
      }
    });

    md.renderer.rules.callout_open = function (tokens, idx) {
      const m = tokens[idx].meta || { kind: 'note', label: 'NOTE', icon: 'ℹ' };
      return (
        '<div class="callout callout-' + escHtml(m.kind) + '" data-callout="' + escHtml(m.kind) + '">' +
          '<div class="callout-hd">' +
            '<span class="callout-icon" aria-hidden="true">' + escHtml(m.icon) + '</span>' +
            '<span>' + escHtml(m.label) + '</span>' +
          '</div>' +
          '<div class="callout-body">'
      );
    };
    md.renderer.rules.callout_close = function () {
      return '</div></div>';
    };
  }

  // 5. Build singleton markdown-it instance with Code Cards 2.0, Tables 2.0, safe Images/Links.
  let mdInstance = null;
  function getMd() {
    if (mdInstance) return mdInstance;
    if (!global.markdownit) {
      throw new Error('markdown-it vendor bundle failed to load');
    }
    const md = global.markdownit({
      html: false,
      linkify: true,
      typographer: false,
      breaks: false
    });

    md.use(disableUnderscoreEmphasisPlugin);
    md.use(safeTableBrPlugin);
    md.use(mathPlugin);
    md.use(calloutPlugin);

    // Strip inline style="text-align:..." on table cells -> CSS class (keeps zero inline styles!)
    const origThOpen = md.renderer.rules.th_open;
    const origTdOpen = md.renderer.rules.td_open;
    function alignClassRule(origRule, fallbackTag) {
      return function (tokens, idx, options, env, self) {
        const tok = tokens[idx];
        const st = tok.attrGet('style');
        if (st) {
          tok.attrs = (tok.attrs || []).filter(function (pair) { return pair[0] !== 'style'; });
          if (/right/i.test(st)) tok.attrJoin('class', 'align-right');
          else if (/center/i.test(st)) tok.attrJoin('class', 'align-center');
        }
        return origRule ? origRule(tokens, idx, options, env, self) : self.renderToken(tokens, idx, options);
      };
    }
    md.renderer.rules.th_open = alignClassRule(origThOpen, 'th');
    md.renderer.rules.td_open = alignClassRule(origTdOpen, 'td');

    // Tables 2.0 wrapper + toolbar
    md.renderer.rules.table_open = function (tokens, idx, options, env, self) {
      return (
        '<div class="table-card" data-table-final="0">' +
          '<div class="table-card-hd">' +
            '<span>TABLE</span>' +
            '<div class="table-actions">' +
              '<button type="button" class="tbl-btn" data-copy-table="md">[COPY MD]</button>' +
              '<button type="button" class="tbl-btn" data-copy-table="csv">[COPY CSV]</button>' +
              '<button type="button" class="code-btn" data-png-table="1" title="Export crisp high-DPI PNG">[PNG]</button>' +
            '</div>' +
          '</div>' +
          '<div class="md-table-wrap">' +
          '<table class="md-table">'
      );
    };
    md.renderer.rules.table_close = function () {
      return '</table></div></div>';
    };

    // Safe Images: NEVER fetch remote http(s) images! Render pixel link chip instead.
    md.renderer.rules.image = function (tokens, idx, options, env, self) {
      const tok = tokens[idx];
      const src = tok.attrGet('src') || '';
      const alt = self.renderInlineAsText(tok.children || [], options, env) || 'image';
      if (isLocalOrDataImg(src)) {
        return '<img class="md-img" src="' + escHtml(src) + '" alt="' + escHtml(alt) + '" loading="lazy">';
      }
      if (isRemoteUrl(src)) {
        const href = src.startsWith('//') ? ('https:' + src) : src;
        return (
          '<span class="img-chip-wrap">' +
            '<a class="img-link-chip" href="' + escHtml(href) + '" target="_blank" rel="noopener noreferrer">' +
              '🖼 IMG: ' + escHtml(alt) + ' ↗' +
            '</a>' +
            '<button type="button" class="img-load-btn" data-load-img-url="' + escHtml(href) + '" data-load-img-alt="' + escHtml(alt) + '" title="Load image safely through local verified proxy">[LOAD]</button>' +
          '</span>'
        );
      }
      return '<span class="img-blocked-chip">[IMG: ' + escHtml(alt) + ']</span>';
    };

    // Safe Links: http(s)/mailto/relative only, always noopener noreferrer on external.
    const origLinkOpen = md.renderer.rules.link_open;
    md.renderer.rules.link_open = function (tokens, idx, options, env, self) {
      const tok = tokens[idx];
      const href = tok.attrGet('href') || '';
      if (!isSafeHref(href)) {
        return '<span class="blocked-link">';
      }
      if (/^https?:/i.test(href)) {
        tok.attrSet('target', '_blank');
        tok.attrSet('rel', 'noopener noreferrer');
      }
      return origLinkOpen ? origLinkOpen(tokens, idx, options, env, self) : self.renderToken(tokens, idx, options);
    };
    const origLinkClose = md.renderer.rules.link_close;
    md.renderer.rules.link_close = function (tokens, idx, options, env, self) {
      // Match blocked link open heuristically by checking paired open token.
      let depth = 0;
      for (let j = idx - 1; j >= 0; j--) {
        if (tokens[j].type === 'link_close') depth++;
        else if (tokens[j].type === 'link_open') {
          if (depth === 0) {
            if (!isSafeHref(tokens[j].attrGet('href') || '')) return '</span>';
            break;
          }
          depth--;
        }
      }
      return origLinkClose ? origLinkClose(tokens, idx, options, env, self) : self.renderToken(tokens, idx, options);
    };

    // Code Cards 2.0 + Offline Diagram Cards (mermaid / chart)
    md.renderer.rules.fence = function (tokens, idx) {
      const tok = tokens[idx];
      const rawLang = (tok.info || '').trim().split(/\s+/)[0] || '';
      const lang = normLang(rawLang);
      const dispLang = (rawLang || 'text').toUpperCase();
      let code = tok.content || '';
      if (code.endsWith('\n')) code = code.slice(0, -1);
      const lineCount = code ? code.split('\n').length : 0;

      if (lang === 'mermaid' || lang === 'chart') {
        const isChart = lang === 'chart';
        const stateAttr = isChart ? 'data-chart-state="pending"' : 'data-mermaid-state="pending"';
        const codeLang = isChart ? 'json' : 'mermaid';
        let codeInner = escHtml(code);
        if (isChart && global.hljs && global.hljs.getLanguage && global.hljs.getLanguage('json')) {
          try {
            codeInner = global.hljs.highlight(code, { language: 'json', ignoreIllegals: true }).value;
          } catch (_) {
            codeInner = escHtml(code);
          }
        }
        return (
          '<div class="diagram-card ' + (isChart ? 'chart-card' : 'mermaid-card') + '" data-diagram-kind="' + lang + '" ' + stateAttr + ' data-lang="' + lang + '" data-line-count="' + lineCount + '">' +
            '<div class="diagram-card-hd">' +
              '<span class="diag-title-wrap">' +
                '<span class="code-lang">' + (isChart ? 'CHART' : 'MERMAID') + '</span>' +
                '<span class="diag-syntax-note" hidden>syntax</span>' +
              '</span>' +
              '<div class="code-actions">' +
                '<span class="diag-mode-seg" role="group" aria-label="Diagram view mode" hidden>' +
                  '<button type="button" class="code-btn diag-mode-btn active" data-diagram-mode="visual">' + (isChart ? 'CHART' : 'DIAGRAM') + '</button>' +
                  '<button type="button" class="code-btn diag-mode-btn" data-diagram-mode="code">' + (isChart ? 'JSON' : 'CODE') + '</button>' +
                '</span>' +
                '<button type="button" class="code-btn" data-zoom-diagram="1" hidden>[ZOOM]</button>' +
                '<button type="button" class="code-btn" data-png-diagram="1" title="Export crisp high-DPI PNG" hidden>[PNG]</button>' +
                '<button type="button" class="code-btn" data-copy-diagram="1">[COPY]</button>' +
              '</div>' +
            '</div>' +
            '<div class="diagram-preview" hidden></div>' +
            '<div class="diagram-code"><pre><code class="hljs language-' + codeLang + '">' + codeInner + '</code></pre></div>' +
          '</div>'
        );
      }

      let innerHtml = '';
      if (lang === 'diff') {
        const lines = code.split('\n');
        innerHtml = lines.map(function (ln) {
          let cls = 'diff-line';
          if (ln.startsWith('+++') || ln.startsWith('---') || ln.startsWith('diff --git')) cls += ' diff-meta';
          else if (ln.startsWith('@@')) cls += ' diff-hunk';
          else if (ln.startsWith('+')) cls += ' diff-add';
          else if (ln.startsWith('-')) cls += ' diff-del';
          return '<span class="' + cls + '">' + escHtml(ln || ' ') + '</span>';
        }).join('\n');
      } else if (global.hljs && lang !== 'text' && global.hljs.getLanguage && global.hljs.getLanguage(lang)) {
        try {
          innerHtml = global.hljs.highlight(code, { language: lang, ignoreIllegals: true }).value;
        } catch (_) {
          innerHtml = escHtml(code);
        }
      } else {
        innerHtml = escHtml(code);
      }

      const autoCollapse = lineCount > 30;
      const colLabel = autoCollapse ? ('[EXPAND ' + lineCount + ' LINES]') : '[COLLAPSE]';
      return (
        '<div class="code-card' + (autoCollapse ? ' is-collapsed' : '') + '" data-lang="' + escHtml(lang) + '" data-line-count="' + lineCount + '">' +
          '<div class="code-card-hd">' +
            '<span class="code-lang">' + escHtml(dispLang) + (lineCount > 0 ? (' · ' + lineCount + 'L') : '') + '</span>' +
            '<div class="code-actions">' +
              '<button type="button" class="code-btn" data-wrap-code="1">[WRAP]</button>' +
              '<button type="button" class="code-btn" data-collapse-code="1">' + escHtml(colLabel) + '</button>' +
              '<button type="button" class="code-btn" data-copy-code="1">[COPY]</button>' +
            '</div>' +
          '</div>' +
          '<pre><code class="hljs language-' + escHtml(lang) + '">' + innerHtml + '</code></pre>' +
        '</div>'
      );
    };

    mdInstance = md;
    return md;
  }

  // ---- Single safe DOMPurify innerHTML sink + KaTeX DOM hydration ----
  function hydrateKatex(root) {
    if (!root || !global.katex) return;
    const nodes = root.querySelectorAll('.ms-math-inline[data-tex], .ms-math-block[data-tex]');
    nodes.forEach(function (node) {
      if (node.dataset.katexDone === '1') return;
      const tex = node.getAttribute('data-tex') || '';
      const displayMode = node.classList.contains('ms-math-block');
      try {
        global.katex.render(tex, node, Object.assign({ displayMode: displayMode }, KATEX_OPTS));
      } catch (_) {
        node.textContent = tex;
      }
      node.dataset.katexDone = '1';
    });
  }

  function sanitizeHtml(rawHtml) {
    ensurePurifyHooks();
    if (!global.DOMPurify) {
      return escHtml(rawHtml);
    }
    return global.DOMPurify.sanitize(rawHtml, PURIFY_CONFIG);
  }

  function sanitizeSvg(rawSvg) {
    ensurePurifyHooks();
    if (!global.DOMPurify) return '';
    return global.DOMPurify.sanitize(String(rawSvg || ''), SVG_PURIFY_CONFIG);
  }

  // ---- Offline Mermaid (11.x, strict, htmlLabels:false) + Zero-Dep Pixel CRT SVG Charts ----
  let mermaidInited = false;
  let mermaidSeq = 0;
  let mermaidQueue = Promise.resolve();
  const mermaidCache = new Map();
  const MERMAID_CACHE_MAX = 64;

  function ensureMermaidInit() {
    if (mermaidInited) return true;
    if (!global.mermaid || typeof global.mermaid.initialize !== 'function') return false;
    try {
      global.mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        htmlLabels: false,
        flowchart: { htmlLabels: false },
        theme: 'dark',
        themeVariables: {
          darkMode: true,
          background: '#12161b',
          primaryColor: '#1a232e',
          primaryTextColor: '#e6edea',
          primaryBorderColor: '#39d353',
          secondaryColor: '#162230',
          secondaryTextColor: '#e6edea',
          secondaryBorderColor: '#58a6ff',
          tertiaryColor: '#241f14',
          tertiaryTextColor: '#e6edea',
          tertiaryBorderColor: '#f2c14e',
          lineColor: '#58a6ff',
          textColor: '#e6edea',
          mainBkg: '#1a232e',
          nodeBorder: '#39d353',
          clusterBkg: '#121a24',
          clusterBorder: '#58a6ff',
          defaultLinkColor: '#58a6ff',
          titleColor: '#e6edea',
          edgeLabelBackground: '#12161b',
          actorBkg: '#1a232e',
          actorBorder: '#39d353',
          actorTextColor: '#e6edea',
          actorLineColor: '#58a6ff',
          signalColor: '#e6edea',
          signalTextColor: '#e6edea',
          labelBoxBkgColor: '#1a232e',
          labelBoxBorderColor: '#f2c14e',
          labelTextColor: '#e6edea',
          loopTextColor: '#f2c14e',
          noteBkgColor: '#241f14',
          noteBorderColor: '#f2c14e',
          noteTextColor: '#e6edea',
          fontFamily: 'ui-monospace, "Cascadia Mono", Consolas, "Liberation Mono", monospace',
          fontSize: '13px'
        },
        fontFamily: 'ui-monospace, "Cascadia Mono", Consolas, "Liberation Mono", monospace'
      });
      mermaidInited = true;
      return true;
    } catch (_) {
      return false;
    }
  }

  function setDiagramVisual(card, cleanSvg, kindLabel) {
    const preview = card.querySelector('.diagram-preview');
    const codeBox = card.querySelector('.diagram-code');
    const seg = card.querySelector('.diag-mode-seg');
    const zoomBtn = card.querySelector('button[data-zoom-diagram]');
    const pngBtn = card.querySelector('button[data-png-diagram]');
    const note = card.querySelector('.diag-syntax-note');
    const langEl = card.querySelector('.code-lang');
    if (!preview || !cleanSvg || !/<svg\b/i.test(cleanSvg)) return false;

    preview.innerHTML = cleanSvg;
    // Belt-and-suspenders removal of any disallowed embedded tags.
    preview.querySelectorAll('foreignObject, script, iframe, object, embed').forEach(function (n) { n.remove(); });
    const svgEl = preview.querySelector('svg');
    if (!svgEl) {
      preview.innerHTML = '';
      return false;
    }
    svgEl.classList.add('diag-svg');
    svgEl.removeAttribute('onload');
    svgEl.removeAttribute('onerror');
    svgEl.removeAttribute('onclick');
    if (langEl && kindLabel) langEl.textContent = kindLabel;
    if (note) note.hidden = true;
    preview.hidden = false;
    if (codeBox) codeBox.hidden = true;
    if (seg) {
      seg.hidden = false;
      seg.querySelectorAll('.diag-mode-btn').forEach(function (b) {
        b.classList.toggle('active', b.dataset.diagramMode === 'visual');
      });
    }
    if (zoomBtn) zoomBtn.hidden = false;
    if (pngBtn) {
      pngBtn.hidden = false;
      pngBtn.disabled = false;
    }
    return true;
  }

  function markDiagramSyntaxError(card, attrKey, errMsg) {
    card.setAttribute(attrKey, 'error');
    const note = card.querySelector('.diag-syntax-note');
    const preview = card.querySelector('.diagram-preview');
    const codeBox = card.querySelector('.diagram-code');
    const seg = card.querySelector('.diag-mode-seg');
    const zoomBtn = card.querySelector('button[data-zoom-diagram]');
    const pngBtn = card.querySelector('button[data-png-diagram]');
    if (preview) {
      preview.hidden = true;
      preview.innerHTML = '';
    }
    if (codeBox) codeBox.hidden = false;
    if (seg) seg.hidden = true;
    if (zoomBtn) zoomBtn.hidden = true;
    if (pngBtn) {
      pngBtn.hidden = true;
      pngBtn.disabled = true;
    }
    if (note) {
      note.hidden = false;
      note.textContent = 'syntax';
      note.title = String(errMsg || 'Invalid syntax');
    }
  }

  function cleanupMermaidTempNodes(renderId) {
    if (typeof document === 'undefined') return;
    [renderId, 'd' + renderId].forEach(function (id) {
      const stray = document.getElementById(id);
      if (stray && stray.parentNode === document.body) {
        stray.remove();
      }
    });
  }

  function hydrateMermaidCard(card) {
    if (!card || card.dataset.mermaidState === 'ready' || card.dataset.mermaidState === 'error' || card.dataset.mermaidState === 'rendering') {
      return;
    }
    const codeEl = card.querySelector('.diagram-code pre code');
    const src = codeEl ? String(codeEl.textContent || '').trim() : '';
    if (!src) {
      markDiagramSyntaxError(card, 'data-mermaid-state', 'Empty diagram');
      return;
    }
    if (mermaidCache.has(src)) {
      if (setDiagramVisual(card, mermaidCache.get(src), 'MERMAID')) {
        card.dataset.mermaidState = 'ready';
      } else {
        markDiagramSyntaxError(card, 'data-mermaid-state', 'Sanitized SVG empty');
      }
      return;
    }
    if (!ensureMermaidInit() || typeof global.mermaid.render !== 'function') {
      markDiagramSyntaxError(card, 'data-mermaid-state', 'Mermaid unavailable');
      return;
    }
    card.dataset.mermaidState = 'rendering';
    mermaidQueue = mermaidQueue.then(async function () {
      if (!card.isConnected) return;
      if (mermaidCache.has(src)) {
        if (setDiagramVisual(card, mermaidCache.get(src), 'MERMAID')) {
          card.dataset.mermaidState = 'ready';
        }
        return;
      }
      const renderId = 'ms-mmd-' + (++mermaidSeq);
      try {
        const res = await global.mermaid.render(renderId, src);
        const rawSvg = (res && typeof res === 'object') ? res.svg : String(res || '');
        const cleanSvg = sanitizeSvg(rawSvg);
        if (!cleanSvg || !/<svg\b/i.test(cleanSvg)) {
          throw new Error('Empty SVG output');
        }
        if (mermaidCache.size >= MERMAID_CACHE_MAX) {
          const oldest = mermaidCache.keys().next().value;
          if (oldest !== undefined) mermaidCache.delete(oldest);
        }
        mermaidCache.set(src, cleanSvg);
        if (!card.isConnected) return;
        if (setDiagramVisual(card, cleanSvg, 'MERMAID')) {
          card.dataset.mermaidState = 'ready';
        } else {
          markDiagramSyntaxError(card, 'data-mermaid-state', 'Sanitized SVG empty');
        }
      } catch (err) {
        if (card.isConnected) {
          markDiagramSyntaxError(card, 'data-mermaid-state', err && err.message ? err.message : String(err));
        }
      } finally {
        cleanupMermaidTempNodes(renderId);
      }
    });
  }

  function niceNum(range, round) {
    const absR = Math.max(Math.abs(range), 1e-9);
    const exp = Math.floor(Math.log10(absR));
    const frac = absR / Math.pow(10, exp);
    let niceFrac;
    if (round) {
      if (frac < 1.5) niceFrac = 1;
      else if (frac < 3) niceFrac = 2;
      else if (frac < 7) niceFrac = 5;
      else niceFrac = 10;
    } else {
      if (frac <= 1) niceFrac = 1;
      else if (frac <= 2) niceFrac = 2;
      else if (frac <= 5) niceFrac = 5;
      else niceFrac = 10;
    }
    return niceFrac * Math.pow(10, exp);
  }

  function fmtChartVal(v) {
    if (!Number.isFinite(v)) return '';
    if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(Math.abs(v) % 1e6 === 0 ? 0 : 1) + 'M';
    if (Math.abs(v) >= 1e4) return (v / 1e3).toFixed(Math.abs(v) % 1e3 === 0 ? 0 : 1) + 'k';
    if (Math.abs(v) >= 100 || Math.abs(v - Math.round(v)) < 1e-6) return String(Math.round(v));
    if (Math.abs(v) >= 10) return v.toFixed(1).replace(/\.0$/, '');
    return v.toFixed(2).replace(/\.?0+$/, '');
  }

  function truncLabel(s, maxLen) {
    const txt = String(s == null ? '' : s);
    return txt.length > maxLen ? (txt.slice(0, Math.max(1, maxLen - 1)) + '…') : txt;
  }

  function parseChartNum(raw) {
    if (raw === null || raw === undefined || raw === '') return null;
    if (typeof raw === 'number') return Number.isFinite(raw) ? raw : null;
    const cleaned = String(raw).trim().replace(/%/g, '').replace(/\s+/g, '').replace(',', '.');
    const n = Number(cleaned);
    return Number.isFinite(n) ? n : null;
  }

  function safeHexColor(c, fallback) {
    return (typeof c === 'string' && /^#[0-9a-fA-F]{6}$/.test(c.trim())) ? c.trim() : fallback;
  }

  function buildCrtChartSvg(spec) {
    if (!spec || typeof spec !== 'object' || Array.isArray(spec)) {
      throw new Error('Chart spec must be a JSON object');
    }
    const rawTypeIn = String(spec.type || 'bar').trim().toLowerCase();
    const typeAlias = {
      bar: 'bar',
      column: 'bar',
      hbar: 'hbar',
      barh: 'hbar',
      horizontal: 'hbar',
      horizontal_bar: 'hbar',
      'horizontal-bar': 'hbar',
      line: 'line',
      area: 'line',
      pie: 'pie',
      donut: 'pie',
      doughnut: 'pie',
      ring: 'pie'
    };
    let rawType = typeAlias[rawTypeIn];
    if (!rawType) {
      throw new Error('Unsupported chart type: ' + rawTypeIn);
    }
    const rawLabels = Array.isArray(spec.labels) ? spec.labels : (Array.isArray(spec.categories) ? spec.categories : null);
    if (!rawLabels || rawLabels.length === 0) {
      throw new Error('Chart requires non-empty "labels" array');
    }
    const labels = rawLabels.slice(0, 60).map(function (x) { return String(x == null ? '' : x); });
    const notes = Array.isArray(spec.notes) ? spec.notes.map(function (x) { return x == null ? '' : String(x).trim(); }) : [];
    const customColors = Array.isArray(spec.colors) ? spec.colors : [];

    let series = [];
    if (Array.isArray(spec.series) && spec.series.length > 0) {
      series = spec.series.slice(0, 8).map(function (s, idx) {
        const arr = s && typeof s === 'object' ? (Array.isArray(s.values) ? s.values : (Array.isArray(s.data) ? s.data : null)) : null;
        if (!arr) {
          throw new Error('Each series requires a "values" array');
        }
        return {
          name: s.name != null ? String(s.name) : ('Series ' + (idx + 1)),
          values: labels.map(function (_, i) { return parseChartNum(arr[i]); })
        };
      });
    } else if (Array.isArray(spec.values) || Array.isArray(spec.data)) {
      const arr = Array.isArray(spec.values) ? spec.values : spec.data;
      series = [{
        name: spec.name != null ? String(spec.name) : '',
        values: labels.map(function (_, i) { return parseChartNum(arr[i]); })
      }];
    } else {
      throw new Error('Chart requires "series" or "values" array');
    }

    const allNums = [];
    series.forEach(function (s) {
      s.values.forEach(function (v) { if (v !== null) allNums.push(v); });
    });
    if (allNums.length === 0) {
      throw new Error('Chart has no finite numeric values');
    }

    // Auto-switch single-series bar charts with long category names (e.g. party names) to clean horizontal bars!
    if (rawType === 'bar' && series.length === 1 && labels.some(function (l) { return l.length > 15; })) {
      rawType = 'hbar';
    }

    const title = spec.title != null ? String(spec.title).trim() : '';
    const unit = spec.unit != null ? String(spec.unit).trim() : '';
    const monoFont = 'ui-monospace, Consolas, monospace';

    // ---- Horizontal Pixel Bar Chart (hbar): ideal for rankings, elections & long labels ----
    if (rawType === 'hbar') {
      const vals = series[0].values;
      const maxVal = Math.max(1e-9, Math.max.apply(null, vals.map(function (v) { return Math.max(0, v || 0); })));
      const W = 680;
      const padTop = title ? 46 : 22;
      const rowH = 38;
      const padBottom = 18;
      const maxLabelChars = Math.min(28, Math.max(10, Math.max.apply(null, labels.map(function (l) { return l.length; }))));
      const padLeft = Math.min(220, Math.max(110, Math.round(maxLabelChars * 7.2) + 20));
      const hasNotes = notes.some(function (n) { return n.length > 0; });
      const padRight = hasNotes ? 156 : 86;
      const barMaxW = Math.max(140, W - padLeft - padRight);
      const H = padTop + labels.length * rowH + padBottom;
      const parts = [];
      parts.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="' + escHtml(title || 'horizontal bar chart') + '">');
      parts.push('<rect x="0.5" y="0.5" width="' + (W - 1) + '" height="' + (H - 1) + '" fill="#0d1116" stroke="#2c3745" stroke-width="1"/>');
      if (title) {
        parts.push('<text x="16" y="26" fill="#e6edea" font-family="' + monoFont + '" font-size="13.5" font-weight="700">' + escHtml(truncLabel(title, 58)) + '</text>');
      }
      if (unit) {
        parts.push('<text x="' + (W - 16) + '" y="' + (title ? 26 : 14) + '" text-anchor="end" fill="#8fa49c" font-family="' + monoFont + '" font-size="10.5">' + escHtml(truncLabel(unit, 16)) + '</text>');
      }
      for (let i = 0; i < labels.length; i++) {
        const val = vals[i];
        const y = padTop + i * rowH;
        const barY = y + 7;
        const barH = 20;
        const color = safeHexColor(customColors[i], CHART_PALETTE[i % CHART_PALETTE.length]);
        const frac = val !== null && val > 0 ? Math.min(1, val / maxVal) : 0;
        const bw = Math.max(frac > 0 ? 4 : 0, Math.round(frac * barMaxW));
        // Subtle row separator
        if (i > 0) {
          parts.push('<line x1="14" y1="' + (y - 1.5) + '" x2="' + (W - 14) + '" y2="' + (y - 1.5) + '" stroke="#171f28" stroke-width="1" shape-rendering="crispEdges"/>');
        }
        // Left label
        parts.push('<text x="' + (padLeft - 12) + '" y="' + (barY + 14) + '" text-anchor="end" fill="#dce5e1" font-family="' + monoFont + '" font-size="11.5" font-weight="600">' + escHtml(truncLabel(labels[i], 28)) + '</text>');
        // Dark pixel track
        parts.push('<rect x="' + padLeft + '" y="' + barY + '" width="' + barMaxW + '" height="' + barH + '" fill="#151c25" stroke="#232e3b" stroke-width="1" shape-rendering="crispEdges"/>');
        // Filled pixel bar + crisp top highlight
        if (bw > 0) {
          parts.push('<rect x="' + (padLeft + 1) + '" y="' + (barY + 1) + '" width="' + Math.max(2, bw - 1) + '" height="' + (barH - 2) + '" fill="' + color + '" fill-opacity="0.9" shape-rendering="crispEdges"/>');
          parts.push('<rect x="' + (padLeft + 1) + '" y="' + (barY + 1) + '" width="' + Math.max(2, bw - 1) + '" height="2" fill="#ffffff" fill-opacity="0.32" shape-rendering="crispEdges"/>');
        }
        // Right value + optional note (e.g. "66.48 % · 20 Mandate")
        const valText = val !== null ? (fmtChartVal(val) + (unit ? (' ' + unit) : '')) : '–';
        const noteText = notes[i] ? (' · ' + truncLabel(notes[i], 14)) : '';
        parts.push('<text x="' + (padLeft + barMaxW + 10) + '" y="' + (barY + 14) + '" fill="#e6edea" font-family="' + monoFont + '" font-size="11" font-weight="700">' + escHtml(valText) + (noteText ? '<tspan fill="#8fa49c" font-weight="400">' + escHtml(noteText) + '</tspan>' : '') + '</text>');
      }
      parts.push('</svg>');
      return { svg: parts.join(''), type: 'hbar' };
    }

    // ---- Pixel Donut / Pie Chart (pie): ideal for vote shares & budget splits ----
    if (rawType === 'pie') {
      const vals = series[0].values.map(function (v) { return v !== null && v > 0 ? v : 0; });
      const total = vals.reduce(function (a, b) { return a + b; }, 0);
      if (total <= 0) throw new Error('Pie chart requires positive numeric values');
      const W = 680;
      const padTop = title ? 44 : 20;
      const legendRows = Math.min(labels.length, 10);
      const H = Math.max(padTop + 216, padTop + legendRows * 26 + 32);
      const cx = 148;
      const cy = padTop + Math.round((H - padTop) / 2) - 4;
      const rOut = 84;
      const rIn = 44;
      const parts = [];
      parts.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="' + escHtml(title || 'pie chart') + '">');
      parts.push('<rect x="0.5" y="0.5" width="' + (W - 1) + '" height="' + (H - 1) + '" fill="#0d1116" stroke="#2c3745" stroke-width="1"/>');
      if (title) {
        parts.push('<text x="16" y="26" fill="#e6edea" font-family="' + monoFont + '" font-size="13.5" font-weight="700">' + escHtml(truncLabel(title, 58)) + '</text>');
      }
      let angle = -Math.PI / 2;
      for (let i = 0; i < labels.length; i++) {
        const v = vals[i];
        if (v <= 0) continue;
        const frac = v / total;
        const color = safeHexColor(customColors[i], CHART_PALETTE[i % CHART_PALETTE.length]);
        if (frac >= 0.9999) {
          parts.push('<circle cx="' + cx + '" cy="' + cy + '" r="' + rOut + '" fill="' + color + '" fill-opacity="0.92"/>');
        } else {
          const a2 = angle + frac * Math.PI * 2;
          const x1 = cx + rOut * Math.cos(angle);
          const y1 = cy + rOut * Math.sin(angle);
          const x2 = cx + rOut * Math.cos(a2);
          const y2 = cy + rOut * Math.sin(a2);
          const largeArc = frac > 0.5 ? 1 : 0;
          parts.push(
            '<path d="M ' + cx + ' ' + cy + ' L ' + x1.toFixed(2) + ' ' + y1.toFixed(2) + ' A ' + rOut + ' ' + rOut + ' 0 ' + largeArc + ' 1 ' + x2.toFixed(2) + ' ' + y2.toFixed(2) + ' Z" fill="' + color + '" fill-opacity="0.92" stroke="#0d1116" stroke-width="2"/>'
          );
          angle = a2;
        }
      }
      // Inner CRT cutout
      parts.push('<circle cx="' + cx + '" cy="' + cy + '" r="' + rIn + '" fill="#0d1116" stroke="#2c3745" stroke-width="1"/>');
      parts.push('<text x="' + cx + '" y="' + (cy + 4) + '" text-anchor="middle" fill="#cfe0d9" font-family="' + monoFont + '" font-size="12" font-weight="700">' + escHtml(fmtChartVal(total) + (unit ? (' ' + unit) : '')) + '</text>');

      // Right-side aligned legend
      const lx = 268;
      const lyStart = padTop + Math.max(16, Math.round(((H - padTop) - legendRows * 26) / 2));
      for (let i = 0; i < legendRows; i++) {
        const v = vals[i];
        const pct = ((v / total) * 100).toFixed(1) + '%';
        const color = safeHexColor(customColors[i], CHART_PALETTE[i % CHART_PALETTE.length]);
        const ly = lyStart + i * 26;
        parts.push('<rect x="' + lx + '" y="' + (ly - 9) + '" width="10" height="10" fill="' + color + '" shape-rendering="crispEdges"/>');
        parts.push('<text x="' + (lx + 16) + '" y="' + ly + '" fill="#dce5e1" font-family="' + monoFont + '" font-size="11.5" font-weight="600">' + escHtml(truncLabel(labels[i], 24)) + '</text>');
        const detail = (unit === '%' ? (fmtChartVal(v) + '%') : (fmtChartVal(v) + (unit ? (' ' + unit) : '') + ' (' + pct + ')')) + (notes[i] ? (' · ' + truncLabel(notes[i], 12)) : '');
        parts.push('<text x="' + (W - 18) + '" y="' + ly + '" text-anchor="end" fill="#9fb5ad" font-family="' + monoFont + '" font-size="11">' + escHtml(detail) + '</text>');
      }
      parts.push('</svg>');
      return { svg: parts.join(''), type: 'pie' };
    }

    const showLegend = series.length > 1 || (series.length === 1 && !!series[0].name);

    let dataMin = Math.min.apply(null, allNums);
    let dataMax = Math.max.apply(null, allNums);
    if (rawType === 'bar') {
      if (dataMin > 0) dataMin = 0;
      if (dataMax < 0) dataMax = 0;
    }
    if (dataMin === dataMax) {
      dataMax = dataMin === 0 ? 1 : dataMin + Math.abs(dataMin) * 0.25;
      if (dataMin > 0) dataMin = 0;
    }

    const tickTarget = 4;
    const niceRange = niceNum(dataMax - dataMin, false);
    const step = niceNum(niceRange / tickTarget, true);
    const yMin = Math.floor(dataMin / step) * step;
    const yMax = Math.ceil(dataMax / step) * step;
    const ySpan = Math.max(yMax - yMin, 1e-9);

    const W = 640;
    const padTop = title ? 44 : 20;
    const legendH = showLegend ? 26 : 0;
    const padBottom = 42 + legendH;
    const padLeft = 64;
    const padRight = 22;
    const plotW = W - padLeft - padRight;
    const plotH = 196;
    const H = padTop + plotH + padBottom;

    const yToPx = function (val) {
      return padTop + plotH - ((val - yMin) / ySpan) * plotH;
    };
    const zeroY = Math.min(padTop + plotH, Math.max(padTop, yToPx(0)));

    const parts = [];
    parts.push(
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="' + escHtml(title || (rawType + ' chart')) + '">'
    );
    parts.push('<rect x="0.5" y="0.5" width="' + (W - 1) + '" height="' + (H - 1) + '" fill="#0d1116" stroke="#2c3745" stroke-width="1"/>');

    if (title) {
      parts.push(
        '<text x="' + padLeft + '" y="24" fill="#e6edea" font-family="' + monoFont + '" font-size="13" font-weight="700">' + escHtml(truncLabel(title, 56)) + '</text>'
      );
      if (unit) {
        parts.push(
          '<text x="' + (W - padRight) + '" y="24" text-anchor="end" fill="#8fa49c" font-family="' + monoFont + '" font-size="10">' + escHtml(truncLabel(unit, 16)) + '</text>'
        );
      }
    } else if (unit) {
      parts.push(
        '<text x="' + (W - padRight) + '" y="13" text-anchor="end" fill="#8fa49c" font-family="' + monoFont + '" font-size="10">' + escHtml(truncLabel(unit, 16)) + '</text>'
      );
    }

    // Horizontal CRT gridlines & Y ticks.
    const tickCount = Math.min(8, Math.max(1, Math.round((yMax - yMin) / step)));
    for (let t = 0; t <= tickCount; t++) {
      const val = yMin + t * step;
      const py = Math.round(yToPx(val)) + 0.5;
      const isZero = Math.abs(val) < step * 1e-6;
      parts.push(
        '<line x1="' + padLeft + '" y1="' + py + '" x2="' + (W - padRight) + '" y2="' + py + '" stroke="' + (isZero ? '#495a6b' : '#1f2833') + '" stroke-width="1"' + (isZero ? '' : ' stroke-dasharray="3,3"') + ' shape-rendering="crispEdges"/>'
      );
      parts.push(
        '<text x="' + (padLeft - 8) + '" y="' + (py + 3.5) + '" text-anchor="end" fill="#8fa49c" font-family="' + monoFont + '" font-size="10">' + escHtml(fmtChartVal(val)) + '</text>'
      );
    }

    // Axes.
    parts.push('<line x1="' + (padLeft + 0.5) + '" y1="' + padTop + '" x2="' + (padLeft + 0.5) + '" y2="' + (padTop + plotH) + '" stroke="#3c4c5e" stroke-width="1" shape-rendering="crispEdges"/>');
    parts.push('<line x1="' + padLeft + '" y1="' + (padTop + plotH + 0.5) + '" x2="' + (W - padRight) + '" y2="' + (padTop + plotH + 0.5) + '" stroke="#3c4c5e" stroke-width="1" shape-rendering="crispEdges"/>');

    const slotW = plotW / labels.length;
    const maxLblChars = Math.max(4, Math.min(14, Math.floor(slotW / 6.8)));
    const labelStride = labels.length > 14 ? Math.ceil(labels.length / 10) : 1;

    if (rawType === 'bar') {
      const grpW = slotW * 0.72;
      const barGap = series.length > 1 ? 2 : 0;
      const barW = Math.max(3, (grpW - barGap * (series.length - 1)) / series.length);
      const showVals = (series.length * labels.length) <= 16;

      for (let i = 0; i < labels.length; i++) {
        const grpStart = padLeft + i * slotW + (slotW - (barW * series.length + barGap * (series.length - 1))) / 2;
        for (let sIdx = 0; sIdx < series.length; sIdx++) {
          const val = series[sIdx].values[i];
          if (val === null) continue;
          const color = CHART_PALETTE[sIdx % CHART_PALETTE.length];
          const x = grpStart + sIdx * (barW + barGap);
          const py = yToPx(val);
          const topY = Math.min(py, zeroY);
          const bh = Math.max(1.5, Math.abs(zeroY - py));
          parts.push(
            '<rect x="' + x.toFixed(1) + '" y="' + topY.toFixed(1) + '" width="' + barW.toFixed(1) + '" height="' + bh.toFixed(1) + '" fill="' + color + '" fill-opacity="0.88" shape-rendering="crispEdges"/>'
          );
          parts.push(
            '<rect x="' + x.toFixed(1) + '" y="' + topY.toFixed(1) + '" width="' + barW.toFixed(1) + '" height="1.5" fill="#e6edea" fill-opacity="0.45" shape-rendering="crispEdges"/>'
          );
          if (showVals) {
            const vY = val >= 0 ? Math.max(padTop + 9, topY - 4) : Math.min(padTop + plotH - 3, topY + bh + 10);
            parts.push(
              '<text x="' + (x + barW / 2).toFixed(1) + '" y="' + vY.toFixed(1) + '" text-anchor="middle" fill="#cfe0d9" font-family="' + monoFont + '" font-size="9.5">' + escHtml(fmtChartVal(val)) + '</text>'
            );
          }
        }
      }
    } else {
      // Line chart: pixel square vertices + subtle single-series area fill.
      for (let sIdx = 0; sIdx < series.length; sIdx++) {
        const color = CHART_PALETTE[sIdx % CHART_PALETTE.length];
        const segs = [];
        let cur = [];
        const pts = [];
        for (let i = 0; i < labels.length; i++) {
          const val = series[sIdx].values[i];
          if (val === null) {
            if (cur.length) { segs.push(cur); cur = []; }
            continue;
          }
          const px = padLeft + (i + 0.5) * slotW;
          const py = yToPx(val);
          const pt = [px, py, val];
          cur.push(pt);
          pts.push(pt);
        }
        if (cur.length) segs.push(cur);

        if (series.length === 1 && segs.length === 1 && segs[0].length >= 2) {
          const first = segs[0][0];
          const last = segs[0][segs[0].length - 1];
          const areaPts = segs[0].map(function (p) { return p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' ')
            + ' ' + last[0].toFixed(1) + ',' + zeroY.toFixed(1)
            + ' ' + first[0].toFixed(1) + ',' + zeroY.toFixed(1);
          parts.push('<polygon points="' + areaPts + '" fill="' + color + '" fill-opacity="0.14"/>');
        }

        segs.forEach(function (sg) {
          if (sg.length >= 2) {
            const linePts = sg.map(function (p) { return p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' ');
            parts.push(
              '<polyline points="' + linePts + '" fill="none" stroke="' + color + '" stroke-width="2.5" stroke-linejoin="miter" stroke-linecap="square"/>'
            );
          }
        });
        const showVals = (series.length === 1 && pts.length <= 12);
        pts.forEach(function (p) {
          parts.push(
            '<rect x="' + (p[0] - 3).toFixed(1) + '" y="' + (p[1] - 3).toFixed(1) + '" width="6" height="6" fill="' + color + '" stroke="#0d1116" stroke-width="1" shape-rendering="crispEdges"/>'
          );
          if (showVals) {
            parts.push(
              '<text x="' + p[0].toFixed(1) + '" y="' + Math.max(padTop + 9, p[1] - 8).toFixed(1) + '" text-anchor="middle" fill="#cfe0d9" font-family="' + monoFont + '" font-size="9.5">' + escHtml(fmtChartVal(p[2])) + '</text>'
            );
          }
        });
      }
    }

    // X-axis category labels.
    for (let i = 0; i < labels.length; i++) {
      if (i % labelStride !== 0 && i !== labels.length - 1) continue;
      const cx = padLeft + (i + 0.5) * slotW;
      parts.push(
        '<text x="' + cx.toFixed(1) + '" y="' + (padTop + plotH + 17) + '" text-anchor="middle" fill="#b4c8c0" font-family="' + monoFont + '" font-size="10">' + escHtml(truncLabel(labels[i], maxLblChars)) + '</text>'
      );
    }

    // Legend row.
    if (showLegend) {
      const ly = padTop + plotH + 40;
      let lx = padLeft;
      for (let sIdx = 0; sIdx < series.length; sIdx++) {
        const sName = truncLabel(series[sIdx].name || ('Series ' + (sIdx + 1)), 22);
        const color = CHART_PALETTE[sIdx % CHART_PALETTE.length];
        parts.push('<rect x="' + lx + '" y="' + (ly - 8) + '" width="9" height="9" fill="' + color + '" shape-rendering="crispEdges"/>');
        parts.push('<text x="' + (lx + 14) + '" y="' + ly + '" fill="#d6e4de" font-family="' + monoFont + '" font-size="10.5">' + escHtml(sName) + '</text>');
        lx += Math.min(150, 28 + sName.length * 6.8);
        if (lx > W - padRight - 60) break;
      }
    }

    parts.push('</svg>');
    return { svg: parts.join(''), type: rawType };
  }

  function hydrateChartCard(card) {
    if (!card || card.dataset.chartState === 'ready' || card.dataset.chartState === 'error') return;
    const codeEl = card.querySelector('.diagram-code pre code');
    const raw = codeEl ? String(codeEl.textContent || '').trim() : '';
    try {
      const spec = JSON.parse(raw);
      const built = buildCrtChartSvg(spec);
      const cleanSvg = sanitizeSvg(built.svg);
      if (setDiagramVisual(card, cleanSvg, 'CHART · ' + built.type.toUpperCase())) {
        card.dataset.chartState = 'ready';
      } else {
        throw new Error('Sanitized chart SVG empty');
      }
    } catch (err) {
      markDiagramSyntaxError(card, 'data-chart-state', err && err.message ? err.message : String(err));
    }
  }

  function hydrateDiagrams(root) {
    if (!root) return;
    root.querySelectorAll('.diagram-card[data-diagram-kind="chart"]').forEach(hydrateChartCard);
    root.querySelectorAll('.diagram-card[data-diagram-kind="mermaid"]').forEach(hydrateMermaidCard);
  }

  // 0. Escape bare '|' inside inline code spans on Markdown table rows so `x|y` stays in one cell.
  function normalizeTableCodePipes(text) {
    const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
    let inFence = false;
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (/^ {0,3}(?:`{3,}|~{3,})/.test(ln)) {
        inFence = !inFence;
        continue;
      }
      if (inFence) continue;
      if (ln.indexOf('|') < 0 || ln.indexOf('`') < 0) continue;
      // Only rewrite lines that look like table rows (contain '|' outside backticks or start/end with '|').
      let out = '';
      let inCode = false;
      let tickLen = 0;
      let j = 0;
      while (j < ln.length) {
        if (ln[j] === '`') {
          let k = j;
          while (k < ln.length && ln[k] === '`') k++;
          const run = k - j;
          if (!inCode) {
            inCode = true;
            tickLen = run;
          } else if (run === tickLen) {
            inCode = false;
            tickLen = 0;
          }
          out += ln.slice(j, k);
          j = k;
          continue;
        }
        if (inCode && ln[j] === '|' && (j === 0 || ln[j - 1] !== '\\')) {
          out += '\\|';
          j++;
          continue;
        }
        out += ln[j];
        j++;
      }
      lines[i] = out;
    }
    return lines.join('\n');
  }

  const LEADING_VERIFIED_RE = /^\s*\[(?:VERIFIED|GOAL_MET)\]\s*/;

  function stripLeadingVerified(text, opts) {
    if (opts && opts.preserveVerified) return text;
    return String(text || '').replace(LEADING_VERIFIED_RE, '');
  }

  function renderInto(targetEl, markdownText, opts) {
    if (!targetEl) return;
    const md = getMd();
    const cleanText = stripLeadingVerified(markdownText, opts);
    const rawHtml = md.render(normalizeTableCodePipes(cleanText));
    const safeHtml = sanitizeHtml(rawHtml);
    targetEl.innerHTML = safeHtml;
    hydrateKatex(targetEl);
    if (opts && opts.finalize) {
      finalizeContainer(targetEl);
    }
  }

  function renderMarkdown(markdownText, opts) {
    const md = getMd();
    const cleanText = stripLeadingVerified(markdownText, opts);
    return sanitizeHtml(md.render(normalizeTableCodePipes(cleanText)));
  }

  // Attach table sort readiness and render offline diagrams/charts on completed messages.
  function finalizeContainer(root) {
    if (!root) return;
    root.querySelectorAll('.table-card').forEach(function (card) {
      card.dataset.tableFinal = '1';
      card.querySelectorAll('thead th').forEach(function (th, idx) {
        th.dataset.sortCol = String(idx);
        th.title = 'Click to sort column';
      });
    });
    hydrateDiagrams(root);
  }

  // ---- Block-level splitter for stable block-frozen streaming ----
  function splitStableBlocks(rawText, opts) {
    const text = stripLeadingVerified(normalizeTableCodePipes(String(rawText || '').replace(/\r\n/g, '\n')), opts);
    if (!text) return { frozen: [], tail: '' };
    const lines = text.split('\n');
    const md = getMd();
    let tokens;
    try {
      tokens = md.parse(text, {});
    } catch (_) {
      return { frozen: [], tail: text };
    }

    // Collect top-level blocks with [startLine, endLine].
    const topBlocks = [];
    for (let i = 0; i < tokens.length; i++) {
      const t = tokens[i];
      if (t.level === 0 && t.map && t.nesting >= 0) {
        topBlocks.push({ start: t.map[0], end: t.map[1], type: t.type });
      }
    }
    if (topBlocks.length <= 1) {
      return { frozen: [], tail: text };
    }

    // Freeze all top-level blocks strictly before the trailing block!
    // Never freeze a block if it shares start line with the last block or is a trailing list.
    const lastBlock = topBlocks[topBlocks.length - 1];
    let freezeCount = topBlocks.length - 1;
    // Also keep one extra safety boundary if last block immediately touches previous list/fence.
    const prevBlock = topBlocks[freezeCount - 1];
    if (
      prevBlock &&
      (prevBlock.type === 'bullet_list_open' || prevBlock.type === 'ordered_list_open') &&
      lastBlock.start <= prevBlock.end + 1
    ) {
      freezeCount = Math.max(0, freezeCount - 1);
    }

    if (freezeCount === 0) {
      return { frozen: [], tail: text };
    }

    const frozen = [];
    for (let k = 0; k < freezeCount; k++) {
      const b = topBlocks[k];
      const nextStart = topBlocks[k + 1].start;
      const chunk = lines.slice(b.start, nextStart).join('\n');
      if (chunk.trim().length > 0) {
        frozen.push({ key: k + ':' + b.start + ':' + b.end, text: chunk });
      }
    }
    const tailStart = topBlocks[freezeCount].start;
    const tail = lines.slice(tailStart).join('\n');
    return { frozen: frozen, tail: tail };
  }

  // Stabilize unclosed trailing ** / ` / $$ markers while streaming so output stays calm.
  function stabilizeStreamingTail(tail) {
    let s = String(tail || '');
    if (!s) return '';
    // Count unescaped triple backticks — if odd, close cleanly so code block renders live.
    const fences = s.match(/^ {0,3}(`{3,}|~{3,})/gm) || [];
    if (fences.length % 2 === 1) {
      return s;
    }
    // Leave open $$ block math as-is (mathPlugin renders [MATH…] placeholder!).
    const ddCount = (s.match(/\$\$/g) || []).length;
    if (ddCount % 2 === 1) {
      return s;
    }
    // Close dangling single inline backtick if not inside a fence.
    const btCount = (s.match(/`/g) || []).length;
    if (btCount % 2 === 1) {
      s += '`';
    }
    return s;
  }

  // Table serialization helpers ([COPY MD] / [COPY CSV]).
  function tableToMarkdown(tableEl) {
    if (!tableEl) return '';
    const rows = Array.from(tableEl.querySelectorAll('tr'));
    if (rows.length === 0) return '';
    const out = [];
    rows.forEach(function (tr, rIdx) {
      const cells = Array.from(tr.querySelectorAll('th, td')).map(function (c) {
        return (c.textContent || '').trim().replace(/\|/g, '\\|').replace(/\n+/g, '<br>');
      });
      out.push('| ' + cells.join(' | ') + ' |');
      if (rIdx === 0 && tr.querySelector('th')) {
        const seps = cells.map(function () { return '---'; });
        out.push('| ' + seps.join(' | ') + ' |');
      }
    });
    return out.join('\n');
  }

  function tableToCsv(tableEl) {
    if (!tableEl) return '';
    const rows = Array.from(tableEl.querySelectorAll('tr'));
    return rows.map(function (tr) {
      return Array.from(tr.querySelectorAll('th, td')).map(function (c) {
        const val = (c.textContent || '').trim().replace(/\n+/g, ' ');
        return /[",\n]/.test(val) ? ('"' + val.replace(/"/g, '""') + '"') : val;
      }).join(',');
    }).join('\n');
  }

  function sortTableByColumn(tableEl, colIdx, asc) {
    const tbody = tableEl ? tableEl.querySelector('tbody') : null;
    if (!tbody) return;
    const rows = Array.from(tbody.querySelectorAll('tr'));
    rows.sort(function (a, b) {
      const va = ((a.children[colIdx] && a.children[colIdx].textContent) || '').trim();
      const vb = ((b.children[colIdx] && b.children[colIdx].textContent) || '').trim();
      const na = parseFloat(va.replace(/[^0-9.\-+]/g, ''));
      const nb = parseFloat(vb.replace(/[^0-9.\-+]/g, ''));
      const aIsNum = /^-?\d+(?:\.\d+)?/.test(va) && Number.isFinite(na);
      const bIsNum = /^-?\d+(?:\.\d+)?/.test(vb) && Number.isFinite(nb);
      const cmp = (aIsNum && bIsNum) ? (na - nb) : va.localeCompare(vb, undefined, { numeric: true, sensitivity: 'base' });
      return asc ? cmp : -cmp;
    });
    rows.forEach(function (r) { tbody.appendChild(r); });
  }

  // Initialize Mermaid once at script load when bundled.
  ensureMermaidInit();

  global.MegaSlotRender = {
    escHtml: escHtml,
    renderInto: renderInto,
    renderMarkdown: renderMarkdown,
    hydrateKatex: hydrateKatex,
    hydrateDiagrams: hydrateDiagrams,
    sanitizeSvg: sanitizeSvg,
    finalizeContainer: finalizeContainer,
    splitStableBlocks: splitStableBlocks,
    stabilizeStreamingTail: stabilizeStreamingTail,
    tableToMarkdown: tableToMarkdown,
    tableToCsv: tableToCsv,
    sortTableByColumn: sortTableByColumn
  };
})(window);

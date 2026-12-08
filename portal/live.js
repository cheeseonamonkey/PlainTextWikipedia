/* Plain Text Wikipedia portal — client-side live enrichment.
   Progressive enhancement only: every caller falls back to registry.json /
   links.json static data if a fetch fails, times out, or is CORS-blocked.

   No API keys live here, ever: this is a public static page, so anything
   embedded in it would be world-readable and instantly abused. Keys belong
   server-side only (GitHub Actions secrets for CI, or a future VPS
   proxy/cache) — see README "API keys, reliability, and not pissing
   anyone off". This client instead behaves respectfully on anonymous
   public access: modest capped concurrency, cache-first, conditional
   requests for metadata, range reads instead of whole files, and
   429/503 honoured with Retry-After + exponential backoff with jitter.

   Identification note: browsers FORBID page JavaScript from setting the
   User-Agent header (it is a forbidden header name in the Fetch spec),
   so this code cannot — and does not try to — fake a custom User-Agent.
   The identifiable, well-behaved pattern is the rate/concurrency/
   caching behaviour below; the browser sends its own UA and the site
   origin (Referer/Origin) as usual. */
(function () {
  'use strict';
  var TIMEOUT_MS = 8000;
  var MAX_RETRIES = 3;            // bounded retries for 429/503 / transient failure
  var BACKOFF_BASE_MS = 500;      // exponential backoff base, plus jitter
  var BACKOFF_CAP_MS = 30000;

  function sleep(ms) { return new Promise(function (res) { setTimeout(res, ms); }); }

  function retryAfterMs(resp, attempt) {
    var h = null;
    try { h = resp && resp.headers ? resp.headers.get('Retry-After') : null; } catch (e) { h = null; }
    if (h) {
      var secs = Number(h);
      if (!isNaN(secs)) return Math.min(secs * 1000, BACKOFF_CAP_MS);
      var when = Date.parse(h);
      if (!isNaN(when)) return Math.max(0, Math.min(when - Date.now(), BACKOFF_CAP_MS));
    }
    // Exponential backoff with full-ish jitter.
    var exp = Math.min(BACKOFF_BASE_MS * Math.pow(2, attempt), BACKOFF_CAP_MS);
    return exp + Math.floor(Math.random() * 250);
  }

  /* One polite fetch attempt with timeout. Returns the Response; the
     caller decides which statuses are retryable. */
  function fetchOnce(url, opts, timeoutMs) {
    opts = opts || {};
    var ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, timeoutMs || TIMEOUT_MS) : null;
    var init = {};
    if (opts.headers) init.headers = opts.headers;
    if (ctrl) init.signal = ctrl.signal;
    return fetch(url, init).finally(function () { if (timer) clearTimeout(timer); });
  }

  /* Polite fetch: on HTTP 429/503 wait Retry-After (or backoff+jitter)
     and retry, up to MAX_RETRIES. Other statuses are returned as-is. */
  function fetchPolite(url, opts, timeoutMs) {
    var attempt = function (n) {
      return fetchOnce(url, opts, timeoutMs).then(function (r) {
        if ((r.status === 429 || r.status === 503) && n < MAX_RETRIES) {
          return sleep(retryAfterMs(r, n)).then(function () { return attempt(n + 1); });
        }
        return r;
      });
    };
    return attempt(0);
  }

  function fetchJSON(url, timeoutMs) {
    // Conditional request: if the cache layer holds validators for this
    // URL, send If-None-Match / If-Modified-Since; a 304 reuses the
    // cached body instead of re-downloading the metadata.
    return metaCacheGet(url).then(function (cached) {
      var headers = {};
      if (cached) {
        if (cached.etag) headers['If-None-Match'] = cached.etag;
        if (cached.lastModified) headers['If-Modified-Since'] = cached.lastModified;
      }
      return fetchPolite(url, { headers: headers }, timeoutMs).then(function (r) {
        if (r.status === 304 && cached) return cached.body;
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json().then(function (body) {
          var etag = null, lm = null;
          try { etag = r.headers.get('ETag'); lm = r.headers.get('Last-Modified'); } catch (e) {}
          return metaCachePut(url, body, etag, lm).then(function () { return body; });
        });
      });
    });
  }

  function fmtBytes(n) {
    if (n == null || isNaN(n)) return null;
    var units = ['B', 'KB', 'MB', 'GB', 'TB'], i = 0, v = Number(n);
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return (i === 0 ? v : v.toFixed(1)) + ' ' + units[i];
  }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  /* Same key rule as build_registry.py: slug tail after the wikipedia prefixes. */
  function keyFromSlug(slug) {
    var s = String(slug || '').toLowerCase().replace(/\.$/, '').split('/').pop();
    var prefixes = ['plaintext-wikipedia-full-', 'plain-text-wikipedia-full-',
                    'plaintext-wikipedia-', 'plain-text-wikipedia-'];
    for (var i = 0; i < prefixes.length; i++) {
      if (s.indexOf(prefixes[i]) === 0 && s.length > prefixes[i].length) return s.slice(prefixes[i].length);
    }
    return null;
  }

  /* ---- Top-level: live HF author list ---------------------------------- */
  function fetchAuthorDatasets() {
    return fetchJSON('https://huggingface.co/api/datasets?author=ffatty&limit=1000');
  }

  /* ---- Per-language enrichment ----------------------------------------- */
  function describeFormats(files) {
    var txt = files.filter(function (f) { return /\.txt(\.gz|\.zst)?$/i.test(f.path); });
    var parquet = files.filter(function (f) { return /\.parquet$/i.test(f.path); });
    var bits = [];
    if (txt.length && parquet.length) bits.push('txt shards + articles.parquet');
    else if (parquet.length) bits.push('Parquet only (articles.parquet)');
    else if (txt.length) bits.push('Plaintext only (txt shards)');
    return { txt: txt, parquet: parquet, label: bits.join('') || 'No txt/Parquet files listed' };
  }

  function renderHF(el, detail, treeFiles) {
    var files = treeFiles;
    if (!files && detail && detail.siblings) {
      files = detail.siblings.map(function (s) { return { path: s.rfilename, size: null }; });
    }
    files = files || [];
    var fmt = describeFormats(files);
    var rows = files.slice(0, 200).map(function (f) {
      var sz = fmtBytes(f.size);
      return '<li><code>' + esc(f.path) + '</code>' + (sz ? ' — ' + esc(sz) : '') + '</li>';
    }).join('');
    var meta = [];
    if (detail) {
      if (detail.downloads != null) meta.push('Downloads (last month, live): ' + detail.downloads);
      if (detail.likes != null) meta.push('Likes: ' + detail.likes);
      if (detail.lastModified) meta.push('Last modified: ' + esc(detail.lastModified));
    }
    el.innerHTML = '<p><strong>Format:</strong> ' + esc(fmt.label) + ' · ' + files.length + ' file(s)</p>' +
      (meta.length ? '<p>' + meta.join(' · ') + '</p>' : '') +
      (rows ? '<ul>' + rows + '</ul>' : '<p>No file list returned.</p>');
  }

  function zenodoIdFromDoi(doi) {
    var m = String(doi || '').match(/zenodo\.(\d+)/i);
    return m ? m[1] : null;
  }
  function zenodoIdFromUrl(url) {
    var m = String(url || '').match(/records\/(\d+)/);
    return m ? m[1] : null;
  }

  function renderZenodo(el, records) {
    var html = records.map(function (rec) {
      var files = (rec.files || []).map(function (f) {
        var sz = fmtBytes(f.size);
        return '<li><code>' + esc(f.key || f.filename || '?') + '</code>' + (sz ? ' — ' + esc(sz) : '') + '</li>';
      }).join('');
      var stats = rec.stats || {};
      var meta = [];
      if (stats.downloads != null) meta.push('Downloads: ' + stats.downloads);
      if (stats.views != null) meta.push('Views: ' + stats.views);
      if (rec.doi) meta.push('DOI: ' + esc(rec.doi));
      return (meta.length ? '<p>' + meta.join(' · ') + '</p>' : '') +
             (files ? '<ul>' + files + '</ul>' : '<p>No file list returned.</p>');
    }).join('');
    el.innerHTML = html || '<p>No Zenodo record data returned.</p>';
  }

  function enrichLanguage(cfg) {
    var statusEl = document.getElementById('live-status');
    var hfEl = document.getElementById('live-hf');
    var zenEl = document.getElementById('live-zenodo');
    var kagEl = document.getElementById('live-kaggle');
    function setStatus(txt) { if (statusEl) statusEl.textContent = txt; }

    if (kagEl) {
      kagEl.innerHTML = '<p>Live Kaggle file data isn\'t client-fetchable: Kaggle\'s public API ' +
        'generally needs authentication and is not CORS-friendly from a static page. ' +
        'The Kaggle link above is the static registry link — use it for files and sizes.</p>';
    }

    var jobs = [];

    if (!cfg.hfSlug && hfEl) {
      hfEl.innerHTML = '<p>No Hugging Face dataset in the static registry for this language.</p>';
    }
    if (cfg.hfSlug && hfEl) {
      hfEl.innerHTML = '<p>Loading live Hugging Face data…</p>';
      var base = 'https://huggingface.co/api/datasets/' + cfg.hfSlug;
      jobs.push(Promise.allSettled([fetchJSON(base), fetchJSON(base + '/tree/main?recursive=true')])
        .then(function (res) {
          var detail = res[0].status === 'fulfilled' ? res[0].value : null;
          var tree = res[1].status === 'fulfilled' ? res[1].value : null;
          var treeFiles = null;
          if (Array.isArray(tree)) {
            treeFiles = tree.filter(function (n) { return n.type === 'file'; })
              .map(function (n) { return { path: n.path, size: n.size }; });
          }
          if (!detail && !treeFiles) throw new Error('HF fetch failed');
          renderHF(hfEl, detail, treeFiles);
          return true;
        })
        .catch(function () {
          hfEl.innerHTML = '<p>Live Hugging Face data unavailable (fetch failed, timed out, or was blocked) — ' +
            'showing the static registry links above instead.</p>';
          return false;
        }));
    }

    var zenIds = [];
    (cfg.zenodoDois || []).forEach(function (d) { var id = zenodoIdFromDoi(d); if (id && zenIds.indexOf(id) < 0) zenIds.push(id); });
    var urlId = zenodoIdFromUrl(cfg.zenodoUrl);
    if (urlId && zenIds.indexOf(urlId) < 0) zenIds.push(urlId);
    if (zenIds.length && zenEl) {
      zenEl.innerHTML = '<p>Loading live Zenodo data…</p>';
      jobs.push(Promise.allSettled(zenIds.map(function (id) {
          return fetchJSON('https://zenodo.org/api/records/' + id);
        }))
        .then(function (res) {
          var recs = res.filter(function (r) { return r.status === 'fulfilled'; }).map(function (r) { return r.value; });
          if (!recs.length) throw new Error('Zenodo fetch failed');
          renderZenodo(zenEl, recs);
          return true;
        })
        .catch(function () {
          zenEl.innerHTML = '<p>Live Zenodo data unavailable (fetch failed, timed out, or was blocked) — ' +
            'showing the static registry links above instead.</p>';
          return false;
        }));
    } else if (zenEl) {
      zenEl.innerHTML = '<p>No Zenodo record in the static registry for this language.</p>';
    }

    if (!jobs.length) { setStatus('Static registry data (no live sources for this language).'); return; }
    setStatus('Fetching live data…');
    Promise.all(jobs).then(function (results) {
      var anyLive = results.some(Boolean);
      setStatus(anyLive
        ? 'Live · enriched from Hugging Face / Zenodo at ' + new Date().toLocaleString()
        : 'Cached / static · live fetches failed, showing registry data');
    });
  }

  /* ---- Content-addressed cache (Cache Storage, OPFS noted) -------------
     Anything fetched once — chunks, files, manifests — is keyed by its
     sha256 when known, else by URL+size, and served locally on later
     visits. Feature-detected: if neither Cache Storage nor OPFS is
     available, every operation is a graceful no-op. Browsers may evict
     Cache Storage / OPFS under storage pressure; the cache is an
     optimisation, never the only copy. */
  var CACHE_NAME = 'ptw-cache-v1';
  var cacheSupported = (typeof window !== 'undefined' && 'caches' in window);
  var opfsSupported = (typeof navigator !== 'undefined' && !!(navigator.storage && navigator.storage.getDirectory));

  function cacheKeyFor(entry) {
    if (!entry) return null;
    if (entry.sha256) return 'sha256:' + entry.sha256;
    var srcs = entry.sources || {};
    var group = entry.stripe_group || [];
    for (var i = 0; i < group.length; i++) {
      if (srcs[group[i]] && srcs[group[i]].sha256) return 'sha256:' + srcs[group[i]].sha256;
    }
    var url = null;
    ['hf', 'zenodo', 'repo'].forEach(function (n) { if (!url && srcs[n] && srcs[n].url) url = srcs[n].url; });
    return url ? 'url:' + url + '|' + (entry.size || '?') : null;
  }
  function cacheReq(key) { return 'https://cache.ptw.invalid/' + encodeURIComponent(key); }

  /* Metadata cache for conditional requests: stores a JSON body plus its
     ETag / Last-Modified validators in the same Cache Storage bucket, so
     repeat metadata fetches can send If-None-Match / If-Modified-Since
     and take a cheap 304 instead of the full body. Graceful no-op when
     Cache Storage is unavailable. */
  function metaCacheGet(url) {
    if (!cacheSupported) return Promise.resolve(null);
    return caches.open(CACHE_NAME).then(function (c) { return c.match(cacheReq('meta:' + url)); })
      .then(function (r) {
        if (!r) return null;
        var etag = null, lm = null;
        try { etag = r.headers.get('X-PTW-ETag'); lm = r.headers.get('X-PTW-Last-Modified'); } catch (e) {}
        return r.json().then(function (body) {
          return body ? { body: body, etag: etag, lastModified: lm } : null;
        });
      }).catch(function () { return null; });
  }
  function metaCachePut(url, body, etag, lastModified) {
    if (!cacheSupported || body == null) return Promise.resolve(false);
    var headers = { 'Content-Type': 'application/json' };
    if (etag) headers['X-PTW-ETag'] = etag;
    if (lastModified) headers['X-PTW-Last-Modified'] = lastModified;
    return caches.open(CACHE_NAME).then(function (c) {
      return c.put(cacheReq('meta:' + url), new Response(JSON.stringify(body), { headers: headers }));
    }).then(function () { return true; }).catch(function () { return false; });
  }

  var PTWCache = {
    supported: cacheSupported,
    opfsSupported: opfsSupported,
    keyFor: cacheKeyFor,
    get: function (entry) {
      if (!cacheSupported) return Promise.resolve(null);
      var key = cacheKeyFor(entry);
      if (!key) return Promise.resolve(null);
      return caches.open(CACHE_NAME).then(function (c) { return c.match(cacheReq(key)); })
        .then(function (r) { return r ? r.blob() : null; })
        .catch(function () { return null; });
    },
    put: function (entry, blob) {
      if (!cacheSupported) return Promise.resolve(false);
      var key = cacheKeyFor(entry);
      if (!key || !blob) return Promise.resolve(false);
      return caches.open(CACHE_NAME).then(function (c) {
        return c.put(cacheReq(key), new Response(blob, {
          headers: { 'Content-Type': 'application/octet-stream', 'X-PTW-Size': String(blob.size) }
        }));
      }).then(function () { return true; }).catch(function () { return false; });
    },
    stats: function () {
      if (!cacheSupported) return Promise.resolve({ supported: false, opfs: opfsSupported, entries: 0, bytes: 0 });
      return caches.open(CACHE_NAME).then(function (c) { return c.keys(); })
        .then(function (keys) {
          return caches.open(CACHE_NAME).then(function (c) {
            return Promise.all(keys.map(function (k) {
              return c.match(k).then(function (r) { return r ? r.blob() : null; })
                .then(function (b) { return b ? b.size : 0; }).catch(function () { return 0; });
            })).then(function (sizes) {
              return { supported: true, opfs: opfsSupported, entries: keys.length,
                       bytes: sizes.reduce(function (a, b) { return a + b; }, 0) };
            });
          });
        }).catch(function () { return { supported: true, opfs: opfsSupported, entries: 0, bytes: 0 }; });
    }
  };

  function sha256Hex(buf) {
    if (!(window.crypto && crypto.subtle)) return Promise.resolve(null);
    return crypto.subtle.digest('SHA-256', buf).then(function (d) {
      return Array.prototype.map.call(new Uint8Array(d), function (b) {
        return ('0' + b.toString(16)).slice(-2);
      }).join('');
    }).catch(function () { return null; });
  }

  /* ---- Multi-source fetcher ---------------------------------------------
     Hash-gated striping: byte ranges are striped across mirrors ONLY when
     the manifest entry has a stripe_group (>=2 sources sharing one
     identical non-null sha256). Otherwise ranges are fetched with
     per-range fallback/racing across the usable mirrors (valid regardless
     of byte-identity at file granularity), and the assembled file is
     sha256-verified whenever a hash is known. Kaggle is never a per-file
     source (its url is null in the schema: whole-dataset zip bundle only).
     The in-repo source is skipped for chunked entries (the repo holds
     chunks, not the whole file). */
  function MultiSourceFetcher(opts) {
    opts = opts || {};
    this.rangeSize = opts.rangeSize || 4 * 1024 * 1024;
    // Concurrency is capped and modest by default (4 parallel ranges):
    // enough to be fast, not enough to hammer a provider. Configurable
    // via opts.concurrency, hard-clamped to 1..8.
    var c = Number(opts.concurrency);
    this.concurrency = (isFinite(c) && c >= 1) ? Math.min(8, Math.floor(c)) : 4;
    this.timeoutMs = opts.timeoutMs || 30000;
    this.maxRetries = (opts.maxRetries != null) ? opts.maxRetries : MAX_RETRIES;
  }
  MultiSourceFetcher.prototype.usableSources = function (entry) {
    var srcs = entry.sources || {};
    var out = [];
    ['hf', 'zenodo', 'repo', 'kaggle'].forEach(function (name) {
      var s = srcs[name];
      if (!s || !s.url) return;
      if (name === 'repo' && entry.chunked) return;
      out.push({ name: name, url: s.url, sha256: s.sha256 || null });
    });
    return out;
  };
  MultiSourceFetcher.prototype.fetchRange = function (url, start, end) {
    var self = this;
    // Prefer a range read over a whole-file download, always: only the
    // bytes asked for cross the wire. On 429/503, honour Retry-After
    // (or exponential backoff with jitter) and retry THIS mirror a
    // bounded number of times before throwing, so the caller can fail
    // the range over to another mirror instead of hammering.
    var attempt = function (n) {
      return fetchOnce(url, { headers: { Range: 'bytes=' + start + '-' + end } }, self.timeoutMs)
        .then(function (r) {
          if ((r.status === 429 || r.status === 503) && n < self.maxRetries) {
            return sleep(retryAfterMs(r, n)).then(function () { return attempt(n + 1); });
          }
          if (r.status === 206) return r.arrayBuffer();
          if (r.status === 200) {
            return r.arrayBuffer().then(function (buf) { return buf.slice(start, end + 1); });
          }
          throw new Error('HTTP ' + r.status + ' for range ' + start + '-' + end);
        });
    };
    return attempt(0);
  };
  MultiSourceFetcher.prototype.fetchFile = function (entry, onProgress) {
    var self = this;
    var sources = this.usableSources(entry);
    if (!sources.length) return Promise.reject(new Error('no usable per-file source for ' + (entry.filename || '?')));
    if (!entry.size) return Promise.reject(new Error('unknown size for ' + (entry.filename || '?')));
    // Cache-first: bytes already in PTWCache are never re-fetched.
    return PTWCache.get(entry).then(function (cached) {
      if (cached && cached.size === entry.size) {
        if (onProgress) onProgress({ done: entry.size, total: entry.size, fromCache: true, mode: 'cache' });
        return { blob: cached, mode: 'cache', fromCache: true, shaVerified: null };
      }
      var group = (entry.stripe_group || []).filter(function (n) {
        return sources.some(function (s) { return s.name === n; });
      });
      var stripe = group.length >= 2;
      var stripeSources = stripe ? sources.filter(function (s) { return group.indexOf(s.name) >= 0; }) : sources;
      var knownSha = entry.sha256 || null;
      if (!knownSha && stripe) {
        var gs = (entry.sources || {})[group[0]];
        if (gs) knownSha = gs.sha256;
      }
      if (!knownSha) {
        sources.forEach(function (s) { if (!knownSha && s.sha256) knownSha = s.sha256; });
      }
      var ranges = [];
      for (var off = 0; off < entry.size; off += self.rangeSize) {
        ranges.push({ start: off, end: Math.min(entry.size, off + self.rangeSize) - 1 });
      }
      var parts = new Array(ranges.length);
      var doneBytes = 0, idx = 0;
      function worker() {
        if (idx >= ranges.length) return Promise.resolve();
        var i = idx++, rg = ranges[i];
        // Stripe: range i starts at mirror (i mod group). Race/fallback:
        // every range tries mirrors in order, rotating start for balance.
        var order = [];
        var startAt = stripe ? (i % stripeSources.length) : (i % sources.length);
        var pool = stripe ? stripeSources : sources;
        for (var k = 0; k < pool.length; k++) order.push(pool[(startAt + k) % pool.length]);
        var attempt = function (j) {
          if (j >= order.length) throw new Error('all mirrors failed range ' + rg.start + '-' + rg.end);
          return self.fetchRange(order[j].url, rg.start, rg.end)
            .then(function (buf) {
              if (buf.byteLength !== rg.end - rg.start + 1) throw new Error('short range from ' + order[j].name);
              return buf;
            })
            .catch(function () { return attempt(j + 1); });
        };
        return attempt(0).then(function (buf) {
          parts[i] = buf;
          doneBytes += buf.byteLength;
          if (onProgress) onProgress({ done: doneBytes, total: entry.size, fromCache: false, mode: stripe ? 'stripe' : 'race' });
          return worker();
        });
      }
      var workers = [];
      for (var w = 0; w < Math.min(self.concurrency, ranges.length); w++) workers.push(worker());
      return Promise.all(workers).then(function () {
        var blob = new Blob(parts);
        var finish = function (verified) {
          return PTWCache.put(entry, blob).then(function () {
            return { blob: blob, mode: stripe ? 'stripe' : 'race', fromCache: false, shaVerified: verified };
          });
        };
        if (knownSha) {
          return blob.arrayBuffer().then(sha256Hex).then(function (hex) {
            if (hex && hex !== knownSha) throw new Error('sha256 mismatch for ' + entry.filename + ' (got ' + hex + ')');
            return finish(hex ? true : null);
          });
        }
        return finish(null);
      });
    });
  };

  window.PTWLive = {
    fetchJSON: fetchJSON,
    fetchAuthorDatasets: fetchAuthorDatasets,
    keyFromSlug: keyFromSlug,
    fmtBytes: fmtBytes,
    enrichLanguage: enrichLanguage,
    PTWCache: PTWCache,
    MultiSourceFetcher: MultiSourceFetcher,
    sha256Hex: sha256Hex
  };
})();

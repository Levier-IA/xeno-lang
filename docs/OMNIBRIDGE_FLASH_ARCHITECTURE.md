# Omni-Bridge v4 — Flash-Loan Execution, Rate-Limit Saturation & Light-Sheet Storage

## 1. Three-Tier Storage Split (Zero Sheet Bloat)
- **Tier 1 — Google Sheets (`Queue` + `Dashboard`)**: Lightweight control & telemetry index only (`<= 480` chars per `Result_Log` cell; auto-archived to `Archive` after 3 days).
- **Tier 2 — Google Drive (`Bridge_Outputs`) & GitHub Artifacts**: Full logs (`<Job_ID>_*.log`), structured JSON outputs (`<Job_ID>_flash_result.json`), and large payloads (`Inputs_JSON` references `drive_file_id` instead of inline blobs).
- **Tier 3 — Apps Script `CacheService` / `PropertiesService`**: Hot state, round-robin key index, and rate-limit token bucket (`GEMINI_API_KEYS`).

## 2. Flash-Loan Single-Pass Callback (`Code.gs` / `FlashLoanBridge.gs`)
```javascript
/**
 * Flash-Loan endpoint: dispatches a GitHub Action or Gemini batch and polls
 * CacheService/Queue until callback completion within a single HTTP round-trip,
 * or returns immediately with the Drive output URL once doPost writes it.
 */
function flashLoanDispatch_(req) {
  const props = PropertiesService.getScriptProperties();
  const cache = CacheService.getScriptCache();
  const jobId = req.job_id || ('FLASH-' + Date.now());
  const keys = (props.getProperty('GEMINI_API_KEYS') || props.getProperty('GEMINI_API_KEY') || '')
    .split(',').map(s => s.trim()).filter(Boolean);

  if (req.mode === 'gemini_burst' && keys.length > 0) {
    const idx = Number(cache.get('gemini_rr_idx') || '0');
    cache.put('gemini_rr_idx', String((idx + 1) % keys.length), 3600);
    const key = keys[idx % keys.length];
    const model = req.model || 'gemini-2.5-flash';
    const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + model + ':generateContent?key=' + encodeURIComponent(key);
    const res = UrlFetchApp.fetch(url, {
      method: 'post',
      contentType: 'application/json',
      muteHttpExceptions: true,
      payload: JSON.stringify({ contents: [{ parts: [{ text: req.prompt }] }] })
    });
    const code = res.getResponseCode();
    const raw = res.getContentText();
    const fileUrl = saveBridgeOutputText_(jobId + '_gemini.json', raw, 'application/json');
    return { ok: code === 200, job_id: jobId, http_code: code, output_url: fileUrl, preview: raw.slice(0, 480) };
  }

  // GitHub Actions dispatch + fast cache polling (up to 25s synchronous Flash-Loan window)
  const triggerRes = dispatchGitHubWorkflow_(req.owner, req.repo, req.workflow, req.ref || 'main', {
    job_id: jobId,
    task: req.task || 'ping',
    args: req.args || ''
  });
  const deadline = Date.now() + Number(props.getProperty('FLASH_POLL_MS') || '25000');
  while (Date.now() < deadline) {
    Utilities.sleep(1500);
    const hit = cache.get('cb_' + jobId);
    if (hit) return JSON.parse(hit);
  }
  return { ok: true, job_id: jobId, status: 'TRIGGERED_ASYNC', trigger: triggerRes };
}
```

## 3. Saturating Gemini Free-Tier Quotas Safely
1. **Multi-Key Pool (`GEMINI_API_KEYS`)**: Comma-separated keys rotated via `CacheService` atomic counter.
2. **Model Cascade**: Alternate `gemini-2.5-flash` and `gemini-2.5-flash-lite` per worker thread to use independent per-model RPM/TPM buckets.
3. **Deterministic Bypass**: Keep pure Git/CI/HF operations on `gh_api` / GitHub Actions (`0` Gemini tokens spent).

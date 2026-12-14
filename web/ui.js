'use strict';
(() => {
  const byId = (id) => document.getElementById(id);

  // =========================================================================
  // 1. Taiwanese Traditional Chinese (繁體中文 · 台灣) Localization Dictionary
  // =========================================================================
  const ZH_TW = {
    'brand.sub': '邊緣職安鑑識工作台',
    'nav.review': '單片審核',
    'nav.overnight': '昨夜總覽',
    'header.local': '本機離線',

    'review.title': '堆高機人車互動審核',
    'review.backOvernight': '昨夜總覽',
    'review.export': '匯出報告',
    'review.sourceLabel': '影片來源',
    'review.profileLabel': '偵測模式',
    'review.upload': '上傳影片',
    'review.openCompleted': '開啟已完成分析',

    'panel.candidates': '候選事件',
    'panel.brief': '事件簡報與判讀',

    'candidates.order': '排序',
    'candidates.emptyTitle': '準備就緒',
    'candidates.emptyBody': '執行錄影分析後，候選互動事件將顯示於此。',
    'candidates.nextUnreviewed': '下一筆待審 →',

    'video.emptyTitle': '選擇監控錄影開始檢視',
    'video.emptyBody': '挑選內建範例或上傳廠區影片，於本機離線啟動分析。',
    'transport.boxes': '偵測框',
    'transport.replay': '重播',
    'dismiss.pickOne': '選擇駁回原因（點選即完成）',
    'footage.trackHint': '候選事件時間軸',
    'footage.evidenceFrames': '證據影格',
    'footage.framesEmpty': '分析完成後，對應的關鍵影格會顯示於此。',
    'footage.boundary':
      '候選事件僅供主管人工複查輔助。單憑畫面距離無法判定實際物理距離、碰撞或職安違規，請核對原始影像。',

    'look.heading': '視覺複查（VLM）',
    'look.sub': '本機多模態模型裁切畫面複驗',

    'brief.emptyTitle': '尚未選取候選事件',
    'brief.emptyBody': '點選左側任一候選事件，即可檢視句證連結、編修簡報並簽核。',
    'tab.overview': '簡報與句證',
    'tab.observations': '觀察紀錄',
    'tab.notes': '備註與語音',
    'brief.overview': '事件摘要',
    'brief.evidenceLinks': '句證連結查核',
    'brief.coverageRuleSummary': '句證連結規則說明',
    'brief.coverageHelp':
      '摘要中每一句陳述皆須對應證據來源：偵測器紀錄、視覺複查結果，或於句中以方括號引用觀察編號（例如 [obs-2]）。',
    'brief.keepOpen': '待人工複查提醒',
    'brief.observations': '影格對應觀察紀錄',
    'brief.clickTime': '點擊時間碼跳轉畫面',
    'brief.questions': '建議主管確認事項',

    'voice.heading': '主管語音／文字備註',
    'voice.upload': '上傳音檔',

    'brief.dismissReason': '駁回原因',
    'brief.dismissRequired': '（駁回候選時必填）',
    'brief.reviewerNotes': '審核備註',
    'brief.notesRequired': '（選擇「其他原因」時必填）',

    'overnight.title': '昨夜堆高機近失事件總覽',
    'overnight.nightLabel': '掃描夜間',
    'overnight.events': '全廠區攝影機候選事件',
    'overnight.emptyTitle': '全廠區單一待審清單',
    'overnight.emptyBody': '夜間掃描完成後，所有攝影機偵測到的候選事件皆會彙整於此。',
    'overnight.grid': '攝影機 × 時段分布',
    'overnight.leading': '異常熱點指標',
    'overnight.gridSummary': '點擊攝影機列可快速篩選',
    'overnight.gridCaption':
      '呈現各攝影機每小時偵測到的候選事件數。較密集的格子代表優先檢視區域，不代表風險量化指標。',
    'overnight.scanStatus': '掃描排程與裝置狀態',
    'overnight.staticBoxes': '固定重複誤判框建議',
    'overnight.staticSummary': '固定誤判排除規則說明',
    'overnight.staticCaption':
      '多個取樣影格在同一位置重複出現疑似堆高機偵測框。請確認該處為固定機具或真實堆高機。「忽略此物件」僅過濾高度重疊的固定框（即使堆高機經過亦適用）；「忽略此區域」則排除該區域內所有堆高機偵測。未經主管點選前，系統不會主動忽略任何偵測。',

    'device.onUgen': 'ASUS UGEN300 · HAILO-10H',
    'device.step1': '偵測',
    'device.step1Sub': 'YOLOX-s · 人員與堆高機定位',
    'device.step2': '視覺複查',
    'device.step2Sub': 'Qwen2-VL-2B · 裁切畫面複驗',
    'device.step3': '簡報草擬',
    'device.step3Sub': 'Qwen2-VL-2B · 產生事件草稿',

    'stat.cameras': '已掃描攝影機',
    'stat.footage': '總錄影時長',
    'stat.processing': '推論總耗時',
    'stat.verdicts': '視覺複查分布（點擊篩選）',
    'stat.reasons': '駁回原因統計',

    'filter.camera': '攝影機',
    'filter.verdict': '視覺複查結果',
    'filter.order': '排序方式',

    'tools.calibrate': '地板透視校準',
    'tools.ignore': '忽略區域設定',

    'footer.desc': '本機離線邊緣審核 · 可驗證雜湊鏈',

    'export.eyebrow': '可稽核報告匯出',
    'export.title': '匯出審核報告與紀錄',
    'export.lead': '完整收錄觀察紀錄、原始時間碼、審核狀態、待確認事項與雜湊驗證鏈。',
    'export.reviewFiles': '審核報告與可驗證紀錄檔',
    'export.html': '下載完整報告 · HTML',
    'export.pdf': '列印報告 · PDF',
    'export.json': '原始驗證紀錄 · JSON',
    'export.formHeading': '職安近失事件通報表單（列印用）',
    'export.formHtml': '通報表單 · HTML',
    'export.formPdf': '通報表單 · PDF',
    'export.draftNote': '尚未標記已審核的草稿，在匯出檔案中仍會明確標示為草稿。',

    'lightbox.jump': '影片跳至此時間點',
    'shortcuts.title': '鍵盤快捷鍵',
    'shortcuts.jk': '切換下一筆 ／ 上一筆候選事件',
    'shortcuts.next': '直接跳至下一筆待審候選',
    'shortcuts.space': '播放或暫停原始監控影片',
    'shortcuts.step': '影片微調後退 ／ 前進 0.2 秒',
    'shortcuts.boxes': '切換顯示／隱藏畫面上的 AI 人車偵測框',
    'shortcuts.replay': '重播目前候選事件片段',
    'shortcuts.tabs': '切換「簡報與句證／觀察紀錄／備註與語音」分頁',
    'shortcuts.help': '開啟或關閉快捷鍵說明視窗',
    'shortcuts.esc': '關閉目前對話框或影格放大檢視',
  };

  const DISMISS_CHIPS_LABELS = {
    en: {
      'shelf-rack': 'Shelf / rack',
      'other-vehicle': 'Other vehicle',
      'parked-no-person': 'Parked, no person',
      'operator-on-board': 'Operator on board',
      duplicate: 'Duplicate',
      'camera-artefact': 'Camera artefact',
      other: 'Other',
    },
    'zh-TW': {
      'shelf-rack': '貨架／料架誤判',
      'other-vehicle': '拖板車／其他車輛',
      'parked-no-person': '停放無人',
      'operator-on-board': '人員為駕駛員',
      duplicate: '重複候選',
      'camera-artefact': '畫面雜訊偽影',
      other: '其他原因',
    },
  };

  const SELECT_OPTION_ZH = {
    'event-sort': {
      confidence: '偵測信心度優先',
      time: '依錄影時間順序',
    },
    'filter-verdict': {
      '': '所有複查結果',
      confirmed: '雙方皆確認',
      'check-suggested': '建議複查',
      unavailable: '尚未複查',
    },
    'filter-sort': {
      severity: '風險排序優先',
      confidence: '偵測信心度優先',
      time: '時間由早到晚',
      '-time': '時間由晚到早',
      camera: '依攝影機分組',
    },
    'dismiss-reason': {
      '': '駁回前請選擇原因',
      'shelf-rack': '貨架或料架，並非堆高機',
      'other-vehicle': '拖板車或其他車輛',
      'parked-no-person': '停放中的堆高機，附近無人',
      'operator-on-board': '畫面中人員為車上駕駛員',
      duplicate: '與其他候選事件重複',
      'camera-artefact': '攝影機影像雜訊或偽影',
      other: '其他原因（請於下方備註說明）',
    },
    'voice-lang': {
      auto: '語音語言：自動偵測',
      zh: '中文（繁／簡）',
      en: 'English',
    },
  };

  const PLACEHOLDER_ZH = {
    summary: '請簡要描述畫面中可見的人車互動經過。',
    'review-notes': '請補充現場脈絡確認，或說明駁回此候選事件的原因。',
    'supervisor-note': '可錄製最長 1 分鐘語音備註或直接輸入。語音轉錄僅為草稿，儲存前請確認內容。',
  };

  const EXACT_DYNAMIC_ZH = new Map([
    ['Review recording →', '開始分析 →'],
    ['Analyzing recording…', '本機分析中…'],
    ['Save changes', '儲存變更'],
    ['Reopen as draft', '重開為草稿'],
    ['Dismiss candidate', '駁回候選'],
    ['Update dismissal', '更新駁回原因'],
    ['Mark reviewed ✓', '標記已審核 ✓'],
    ['Reviewed ✓', '已審核 ✓'],
    ['No selection', '尚未選取'],
    ['No candidates', '無候選事件'],
    ['Draft', '草稿'],
    ['✓ Reviewed', '✓ 已審核'],
    ['Dismissed', '已駁回'],
    ['− Dismissed', '− 已駁回'],
    ['● Needs review', '● 待審核'],
    ['✓ Both seen', '✓ 雙方皆確認'],
    ['Check candidate', '建議複查'],
    ['Not checked', '尚未複查'],
    ['Unavailable', '無法使用'],
    ['Awaiting footage', '等待影片'],
    ['No recording selected', '尚未選擇錄影'],
    ['Synthetic footage', '合成倉儲範例'],
    ['Sample footage', '範例影片'],
    ['Uploaded footage', '上傳影片'],
    ['Overnight scan', '昨夜排程掃描'],
    ['Waiting for analysis', '等待開始分析'],
    ['Select a candidate', '請先選擇候選事件'],
    ['Awaiting analysis', '等待分析'],
    ['Run a review to find candidate moments in this recording.', '點擊上方「開始分析」以偵測此影片中的候選事件。'],
    ['Highest detector confidence first. Nothing is dropped.', '依偵測信心度排序，保留全部候選。'],
    ['In recording order. Nothing is dropped.', '依影片時間排序，保留全部候選。'],
    ['Open review →', '開啟審核 →'],
    ['None dismissed', '目前無駁回'],
    ['All cameras', '所有攝影機'],
    ['Idle', '待機中'],
    ['Scanning', '掃描中'],
    ['Paused', '已暫停'],
    ['Stopped', '已停止'],
    ['Ready · idle', '就緒 · 待機中'],
    ['Loading models', '正在載入模型'],
    ['Not ready', '尚未就緒'],
    ['Waiting for new recordings', '等待新錄影匯入'],
    ['● Record', '● 開始錄音'],
    ['■ Stop', '■ 停止錄音'],
    ['Draft the Chinese text', '產生繁體中文草稿'],
    ['Retry the Chinese draft', '重試產生中文草稿'],
    ['Unsaved changes.', '有尚未儲存的變更。'],
    ['Changes saved.', '變更已儲存。'],
    ['Candidate reopened as a draft.', '已重新開啟為草稿狀態。'],
    ['Draft · check the evidence before marking this record reviewed.', '草稿狀態 · 核對影像證據後再標記已審核。'],
    ['Reviewed · the record remains editable.', '已審核 · 此紀錄仍可隨時修訂並留存驗證鏈。'],
    ['Dismissed · reason retained. Reopen as draft or mark reviewed.', '已駁回 · 原因已留存，可隨時重開或改為已審核。'],
    ['Saved review loaded.', '已載入先前儲存的審核紀錄。'],
    ['Your most recent saved review has been restored.', '已自動還原最近一次的審核紀錄。'],
    ['No recurring forklift boxes to suggest for this night.', '昨夜無重複出現的固定誤判框建議。'],
    ['Visual check: person and forklift seen', '視覺複查：確認看到人員與堆高機'],
    ['Visual check: check for a false candidate', '視覺複查：疑似誤判，建議人工複查'],
    ['Choose a dismiss reason before dismissing this candidate.', '請先選擇駁回原因，再駁回此候選事件。'],
    ['Add a reviewer note explaining the reason: the reason chosen is Other.', '因選擇「其他原因」，請於審核備註中說明。'],
    ['Ignore this object', '忽略此物件'],
    ['Ignore this area', '忽略此區域'],
    ['Open in the zone editor', '在區域編輯器開啟'],
    ['Detector record', '偵測器紀錄'],
    ['Visual check · a model note', '視覺複查 · 模型附註'],
    ['Cites an observation', '引用觀察紀錄'],
    ['Not configured', '尚未設定站點'],
    ['No site scan configured', '尚未設定夜間掃描站點'],
    ['No scanned nights yet', '尚無已掃描的夜間紀錄'],
    ['Cameras appear here once they are scanned.', '掃描完成後，各攝影機時段分布將顯示於此。'],
    ['No candidates match. Change the filters or the night.', '目前篩選條件無相符候選事件，請調整篩選或切換夜間。'],
    [
      'No site scan is running. Start TraceBrief with a site file (TRACEBRIEF_SITE or --site) to scan an NVR export folder overnight.',
      '目前未啟動全廠區夜間掃描。請以站點設定檔（TRACEBRIEF_SITE 或 --site）啟動 TraceBrief 以掃描 NVR 匯出資料夾。',
    ],
    [
      'Sample recordings are synthetic warehouse scenes. Upload your own footage to review another recording.',
      '內建範例為合成倉儲場景，您也可隨時上傳廠區實際監控錄影於本機離線審核。',
    ],
    ['Choose a search approach for the next review.', '請選擇下一次分析要使用的偵測模式。'],
    ['Visual check unavailable.', '目前無法使用視覺複查（未載入本機 VLM 模型）。'],
    ['Visual check model is not configured.', '尚未設定本機視覺複查（VLM）模型。'],
    ['Voice notes need the UGen300.', '語音轉錄需搭配 ASUS UGen300；CPU 模式可直接手動輸入備註。'],
    ['Local video review and report export.', '本機影片審核與報告匯出'],
  ]);

  const ZOOM_SVG =
    '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6M8 11h6"/></svg>';

  let currentLang = 'en';
  try {
    currentLang = localStorage.getItem('tracebrief.uiLang') === 'zh-TW' ? 'zh-TW' : 'en';
  } catch {}

  const originalSelectOptions = new Map();
  const originalPlaceholders = new Map();

  function captureOriginals() {
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      if (!el.dataset.i18nEn) el.dataset.i18nEn = el.textContent;
    });
    for (const id of Object.keys(SELECT_OPTION_ZH)) {
      const sel = byId(id);
      if (!sel || originalSelectOptions.has(id)) continue;
      const map = {};
      for (const opt of sel.options) map[opt.value] = opt.textContent;
      originalSelectOptions.set(id, map);
    }
    for (const id of Object.keys(PLACEHOLDER_ZH)) {
      const el = byId(id);
      if (el && !originalPlaceholders.has(id)) originalPlaceholders.set(id, el.placeholder || '');
    }
  }

  function translateDynamicText(text) {
    if (!text) return null;
    const trimmed = text.trim();
    if (EXACT_DYNAMIC_ZH.has(trimmed)) return EXACT_DYNAMIC_ZH.get(trimmed);
    let m;
    if ((m = /^(\d+) of (\d+) candidates? resolved$/.exec(trimmed))) {
      return `已處理 ${m[1]}／${m[2]} 筆候選`;
    }
    if ((m = /^(\d+) linked observations?$/.exec(trimmed))) {
      return `${m[1]} 筆對應影格`;
    }
    if ((m = /^(\d+) observations? →$/.exec(trimmed))) {
      return `${m[1]} 筆觀察 →`;
    }
    if ((m = /^(\d+) · Both seen$/.exec(trimmed))) {
      return `${m[1]} · 雙方皆確認`;
    }
    if ((m = /^(\d+) · Check candidate$/.exec(trimmed))) {
      return `${m[1]} · 建議複查`;
    }
    if ((m = /^(\d+) · Not checked$/.exec(trimmed))) {
      return `${m[1]} · 尚未複查`;
    }
    if ((m = /^✓ (\d+) of (\d+) sentences? linked$/.exec(trimmed))) {
      return `✓ ${m[1]}/${m[2]} 句已連結證據`;
    }
    if ((m = /^Needs review · (\d+) sentences? without a link$/.exec(trimmed))) {
      return `待複查 · ${m[1]} 句缺少證據連結`;
    }
    if ((m = /^(\d+) of (\d+) reviewed$/.exec(trimmed))) {
      return `已審核 ${m[1]}／${m[2]}`;
    }
    if ((m = /^Detector confidence ([0-9.]+|—)$/.exec(trimmed))) {
      return `信心度 ${m[1]}`;
    }
    if ((m = /^Morning review: (\d+) of (\d+) events? done · (\d+) of (\d+) candidates? reviewed or dismissed$/.exec(trimmed))) {
      return `晨間審核：已完成 ${m[1]}／${m[2]} 件 · 已處理 ${m[3]}／${m[4]} 筆候選`;
    }
    if ((m = /^Morning review complete: all (\d+) events? reviewed or dismissed$/.exec(trimmed))) {
      return `晨間審核完成：全部 ${m[1]} 件皆已處理`;
    }
    if ((m = /^(\d+) of (\d+)$/.exec(trimmed))) {
      return `${m[1]} / ${m[2]}`;
    }
    if ((m = /^MOMENT (\d+)$/.exec(trimmed))) {
      return `片段 ${m[1]}`;
    }
    if ((m = /^This review: (.+)$/.exec(trimmed))) {
      return `本次模式：${m[1]}`;
    }
    if ((m = /^Draft method: (.+)$/.exec(trimmed))) {
      return `草稿來源：${m[1]}`;
    }
    if ((m = /^(\d+) candidate moments? found\. Inspect the evidence before marking a brief reviewed\.$/.exec(trimmed))) {
      return `共偵測到 ${m[1]} 筆候選事件，請核對影像證據後再標記已審核。`;
    }
    return null;
  }

  let translatingDom = false;
  function applyDynamicLocalization() {
    if (translatingDom) return;
    translatingDom = true;
    try {
      const selectors = [
        '#analyze',
        '#save',
        '#reopen',
        '#dismiss',
        '#approve',
        '#brief-status',
        '#look-verdict',
        '#recording-type',
        '#recording-title',
        '#recorded-profile',
        '#generation-label',
        '#profile-help',
        '#night-notice',
        '#voice-availability',
        '#look-description',
        '#queue-status',
        '#evidence-count',
        '#event-order-note',
        '#save-status',
        '#notice',
        '#scan-state',
        '#device-headline',
        '#device-now',
        '#review-progress-text',
        '#voice-record',
        '#prepare-form',
        '#coverage-badge',
        '#method-label',
        '#coverage-list .basis',
        '#hour-grid .frame-placeholder',
        '#night-list .empty-state',
        '#events .empty-state',
        '#stat-verdicts .pill',
        '#stat-reasons .pill',
        '#events .event-meta span:first-child',
        '#events .event-bottom span',
        '#events .look-chip',
        '#night-list .pill',
        '#night-list .confidence-chip',
        '#night-list .night-open',
        '#night-list .night-bottom > span',
        '#static-list .empty',
        '#static-list button',
        '#static-list a',
      ].join(',');

      document.querySelectorAll(selectors).forEach((el) => {
        if (el.children.length > 0 && el.id !== 'analyze' && el.id !== 'approve' && el.id !== 'voice-record') return;
        const currentText = el.textContent;
        if (currentLang === 'zh-TW') {
          const translated = translateDynamicText(currentText);
          if (translated && translated !== currentText) {
            el.dataset.enOriginal = currentText;
            el.dataset.zhTranslated = translated;
            el.textContent = translated;
          } else if (el.dataset.zhTranslated && currentText !== el.dataset.zhTranslated) {
            delete el.dataset.enOriginal;
            delete el.dataset.zhTranslated;
          }
        } else if (el.dataset.enOriginal) {
          if (currentText === el.dataset.zhTranslated) {
            el.textContent = el.dataset.enOriginal;
          }
          delete el.dataset.enOriginal;
          delete el.dataset.zhTranslated;
        }
      });

      const camSel = byId('filter-camera');
      if (camSel && camSel.options.length && camSel.options[0].value === '') {
        camSel.options[0].textContent = currentLang === 'zh-TW' ? '所有攝影機' : 'All cameras';
      }
      const nightSel = byId('night');
      if (nightSel && nightSel.options.length && nightSel.options[0].value === '') {
        const txt = nightSel.options[0].textContent;
        if (currentLang === 'zh-TW' && EXACT_DYNAMIC_ZH.has(txt)) {
          nightSel.options[0].dataset.enOriginal = txt;
          nightSel.options[0].textContent = EXACT_DYNAMIC_ZH.get(txt);
        } else if (currentLang === 'en' && nightSel.options[0].dataset.enOriginal) {
          nightSel.options[0].textContent = nightSel.options[0].dataset.enOriginal;
        }
      }
    } finally {
      translatingDom = false;
    }
  }

  function applyLanguage(lang) {
    currentLang = lang === 'zh-TW' ? 'zh-TW' : 'en';
    try {
      localStorage.setItem('tracebrief.uiLang', currentLang);
    } catch {}
    document.documentElement.lang = currentLang === 'zh-TW' ? 'zh-Hant-TW' : 'en';

    document.querySelectorAll('.ui-lang-btn').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.uiLang === currentLang));
    });

    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.dataset.i18n;
      if (currentLang === 'zh-TW' && ZH_TW[key]) {
        el.textContent = ZH_TW[key];
      } else if (el.dataset.i18nEn !== undefined) {
        el.textContent = el.dataset.i18nEn;
      }
    });

    for (const [id, map] of Object.entries(SELECT_OPTION_ZH)) {
      const sel = byId(id);
      if (!sel) continue;
      const orig = originalSelectOptions.get(id) || {};
      for (const opt of sel.options) {
        if (currentLang === 'zh-TW' && map[opt.value] !== undefined) {
          opt.textContent = map[opt.value];
        } else if (orig[opt.value] !== undefined) {
          opt.textContent = orig[opt.value];
        }
      }
    }

    for (const [id, zh] of Object.entries(PLACEHOLDER_ZH)) {
      const el = byId(id);
      if (el) el.placeholder = currentLang === 'zh-TW' ? zh : originalPlaceholders.get(id) || '';
    }

    renderDismissChips();
    renderDismissPopover();
    compactConfidenceChips();
    applyDynamicLocalization();
    drawVideoBoxes();
  }

  // =========================================================================
  // 2. Theme Toggle & Search Profile Info Drawer
  // =========================================================================
  function applyTheme(theme) {
    const mode = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.dataset.theme = mode;
    try {
      localStorage.setItem('tracebrief.theme', mode);
    } catch {}
  }

  function initThemeAndInfo() {
    let saved = 'light';
    try {
      saved = localStorage.getItem('tracebrief.theme') || 'light';
    } catch {}
    applyTheme(saved);
    byId('theme-toggle')?.addEventListener('click', () => {
      applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    });

    const toggle = byId('profile-info-toggle');
    const drawer = byId('profile-help-drawer');
    if (toggle && drawer) {
      toggle.addEventListener('click', () => {
        const open = drawer.hidden;
        drawer.hidden = !open;
        toggle.setAttribute('aria-expanded', String(open));
      });
    }
  }

  // =========================================================================
  // 3. Forensic Video Transport Deck & Live Playhead / Frame Sync
  // =========================================================================
  function fmtPrecise(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = String(Math.floor(s / 60)).padStart(2, '0');
    const rem = (s % 60).toFixed(1).padStart(4, '0');
    return `${mins}:${rem}`;
  }

  function parseStampSeconds(text) {
    const m = /(\d{2}):(\d{2})(?::(\d{2}))?/.exec(text || '');
    if (!m) return null;
    if (m[3] !== undefined) return +m[1] * 3600 + +m[2] * 60 + +m[3];
    return +m[1] * 60 + +m[2];
  }

  function updateTransport() {
    const video = byId('video');
    const tc = byId('v-timecode');
    const playhead = byId('scrubber-playhead');
    if (!video || !tc) return;
    const dur = Number.isFinite(video.duration) ? video.duration : 0;
    const cur = Number.isFinite(video.currentTime) ? video.currentTime : 0;
    tc.textContent = fmtPrecise(cur);

    if (playhead) {
      if (dur > 0 && video.src) {
        playhead.classList.add('active');
        playhead.style.left = `${Math.max(0, Math.min(100, (cur / dur) * 100))}%`;
      } else {
        playhead.classList.remove('active');
      }
    }

    // Highlight nearest evidence frame thumbnail
    const frameBtns = Array.from(document.querySelectorAll('#frames button.frame'));
    if (frameBtns.length && dur > 0) {
      let best = null;
      let bestDist = Infinity;
      for (const btn of frameBtns) {
        const label = btn.querySelector('span:not(.frame-zoom-trigger)')?.textContent || '';
        const t = parseStampSeconds(label);
        if (t !== null) {
          const d = Math.abs(t - cur);
          if (d < bestDist) {
            bestDist = d;
            best = btn;
          }
        }
      }
      frameBtns.forEach((btn) => btn.classList.toggle('active-frame', btn === best && bestDist <= 2.5));
    }

    const playBtn = byId('v-play');
    if (playBtn) {
      playBtn.innerHTML = video.paused
        ? '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>'
        : '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>';
    }
  }

  function stepVideo(delta) {
    const video = byId('video');
    if (!video || !video.src) return;
    video.pause();
    const dur = Number.isFinite(video.duration) ? video.duration : Infinity;
    video.currentTime = Math.max(0, Math.min(dur, (video.currentTime || 0) + delta));
    updateTransport();
  }

  function replayCandidate() {
    const video = byId('video');
    if (!video || !video.src) return;
    const firstFrame = document.querySelector('#frames button.frame');
    if (firstFrame) firstFrame.click();
    video.play().catch(() => {});
  }

  // =========================================================================
  // 3b. Live Predicted Bounding-Box Overlay on Video Canvas
  // =========================================================================
  let showBoxes = true;

  function drawVideoBoxes() {
    const canvas = byId('video-overlay');
    const video = byId('video');
    if (!canvas || !video) return;
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    if (!cw || !ch) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    if (!showBoxes || !video.src || !video.videoWidth || !video.videoHeight) return;
    const appState = typeof state !== 'undefined' ? state : null;
    const events = appState?.result?.events;
    if (!Array.isArray(events) || !events.length) return;

    const cur = video.currentTime || 0;
    let bestFrame = null;
    let bestDist = 0.6;
    for (const ev of events) {
      for (const item of ev.vision_record?.evidence || []) {
        const d = Math.abs((Number(item.time_s) || 0) - cur);
        if (d <= bestDist) {
          bestDist = d;
          bestFrame = item;
        }
      }
    }
    if (!bestFrame || !Array.isArray(bestFrame.pairs) || !bestFrame.pairs.length) return;

    // Map source video pixels to letterboxed object-fit:contain rectangle
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const scale = Math.min(cw / vw, ch / vh);
    const ox = (cw - vw * scale) / 2;
    const oy = (ch - vh * scale) / 2;

    const drawBox = (bbox, color, label) => {
      if (!Array.isArray(bbox) || bbox.length < 4) return;
      const x = ox + bbox[0] * scale;
      const y = oy + bbox[1] * scale;
      const w = (bbox[2] - bbox[0]) * scale;
      const h = (bbox[3] - bbox[1]) * scale;
      if (w < 2 || h < 2) return;

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);

      ctx.fillStyle = color;
      ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, sans-serif';
      const padX = 6;
      const tw = ctx.measureText(label).width + padX * 2;
      const th = 20;
      const ly = y - th >= 36 ? y - th : y + 4;
      ctx.fillRect(x, ly, tw, th);
      ctx.fillStyle = '#0b1117';
      ctx.fillText(label, x + padX, ly + 14);
    };

    const pLabel = currentLang === 'zh-TW' ? '人員' : 'PERSON';
    const fLabel = currentLang === 'zh-TW' ? '堆高機' : 'FORKLIFT';
    for (const pair of bestFrame.pairs) {
      drawBox(pair.forklift_bbox, '#fbbf24', fLabel);
      drawBox(pair.person_bbox, '#38bdf8', pLabel);
    }
  }

  function toggleBoxes() {
    showBoxes = !showBoxes;
    const btn = byId('v-boxes');
    if (btn) {
      btn.classList.toggle('active', showBoxes);
      btn.setAttribute('aria-pressed', String(showBoxes));
    }
    drawVideoBoxes();
  }

  function initTransport() {
    const video = byId('video');
    if (!video) return;
    for (const ev of ['timeupdate', 'loadedmetadata', 'play', 'pause', 'seeked']) {
      video.addEventListener(ev, () => {
        updateTransport();
        drawVideoBoxes();
      });
    }
    window.addEventListener('resize', drawVideoBoxes);
    byId('v-boxes')?.addEventListener('click', toggleBoxes);
    byId('v-play')?.addEventListener('click', () => {
      if (!video.src) return;
      if (video.paused) video.play().catch(() => {});
      else video.pause();
    });
    byId('v-step-back')?.addEventListener('click', () => stepVideo(-0.2));
    byId('v-step-fwd')?.addEventListener('click', () => stepVideo(0.2));
    byId('v-replay')?.addEventListener('click', replayCandidate);

    document.querySelectorAll('.speed-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const rate = Number(btn.dataset.rate) || 1;
        video.playbackRate = rate;
        document.querySelectorAll('.speed-btn').forEach((b) => b.classList.toggle('active', b === btn));
      });
    });
  }

  // =========================================================================
  // 4. Brief Panel Tabs, Quick Dismiss Chips & Feedback Toast
  // =========================================================================
  let toastTimer = null;
  function showToast(message) {
    const toast = byId('action-toast');
    const text = byId('action-toast-text');
    const nextBtn = byId('action-toast-next');
    if (!toast || !text) return;
    text.textContent = message;
    const hasNext = Boolean(byId('next-unreviewed') && !byId('next-unreviewed').hidden);
    if (nextBtn) nextBtn.hidden = !hasNext;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.hidden = true;
    }, 3600);
  }

  function activateBriefTab(name) {
    document.querySelectorAll('.brief-tab').forEach((tab) => {
      const on = tab.dataset.briefTab === name;
      tab.classList.toggle('active', on);
      tab.setAttribute('aria-selected', String(on));
    });
    document.querySelectorAll('.brief-pane').forEach((pane) => {
      pane.classList.toggle('active', pane.dataset.briefPane === name);
    });
  }

  function initBriefTabs() {
    document.querySelectorAll('.brief-tab').forEach((tab) => {
      tab.addEventListener('click', () => activateBriefTab(tab.dataset.briefTab));
    });

    byId('dismiss')?.addEventListener(
      'click',
      (e) => {
        const reason = byId('dismiss-reason')?.value;
        const notes = byId('review-notes')?.value?.trim();
        const pop = byId('dismiss-popover');
        if (!reason && pop) {
          e.stopImmediatePropagation();
          e.preventDefault();
          renderDismissPopover();
          pop.hidden = !pop.hidden;
          return;
        }
        if (reason === 'other' && !notes) {
          if (pop) pop.hidden = true;
          activateBriefTab('notes');
          const card = byId('dismiss-section');
          if (card) {
            card.classList.add('highlight');
            card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            setTimeout(() => card.classList.remove('highlight'), 2200);
          }
        } else {
          if (pop) pop.hidden = true;
          setTimeout(() => {
            showToast(currentLang === 'zh-TW' ? '已駁回此候選事件' : 'Candidate dismissed');
          }, 350);
        }
      },
      true,
    );

    byId('close-dismiss-popover')?.addEventListener('click', () => {
      if (byId('dismiss-popover')) byId('dismiss-popover').hidden = true;
    });

    document.addEventListener('click', (e) => {
      const pop = byId('dismiss-popover');
      if (!pop || pop.hidden) return;
      if (!pop.contains(e.target) && e.target !== byId('dismiss')) pop.hidden = true;
    });

    byId('approve')?.addEventListener('click', () => {
      setTimeout(() => {
        showToast(currentLang === 'zh-TW' ? '已標記為「已審核」' : 'Marked reviewed');
      }, 350);
    });

    byId('action-toast-next')?.addEventListener('click', () => {
      byId('next-unreviewed')?.click();
      byId('action-toast').hidden = true;
    });
  }

  function renderDismissChips() {
    const host = byId('dismiss-chips');
    const select = byId('dismiss-reason');
    if (!host || !select) return;
    const labels = DISMISS_CHIPS_LABELS[currentLang] || DISMISS_CHIPS_LABELS.en;
    host.replaceChildren();
    for (const opt of select.options) {
      if (!opt.value) continue;
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = `dismiss-chip${select.value === opt.value ? ' active' : ''}`;
      chip.dataset.reason = opt.value;
      chip.textContent = labels[opt.value] || opt.textContent;
      chip.addEventListener('click', () => {
        if (select.disabled) return;
        select.value = select.value === opt.value ? '' : opt.value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
        syncDismissChips();
      });
      host.append(chip);
    }
  }

  function renderDismissPopover() {
    const host = byId('dismiss-popover-list');
    const select = byId('dismiss-reason');
    const pop = byId('dismiss-popover');
    if (!host || !select) return;
    const labels = DISMISS_CHIPS_LABELS[currentLang] || DISMISS_CHIPS_LABELS.en;
    host.replaceChildren();
    for (const opt of select.options) {
      if (!opt.value) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'dismiss-pop-btn';
      btn.textContent = labels[opt.value] || opt.textContent;
      btn.addEventListener('click', () => {
        select.value = opt.value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
        syncDismissChips();
        if (pop) pop.hidden = true;
        if (opt.value === 'other') {
          activateBriefTab('notes');
          byId('review-notes')?.focus();
        } else {
          byId('dismiss')?.click();
        }
      });
      host.append(btn);
    }
  }

  function syncDismissChips() {
    const val = byId('dismiss-reason')?.value || '';
    document.querySelectorAll('#dismiss-chips .dismiss-chip').forEach((chip) => {
      chip.classList.toggle('active', chip.dataset.reason === val);
    });
  }

  // =========================================================================
  // 5. Evidence Frame Lightbox (Crisp SVG Zoom Trigger)
  // =========================================================================
  let lightboxSeekTarget = null;

  function openLightbox({ src, timeText, title, caption, onSeek }) {
    const dlg = byId('lightbox-dialog');
    if (!dlg || !src) return;
    byId('lightbox-img').src = src;
    byId('lightbox-time').textContent = timeText || '—';
    byId('lightbox-title').textContent =
      title || (currentLang === 'zh-TW' ? '證據影格放大檢視' : 'Evidence frame');
    byId('lightbox-caption').textContent = caption || '';
    byId('lightbox-caption').hidden = !caption;
    lightboxSeekTarget = onSeek || null;
    byId('lightbox-seek').hidden = !onSeek;
    if (!dlg.open) dlg.showModal();
  }

  function initLightbox() {
    const dlg = byId('lightbox-dialog');
    if (!dlg) return;
    byId('close-lightbox')?.addEventListener('click', () => dlg.close());
    byId('lightbox-seek')?.addEventListener('click', () => {
      if (typeof lightboxSeekTarget === 'function') lightboxSeekTarget();
      dlg.close();
    });
    dlg.addEventListener('click', (e) => {
      if (e.target === dlg) dlg.close();
    });

    const openLookLightbox = () => {
      const crop = byId('look-crop');
      if (!crop || crop.hidden || !crop.src) return;
      openLightbox({
        src: crop.src,
        timeText: byId('look-verdict')?.textContent || 'VLM',
        title: currentLang === 'zh-TW' ? '視覺複查裁切畫面' : 'Visual check crop',
        caption: byId('look-description')?.textContent || '',
      });
    };
    byId('look-zoom')?.addEventListener('click', openLookLightbox);
    byId('look-crop')?.addEventListener('click', openLookLightbox);
  }

  function enhanceFrames() {
    const framesBox = byId('frames');
    if (!framesBox) return;
    framesBox.querySelectorAll('button.frame').forEach((frameBtn, index) => {
      // Strip redundant "↗ " from frame timestamp label for cleaner visual rhythm
      const labelSpan = frameBtn.querySelector('span:not(.frame-zoom-trigger)');
      if (labelSpan && labelSpan.textContent.startsWith('↗ ')) {
        labelSpan.textContent = labelSpan.textContent.replace(/^↗\s*/, '');
      }
      if (frameBtn.querySelector('.frame-zoom-trigger')) return;
      const img = frameBtn.querySelector('img');
      if (!img) return;
      const zoom = document.createElement('span');
      zoom.className = 'frame-zoom-trigger';
      zoom.setAttribute('role', 'button');
      zoom.tabIndex = 0;
      zoom.title = currentLang === 'zh-TW' ? '放大檢視原圖' : 'Inspect full-resolution frame';
      zoom.setAttribute('aria-label', zoom.title);
      zoom.innerHTML = ZOOM_SVG;

      const triggerZoom = (e) => {
        e.stopPropagation();
        e.preventDefault();
        const label = labelSpan?.textContent || '';
        const obsInput = byId('observations')?.querySelector(`[data-index="${index}"]`);
        openLightbox({
          src: img.src,
          timeText: label,
          title: currentLang === 'zh-TW' ? `證據影格 #${index + 1}` : `Evidence frame #${index + 1}`,
          caption: obsInput?.value || '',
          onSeek: () => frameBtn.click(),
        });
      };
      zoom.addEventListener('click', triggerZoom);
      zoom.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') triggerZoom(e);
      });
      frameBtn.append(zoom);
    });
  }

  // =========================================================================
  // 6. Candidate Queue: Compact Single-Line Meta, Triage Bar & Semantic Dot
  // =========================================================================
  function compactConfidenceChips() {
    document.querySelectorAll('#events .confidence-chip').forEach((chip) => {
      const raw = chip.dataset.rawConf || chip.textContent;
      chip.dataset.rawConf = raw;
      const m = /([0-9.]+|—)$/.exec(raw);
      if (m) {
        chip.textContent = currentLang === 'zh-TW' ? `信心 ${m[1]}` : `Conf ${m[1]}`;
      }
    });
  }

  function enhanceCandidateCards() {
    const cards = Array.from(document.querySelectorAll('#events .event-card'));
    let unreviewedCards = [];
    let resolved = 0;
    for (const card of cards) {
      const bottomText = card.querySelector('.event-bottom')?.textContent || '';
      const isReviewed = /Reviewed|已審核/.test(bottomText);
      const isDismissed = /Dismissed|已駁回/.test(bottomText);
      const st = isDismissed ? 'dismissed' : isReviewed ? 'reviewed' : 'draft';
      card.dataset.status = st;
      if (st === 'draft') unreviewedCards.push(card);
      else resolved += 1;
    }

    // Update Triage Progress Bar & Semantic Status Dot
    const barWrap = byId('triage-bar-wrap');
    const barFill = byId('triage-bar-fill');
    const ratio = byId('triage-ratio');
    const dot = byId('queue-dot');
    if (cards.length > 0) {
      if (barWrap) barWrap.hidden = false;
      if (barFill) barFill.style.width = `${Math.round((resolved / cards.length) * 100)}%`;
      if (ratio) {
        ratio.hidden = false;
        ratio.textContent = `${resolved}/${cards.length}`;
      }
      if (dot) dot.dataset.state = resolved === cards.length ? 'ok' : 'pending';
    } else {
      if (barWrap) barWrap.hidden = true;
      if (ratio) ratio.hidden = true;
      if (dot) dot.dataset.state = 'idle';
    }

    const nextBtn = byId('next-unreviewed');
    if (nextBtn) {
      const hasOtherUnreviewed = unreviewedCards.some((c) => !c.classList.contains('selected'));
      nextBtn.hidden = !hasOtherUnreviewed;
    }

    compactConfidenceChips();
  }

  function jumpNextUnreviewed() {
    const cards = Array.from(document.querySelectorAll('#events .event-card'));
    const currentIdx = cards.findIndex((c) => c.classList.contains('selected'));
    const ordered = [...cards.slice(currentIdx + 1), ...cards.slice(0, Math.max(0, currentIdx))];
    const target = ordered.find((c) => c.dataset.status === 'draft');
    if (target) {
      target.click();
      target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }

  // =========================================================================
  // 7. Overnight Interactive Enhancements (Verdict Filter Pills & Heatmap)
  // =========================================================================
  function enhanceVerdictPills() {
    const container = byId('stat-verdicts');
    const filter = byId('filter-verdict');
    if (!container || !filter) return;
    const keys = ['confirmed', 'check-suggested', 'unavailable'];
    Array.from(container.children).forEach((pill, i) => {
      const key = keys[i];
      if (!key) return;
      pill.classList.toggle('active-filter', filter.value === key);
      if (pill.dataset.filterBound) return;
      pill.dataset.filterBound = '1';
      pill.setAttribute('role', 'button');
      pill.tabIndex = 0;
      const toggle = () => {
        filter.value = filter.value === key ? '' : key;
        filter.dispatchEvent(new Event('change', { bubbles: true }));
      };
      pill.addEventListener('click', toggle);
      pill.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          toggle();
        }
      });
    });
  }

  function enhanceHeatmapClicks() {
    const grid = byId('hour-grid');
    const camSelect = byId('filter-camera');
    if (!grid || !camSelect) return;
    const rows = Array.from(grid.querySelectorAll('tr')).slice(1);
    rows.forEach((tr) => {
      if (tr.dataset.clickBound) return;
      tr.dataset.clickBound = '1';
      const camLabel = tr.querySelector('th')?.textContent?.trim();
      if (!camLabel) return;
      tr.addEventListener('click', () => {
        const match = Array.from(camSelect.options).find(
          (o) => o.value && (o.textContent === camLabel || o.textContent.startsWith(`${camLabel} ·`)),
        );
        if (!match) return;
        camSelect.value = camSelect.value === match.value ? '' : match.value;
        camSelect.dispatchEvent(new Event('change', { bubbles: true }));
      });
    });
  }

  // =========================================================================
  // 8. Sync Indicators & Keyboard Shortcuts
  // =========================================================================
  function syncBriefIndicators() {
    const obsCount = document.querySelectorAll('#observations .observation').length;
    const obsBadge = byId('tab-obs-count');
    if (obsBadge) obsBadge.textContent = String(obsCount);

    const hasNotes = Boolean(
      byId('supervisor-note')?.value?.trim() ||
        byId('review-notes')?.value?.trim() ||
        byId('dismiss-reason')?.value,
    );
    const dot = byId('tab-notes-dot');
    if (dot) dot.hidden = !hasNotes;

    const briefForm = byId('brief-form');
    const lookBox = byId('look-box');
    if (briefForm && lookBox && briefForm.hidden) {
      lookBox.hidden = true;
    }

    const back = byId('back-overnight');
    if (back) {
      const fromOvernight =
        new URLSearchParams(location.search).has('review') ||
        /Overnight|昨夜排程/.test(byId('recording-type')?.textContent || '');
      back.hidden = !fromOvernight;
    }

    syncDismissChips();
  }

  function initShortcuts() {
    const dlg = byId('shortcuts-dialog');
    byId('shortcuts-btn')?.addEventListener('click', () => {
      if (!dlg) return;
      if (dlg.open) dlg.close();
      else dlg.showModal();
    });
    byId('close-shortcuts')?.addEventListener('click', () => dlg?.close());
    dlg?.addEventListener('click', (e) => {
      if (e.target === dlg) dlg.close();
    });

    window.addEventListener('keydown', (e) => {
      const tag = document.activeElement?.tagName;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag) || e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === '?') {
        e.preventDefault();
        if (dlg?.open) dlg.close();
        else dlg?.showModal();
        return;
      }
      if (byId('review-view')?.hidden) return;

      if (e.key === 'j' || e.key === 'J' || e.key === 'k' || e.key === 'K') {
        const cards = Array.from(document.querySelectorAll('#events .event-card'));
        if (!cards.length) return;
        const idx = cards.findIndex((c) => c.classList.contains('selected'));
        const next = e.key === 'j' || e.key === 'J' ? Math.min(cards.length - 1, idx + 1) : Math.max(0, idx - 1);
        if (next >= 0 && cards[next] && next !== idx) {
          e.preventDefault();
          cards[next].click();
          cards[next].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      } else if (e.key === 'n' || e.key === 'N') {
        e.preventDefault();
        jumpNextUnreviewed();
      } else if (e.key === ',') {
        e.preventDefault();
        stepVideo(-0.2);
      } else if (e.key === '.') {
        e.preventDefault();
        stepVideo(0.2);
      } else if (e.key === 'b' || e.key === 'B') {
        e.preventDefault();
        toggleBoxes();
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        replayCandidate();
      } else if (e.key === ' ') {
        const video = byId('video');
        if (video && video.src && !document.querySelector('dialog[open]')) {
          e.preventDefault();
          if (video.paused) video.play().catch(() => {});
          else video.pause();
        }
      } else if (e.key === '1') {
        activateBriefTab('overview');
      } else if (e.key === '2') {
        activateBriefTab('observations');
      } else if (e.key === '3') {
        activateBriefTab('notes');
      }
    });
  }

  // =========================================================================
  // 9. Bootstrap & MutationObserver
  // =========================================================================
  function runAllEnhancements() {
    enhanceFrames();
    enhanceCandidateCards();
    enhanceVerdictPills();
    enhanceHeatmapClicks();
    syncBriefIndicators();
    updateTransport();
    drawVideoBoxes();
    if (currentLang === 'zh-TW') applyDynamicLocalization();
  }

  function boot() {
    captureOriginals();
    initThemeAndInfo();
    initTransport();
    initBriefTabs();
    initLightbox();
    initShortcuts();
    byId('next-unreviewed')?.addEventListener('click', jumpNextUnreviewed);

    document.querySelectorAll('.ui-lang-btn').forEach((btn) => {
      btn.addEventListener('click', () => applyLanguage(btn.dataset.uiLang));
    });

    byId('dismiss-reason')?.addEventListener('change', syncBriefIndicators);
    byId('review-notes')?.addEventListener('input', syncBriefIndicators);
    byId('supervisor-note')?.addEventListener('input', syncBriefIndicators);
    byId('filter-verdict')?.addEventListener('change', enhanceVerdictPills);

    applyLanguage(currentLang);
    runAllEnhancements();

    let scheduled = false;
    const observer = new MutationObserver(() => {
      if (translatingDom || scheduled) return;
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        runAllEnhancements();
      });
    });
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      characterData: true,
      attributes: true,
      attributeFilter: ['hidden', 'class'],
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();

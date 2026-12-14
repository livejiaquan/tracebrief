'use strict';
(() => {
  const byId = (id) => document.getElementById(id);

  // Guarded DOM write helpers — skip writes when the value has not changed.
  function setText(el, val) {
    if (el && el.textContent !== val) el.textContent = val;
  }
  function setHidden(el, val) {
    const want = Boolean(val);
    if (el && el.hidden !== want) el.hidden = want;
  }
  function setAttr(el, name, val) {
    const next = String(val);
    if (el && el.getAttribute(name) !== next) el.setAttribute(name, next);
  }
  function setDataset(el, key, val) {
    const next = String(val);
    if (el && el.dataset[key] !== next) el.dataset[key] = next;
  }
  function toggleClass(el, cls, force) {
    const want = Boolean(force);
    if (el && el.classList.contains(cls) !== want) el.classList.toggle(cls, want);
  }

  let bodyObserver = null;
  const OBSERVER_OPTS = {
    childList: true,
    subtree: true,
    characterData: true,
    attributes: true,
    attributeFilter: ['hidden', 'class'],
  };
  function withObserverPaused(fn) {
    if (bodyObserver) bodyObserver.disconnect();
    try {
      return fn();
    } finally {
      if (bodyObserver) bodyObserver.observe(document.body, OBSERVER_OPTS);
    }
  }

  // =========================================================================
  // 1. Taiwanese Traditional Chinese (繁體中文 · 台灣) Localization Dictionary
  // =========================================================================
  const ZH_TW = {
    'brand.sub': '倉庫虛驚事件審查',
    'nav.review': '單片審查',
    'nav.overnight': '昨夜總覽',
    'header.local': '本機離線',

    'review.title': '堆高機人車互動審查',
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
    'footage.boundaryShort': '候選只供主管複查 · 畫面距離不等於實際距離',
    'footage.boundary':
      '候選事件僅供主管人工複查輔助。單憑畫面距離無法判定實際物理距離、碰撞或職安違規，請核對原始影像。',

    'look.heading': '視覺檢查（參考）',
    'look.sub': 'UGen300 上的模型看候選畫面，只供參考',

    'brief.emptyTitle': '尚未選取候選事件',
    'brief.emptyBody': '點選左側任一候選事件，即可檢視句證連結、編修簡報並簽核。',
    'tab.overview': '簡報與句證',
    'tab.observations': '觀察紀錄',
    'tab.notes': '備註與語音',
    'brief.overview': '事件摘要',
    'brief.evidenceLinks': '句證連結查核',
    'brief.coverageRuleSummary': '句證連結規則說明',
    'brief.coverageHelp':
      '摘要中每一句陳述皆須對應證據來源：偵測器紀錄、視覺檢查結果，或於句中以方括號引用觀察編號（例如 [obs-2]）。',
    'brief.keepOpen': '待人工複查提醒',
    'brief.observations': '影格對應觀察紀錄',
    'brief.clickTime': '點擊時間碼跳轉畫面',
    'brief.questions': '建議主管確認事項',

    'voice.heading': '主管語音／文字備註',
    'voice.upload': '上傳音檔',

    'brief.dismissReason': '駁回原因',
    'brief.dismissRequired': '（駁回候選時必填）',
    'brief.reviewerNotes': '審查備註',
    'brief.notesRequired': '（選擇「其他原因」時必填）',

    'overnight.title': '昨夜的人車接近候選',
    'overnight.nightLabel': '掃描夜間',
    'overnight.events': '全廠區攝影機候選事件',
    'overnight.emptyTitle': '全廠區單一待審清單',
    'overnight.emptyBody': '夜間掃描完成後，所有攝影機偵測到的候選事件皆會彙整於此。',
    'overnight.grid': '攝影機 × 時段分布',
    'overnight.leading': '先看哪裡',
    'overnight.gridSummary': '點擊攝影機列可快速篩選',
    'overnight.gridCaption':
      '呈現各攝影機每小時偵測到的候選事件數。較密集的格子代表優先檢視區域，不代表風險量化指標。',
    'overnight.scanStatus': '掃描排程與裝置狀態',
    'overnight.staticBoxes': '重複出現的堆高機框（待確認）',
    'overnight.staticSummary': '忽略規則怎麼運作',
    'overnight.staticCaption':
      '多個取樣畫面在同一位置重複出現堆高機框，請確認是固定機具還是真的堆高機。「忽略此物件」只會排除高度重疊的框（即使堆高機移動經過也會排除）；「忽略此區域」會排除該位置內所有堆高機偵測。主管還沒選擇之前，系統不會忽略任何東西。',

    'device.onUgen': 'ASUS UGEN300 · HAILO-10H',
    'device.step1': '偵測',
    'device.step1Sub': 'YOLOX-s · 人員與堆高機定位',
    'device.step2': '視覺檢查',
    'device.step2Sub': 'Qwen2-VL-2B · 看候選畫面裡有沒有人和堆高機',
    'device.step3': '簡報草擬',
    'device.step3Sub': 'Qwen2-VL-2B · 產生事件草稿',

    'stat.cameras': '已掃描攝影機',
    'stat.footage': '總錄影時長',
    'stat.processing': '處理時間',
    'stat.verdicts': '視覺檢查結果（點擊篩選）',
    'stat.reasons': '駁回原因統計',

    'filter.camera': '攝影機',
    'filter.verdict': '視覺檢查結果',
    'filter.order': '排序方式',

    'tools.calibrate': '地板透視校準',
    'tools.ignore': '忽略區域設定',

    'footer.desc': '本機離線邊緣審查 · 可驗證雜湊鏈',

    'export.eyebrow': '可稽核報告匯出',
    'export.title': '匯出審查報告與紀錄',
    'export.lead': '完整收錄觀察紀錄、原始時間碼、審查狀態、待確認事項與雜湊驗證鏈。',
    'export.reviewFiles': '審查報告與可驗證紀錄檔',
    'export.html': '下載完整報告 · HTML',
    'export.pdf': '列印報告 · PDF',
    'export.json': '原始驗證紀錄 · JSON',
    'export.formHeading': '虛驚事件通報單（堆高機，列印用）',
    'export.formHtml': '通報表單 · HTML',
    'export.formPdf': '通報表單 · PDF',
    'export.draftNote': '尚未標記已審查的草稿，在匯出檔案中仍會明確標示為草稿。',

    'lightbox.jump': '影片跳至此時間點',
    'shortcuts.title': '鍵盤快捷鍵',
    'shortcuts.jk': '切換下一筆 ／ 上一筆候選事件',
    'shortcuts.next': '直接跳至下一筆待審候選',
    'shortcuts.space': '播放或暫停原始監控影片',
    'shortcuts.step': '影片微調後退 ／ 前進 0.2 秒',
    'shortcuts.boxes': '切換顯示／隱藏偵測框（只在取樣畫面顯示）',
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
      'shelf-rack': '貨架／料架',
      'other-vehicle': '拖板車／其他車輛',
      'parked-no-person': '停放無人',
      'operator-on-board': '人員為駕駛員',
      duplicate: '重複候選',
      'camera-artefact': '畫面雜訊偽影',
      other: '其他原因',
    },
  };

  // Shared dismiss-reason mapping so WHY DISMISSED pills and row labels match dismiss buttons.
  const SHORT_REASON_EN_TO_ZH = {
    'Shelf or rack': DISMISS_CHIPS_LABELS['zh-TW']['shelf-rack'],
    'Other vehicle': DISMISS_CHIPS_LABELS['zh-TW']['other-vehicle'],
    'Parked, no person': DISMISS_CHIPS_LABELS['zh-TW']['parked-no-person'],
    'Operator on board': DISMISS_CHIPS_LABELS['zh-TW']['operator-on-board'],
    Duplicate: DISMISS_CHIPS_LABELS['zh-TW'].duplicate,
    'Camera artefact': DISMISS_CHIPS_LABELS['zh-TW']['camera-artefact'],
    Other: DISMISS_CHIPS_LABELS['zh-TW'].other,
    'Reason not recorded': '未記錄原因',
  };

  const PROFILE_LABEL_ZH = {
    'Broader search': '廣泛搜尋',
    'Fast search': '快速搜尋',
    'Stricter search': '嚴格搜尋',
    'Fast search (detector v4)': '快速搜尋（detector v4）',
    'Fast search (Stage I detector)': '快速搜尋（Stage I 模型）',
    'Earlier analysis': '先前分析',
  };

  const PROFILE_DESC_ZH = {
    'Include more possible moments for review. Analysis takes longer and can flag irrelevant objects.':
      '納入更多可能的人車接近片段供審查。分析耗時較長，也可能標出無關物件。',
    'Purpose-trained compact detector (YOLOX-s, detector v5: v4 fine-tuned with real factory CCTV). About a second per clip on CPU. It passed its registered test on real CCTV from cameras seen in training (frames labelled by models, a sample checked by a person), and at an unseen real site it found only about a third of the forklifts; review the original footage.':
      '專用精簡偵測模型（YOLOX-s，detector v5：以真實廠區 CCTV 微調 v4）。CPU 上每段約 1 秒；在訓練見過的真實攝影機測試通過（影格由模型標註並經人工抽查），但在未見過的新場域只偵測到約三分之一的堆高機，請仍核對原始影像。',
    'Filter out lower-confidence detections. This can miss visible interactions; review the original footage.':
      '過濾信心度較低的偵測結果。可能會漏掉肉眼可見的互動，請仍核對原始影像。',
    'Detector v4 (YOLOX-s), the Fast search detector until 2026-11-27. Kept so the published v4 results can be reproduced; on the UGen300 it needs the v4 HEF (TRACEBRIEF_HAILO_DETECTOR=detector_v4).':
      'Detector v4（YOLOX-s），為 2026-11-27 前的快速搜尋模型，保留用於重現已發布的 v4 結果；在 UGen300 上需使用 v4 HEF（TRACEBRIEF_HAILO_DETECTOR=detector_v4）。',
    'The Stage I YOLOX-tiny, trained on synthetic footage only. Kept so the Stage I results can be reproduced; it found none of the forklifts in our real-image tests. Not compiled for the UGen300.':
      'Stage I YOLOX-tiny，僅以合成影像訓練，保留用於重現 Stage I 結果；在真實影像測試中未偵測到堆高機，未針對 UGen300 編譯。',
  };

  const WEEKDAY_ZH = {
    Mon: '週一',
    Tue: '週二',
    Wed: '週三',
    Thu: '週四',
    Fri: '週五',
    Sat: '週六',
    Sun: '週日',
  };
  const MONTH_ZH = {
    Jan: '1',
    Feb: '2',
    Mar: '3',
    Apr: '4',
    May: '5',
    Jun: '6',
    Jul: '7',
    Aug: '8',
    Sep: '9',
    Oct: '10',
    Nov: '11',
    Dec: '12',
  };
  const PHASE_ZH = {
    detection: '偵測',
    'visual checks': '視覺檢查',
    drafts: '簡報草擬',
    Detection: '偵測',
    'Visual checks': '視覺檢查',
    Drafts: '簡報草擬',
  };

  function formatZhDay(wd, day, mon) {
    const mNum = MONTH_ZH[mon];
    const wZh = WEEKDAY_ZH[wd];
    if (!mNum || !wZh) return null;
    return `${mNum}月${Number(day)}日（${wZh}）`;
  }

  function translateDurationZh(str) {
    if (!str) return str;
    const s = str.trim();
    let m;
    if ((m = /^(\d+) min (\d+) s$/.exec(s))) return `${m[1]} 分 ${m[2]} 秒`;
    if ((m = /^(\d+) h (\d+) min$/.exec(s))) return `${m[1]} 時 ${m[2]} 分`;
    if ((m = /^(\d+) s$/.exec(s))) return `${m[1]} 秒`;
    if ((m = /^([0-9.]+) min$/.exec(s))) return `${m[1]} 分鐘`;
    if ((m = /^([0-9.]+) h$/.exec(s))) return `${m[1]} 小時`;
    return s;
  }

  function translateYnZh(val) {
    const v = (val || '').trim().toLowerCase();
    if (v === 'yes') return '有';
    if (v === 'no') return '無';
    if (v === 'uncertain') return '不確定';
    return val;
  }

  const SELECT_OPTION_ZH = {
    'event-sort': {
      confidence: '偵測信心度優先',
      time: '依錄影時間順序',
    },
    'filter-verdict': {
      '': '所有檢查結果',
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
    ['Mark reviewed ✓', '標記已審查 ✓'],
    ['Reviewed ✓', '已審查 ✓'],
    ['No selection', '尚未選取'],
    ['No candidates', '無候選事件'],
    ['Draft', '草稿'],
    ['Draft · saved version', '草稿 · 已儲存版本'],
    ['✓ Reviewed', '✓ 已審查'],
    ['✓ Reviewed · saved version', '✓ 已審查 · 已儲存版本'],
    ['Dismissed', '已駁回'],
    ['Dismissed · saved version', '已駁回 · 已儲存版本'],
    ['− Dismissed', '− 已駁回'],
    ['● Needs review', '● 待審查'],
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
    ['0 frames', '0 張影格'],
    ['No image', '無縮圖'],
    ['shown above', '顯示於上方'],
    ['High', '高'],
    ['Medium', '中'],
    ['Low', '低'],
    ['time from file tag', '時間取自檔案標籤'],
    ['time from file date', '時間取自檔案日期'],
    ['Run a review to find candidate moments in this recording.', '點擊上方「開始分析」以偵測此影片中的候選事件。'],
    ['Highest detector confidence first. Nothing is dropped.', '依偵測信心度排序，保留全部候選。'],
    ['In recording order. Nothing is dropped.', '依影片時間排序，保留全部候選。'],
    ['Open review →', '開啟審查 →'],
    ['None dismissed', '目前無駁回'],
    ['All cameras', '所有攝影機'],
    ['Idle', '待機中'],
    ['Scanning', '掃描中'],
    ['Paused', '已暫停'],
    ['Stopped', '已停止'],
    ['Unreachable', '無法連線'],
    ['Ready · idle', '就緒 · 待機中'],
    ['Loading models', '正在載入模型'],
    ['Not ready', '尚未就緒'],
    ['Nothing yet this session', '本次工作階段尚無紀錄'],
    ['Waiting for new recordings', '等待新錄影匯入'],
    ['No recording finished yet', '尚無已完成的錄影'],
    ['● Record', '● 開始錄音'],
    ['■ Stop', '■ 停止錄音'],
    ['Spoken · saved', '語音 · 已儲存'],
    ['Saved', '已儲存'],
    ['Transcribing', '轉錄中'],
    ['Draft transcript', '轉錄草稿'],
    ['Typed by the supervisor.', '由主管手動輸入。'],
    ['Voice note availability is unknown.', '無法確認語音備註可用狀態。'],
    ['Transcribing on the UGen300… the first note of a session also loads Whisper, a few seconds more.', '正在 UGen300 上轉錄語音…本次首次轉錄需載入 Whisper 模型，會多花幾秒。'],
    ['Waiting for the UGen300: it is busy with an analysis or a draft…', '等待 UGen300 完成目前的分析或草稿…'],
    ['No speech was recognised. Record again or type the note.', '未辨識到語音內容，請重新錄音或直接輸入文字。'],
    ['Check the transcript and correct it, then save the review: the note is saved as you leave it.', '請檢查並修正轉錄文字，再按儲存：系統會依目前文字儲存。'],
    ['Draft the Chinese text', '產生繁體中文草稿'],
    ['Retry the Chinese draft', '重試產生中文草稿'],
    ['Unsaved changes.', '有尚未儲存的變更。'],
    ['Changes saved.', '變更已儲存。'],
    ['Candidate reopened as a draft.', '已重新開啟為草稿狀態。'],
    ['Candidate dismissed. Your reason and evidence are retained in the export.', '已駁回此候選。駁回原因與證據會保留在匯出報告中。'],
    ['Marked reviewed. The sentences without a link are exported as accepted by you.', '已標記為已審查。未連結證據的句子將於匯出時標註為由主管接受。'],
    ['Saved and marked reviewed. Your edits are included in the export.', '已儲存並標記為已審查。您的修改將一併匯出。'],
    ['Saved. You edited this again while saving; save once more to keep the latest edit.', '已儲存先前版本。儲存期間您又做了修改，請再按一次儲存以保留最新內容。'],
    ['Link each unsupported sentence to an observation, such as [obs-2], or remove it.', '請將未連結證據的句子加上觀察編號（例如 [obs-2]），或將該句移除。'],
    ['Stop the voice recording first: the note is transcribed before it is saved.', '請先停止錄音：語音備註需先完成轉錄才能儲存。'],
    ['Draft · check the evidence before marking this record reviewed.', '草稿狀態 · 核對影像證據後再標記已審查。'],
    ['Reviewed · the record remains editable.', '已審查 · 此紀錄仍可隨時修訂並留存驗證鏈。'],
    ['Dismissed · reason retained. Reopen as draft or mark reviewed.', '已駁回 · 原因已留存，可隨時重開或改為已審查。'],
    ['Saved review loaded.', '已載入先前儲存的審查紀錄。'],
    ['Your most recent saved review has been restored.', '已自動還原最近一次的審查紀錄。'],
    ['No recurring forklift boxes to suggest for this night.', '昨夜沒有重複出現的堆高機框。'],
    ['Visual check: person and forklift seen', '視覺檢查：看到人員與堆高機'],
    ['Visual check: check for a false candidate', '視覺檢查：建議人工確認'],
    ['Writing the description of this crop on the UGen300…', '正在 UGen300 上產生此裁切畫面的說明…'],
    ['No description was generated for this check.', '此次視覺檢查未產生畫面說明。'],
    ['Choose a dismiss reason before dismissing this candidate.', '請先選擇駁回原因，再駁回此候選事件。'],
    ['Add a reviewer note explaining the reason: the reason chosen is Other.', '因選擇「其他原因」，請於審查備註中說明。'],
    ['Ignore this object', '忽略此物件'],
    ['Ignore this area', '忽略此區域'],
    ['Open in the zone editor', '在區域編輯器開啟'],
    ['Detector record', '偵測器紀錄'],
    ['Visual check · a model note', '視覺檢查 · 模型附註'],
    ['Cites an observation', '引用觀察紀錄'],
    ['No overview yet', '尚未填寫摘要'],
    ['Not in the detector record or the visual check, and cites no observation.', '不在偵測器紀錄或視覺檢查中，且未引用任何觀察編號。'],
    ['Not in the detector record or the visual check, and cites no observation. Accepted as written.', '不在偵測器紀錄或視覺檢查中，且未引用任何觀察編號。已由主管接受原句。'],
    ['Uses a number that is not in the observations or the visual check.', '包含觀察紀錄或視覺檢查中未出現的數字。'],
    ['Uses a number that is not in the observations or the visual check. Accepted as written.', '包含觀察紀錄或視覺檢查中未出現的數字。已由主管接受原句。'],
    ['Asserts a consequence or responsibility the footage review has not established.', '包含影像審查尚未證實的後果或責任歸屬敘述。'],
    ['Asserts a consequence or responsibility the footage review has not established. Accepted as written.', '包含影像審查尚未證實的後果或責任歸屬敘述。已由主管接受原句。'],
    ['Not configured', '尚未設定站點'],
    ['No site scan configured', '尚未設定夜間掃描站點'],
    ['No scanned nights yet', '尚無已掃描的夜間紀錄'],
    ['Loading scanned nights…', '正在載入夜間掃描清單…'],
    ['Loading the overnight scan…', '正在載入昨夜掃描資料…'],
    ['Loading available recordings…', '正在載入可用錄影…'],
    ['Loading search approaches…', '正在載入偵測模式…'],
    ['Choose a sample recording', '選擇範例錄影'],
    ['Sample recordings unavailable', '無法載入範例錄影'],
    ['Cameras appear here once they are scanned.', '掃描完成後，各攝影機時段分布將顯示於此。'],
    ['No candidates match. Change the filters or the night.', '目前篩選條件無相符候選事件，請調整篩選或切換夜間。'],
    ['Linked frames appear here after analysis.', '分析完成後，對應的關鍵影格會顯示於此。'],
    ['No candidate evidence frames.', '無候選證據影格。'],
    ['No linked frames for this candidate.', '此候選沒有對應影格。'],
    ['Synthetic warehouse · development example', '合成倉儲 · 開發範例'],
    ['Sample recording', '範例錄影'],
    ['Uploaded recording', '上傳錄影'],
    [
      'Synthetic warehouse footage. Development example; review candidate interactions, not a verified safety incident.',
      '合成倉儲範例影片（開發測試用）；請審查候選互動事件，並非真實職安事故。',
    ],
    [
      'No candidate interactions found. This does not establish that the recording is free of risk. Review the source footage as needed.',
      '未偵測到候選互動事件。這不代表錄影完全沒有風險，請依需要檢視原始影像。',
    ],
    [
      'No site scan is running. Start TraceBrief with a site file (TRACEBRIEF_SITE or --site) to scan an NVR export folder overnight.',
      '目前未啟動全廠區夜間掃描。請以站點設定檔（TRACEBRIEF_SITE 或 --site）啟動 TraceBrief 以掃描 NVR 匯出資料夾。',
    ],
    [
      'No candidates were found this night. This does not establish that the footage is free of risk.',
      '昨夜未偵測到候選事件。這不代表錄影完全沒有風險，請依需要檢視原始影像。',
    ],
    ['Waiting for the first recordings in the watch folder.', '等待監控資料夾匯入首批錄影。'],
    [
      "Every camera's footage, checked overnight. Open a candidate to review its evidence.",
      '昨夜已掃描各攝影機錄影。點選任一候選以審查影像證據。',
    ],
    ["Times are the site's local wall-clock time.", '時間為廠區當地時間。'],
    [
      'Sample recordings are synthetic warehouse scenes. Upload your own footage to review another recording.',
      '內建範例為合成倉儲場景，您也可隨時上傳廠區實際監控錄影於本機離線審查。',
    ],
    ['Upload a recording to start. No bundled samples are available.', '請上傳錄影以開始分析（無內建範例影片）。'],
    ['Preview the recording, then run a review to find candidate moments.', '可先預覽錄影，再點擊「開始分析」尋找候選事件。'],
    ['Choose a search approach for the next review.', '請選擇下一次分析要使用的偵測模式。'],
    ['No search approaches available.', '目前沒有可用的偵測模式。'],
    ['Search approaches could not be loaded. Reload to start a new review.', '無法載入偵測模式，請重新整理頁面。'],
    ['Connecting to the local review service…', '正在連線至本機審查服務…'],
    ['Preparing recording for local analysis…', '正在準備錄影進行本機分析…'],
    ['Loading the UGen300 models', '正在載入 UGen300 模型…'],
    ['Reading local video and starting detection', '正在讀取本機影片並啟動偵測…'],
    ['Building observations and linked frames', '正在建立觀察紀錄與對應影格…'],
    ['Analyzing the recording locally…', '正在本機分析錄影…'],
    ['Analysis complete. Review each observation before approval.', '分析完成，請逐一核對觀察紀錄後再標記已審查。'],
    ['Analysis complete. You can open it in a new tab and keep working on this review.', '分析完成，您可在新分頁開啟結果並繼續目前的審查。'],
    ['Save your current changes before exporting the review.', '匯出審查報告前請先儲存目前的變更。'],
    ['Your edits are still on this page. Retry saving before leaving.', '您的修改仍保留在此頁面，離開前請重試儲存。'],
    ['Writing the local draft for this recording. The evidence is ready to inspect meanwhile.', '正在本機撰寫此錄影的事件草稿，期間您可先檢視影像證據。'],
    ['Draft queued behind the analysis that is running now…', '草稿撰寫已排入佇列，等待目前分析完成…'],
    ['Draft written locally. Check it against the evidence before marking it reviewed.', '已於本機完成草稿撰寫，請核對影像證據後再標記已審查。'],
    ['Draft method: the local draft is written when this review is first opened.', '草稿來源：首次開啟此審查時於本機產生草稿。'],
    ['Visual check unavailable.', '目前無法使用視覺檢查（未載入本機 VLM 模型）。'],
    ['Visual check model is not configured.', '尚未設定本機視覺檢查模型。'],
    ['Voice notes need the UGen300.', '語音轉錄需搭配 ASUS UGen300；CPU 模式可直接手動輸入備註。'],
    ['Local video review and report export.', '本機影片審查與報告匯出'],
    ['Overnight scan of the NVR export folder.', 'NVR 匯出資料夾昨夜排程掃描。'],
    ["Checking the record's hash chain…", '正在驗證紀錄雜湊鏈…'],
    [
      'PDF export needs Microsoft Edge, Google Chrome or Chromium on this PC, and none was found. Open the HTML and print it to PDF instead.',
      '匯出 PDF 需要本機安裝 Microsoft Edge、Google Chrome 或 Chromium，目前未偵測到。請改下載 HTML 並以瀏覽器列印為 PDF。',
    ],
    [
      'One print-ready page per candidate that was not dismissed, with the evidence frames, the hashes and a sign-off box.',
      '每筆未駁回候選一頁（適合列印），含證據影格、雜湊值與簽核欄。',
    ],
    [
      'Every candidate was dismissed, so the form lists them without a report page.',
      '所有候選皆已駁回，表單僅列出清單，不產生個別通報頁。',
    ],
    [
      '繁體中文 form ready. Detector sentences use fixed translations; sentences translated by the local model are marked 模型草稿，待主管確認.',
      '繁體中文表單已就緒。偵測器句子使用固定譯文；本機模型翻譯的句子會標註「模型草稿，待主管確認」。',
    ],
    ['Drafting the Chinese text locally…', '正在本機產生繁體中文草稿…'],
    ['Backend', '運算後端'],
    ['Device', '裝置'],
    ['Queue', '佇列'],
    ['Now', '目前狀態'],
    ['Phase', '執行階段'],
    ['Throughput', '處理速率'],
    ['Last file', '最後完成檔案'],
    ['Watch folder', '監控資料夾'],
    ['Ignored', '已忽略偵測'],
    ['Note', '備註'],
    ['Host CPU', '本機 CPU'],
    ['Not used (TRACEBRIEF_BACKEND=cpu)', '未使用（TRACEBRIEF_BACKEND=cpu）'],
  ]);

  const ZOOM_SVG =
    '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6M8 11h6"/></svg>';

  const PLAY_SVG =
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>';
  const PAUSE_SVG =
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>';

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

  function translateFormStatusComposite(trimmed) {
    let out = trimmed;
    let changed = false;
    const rules = [
      [
        /Some sentences print in English\./g,
        '部分句子將以英文印出。',
      ],
      [
        /(\d+) briefs? fell back to English on the form\./g,
        (_, n) => `有 ${n} 份簡報在表單中改以英文印出。`,
      ],
      [
        /(\d+) briefs? still need a Chinese draft from the local Qwen2\.5 model \(about 10–20 s each\); until then those sentences print in English\./g,
        (_, n) => `尚有 ${n} 份簡報待本機 Qwen2.5 模型產生中文草稿（每份約 10–20 秒）；完成前這些句子會以英文印出。`,
      ],
      [
        /The local language model is not configured, so sentences written by a model print in English, with a note on the form\./g,
        '尚未設定本機翻譯模型，因此由模型撰寫的句子會以英文印出，並在表單上註明。',
      ],
    ];
    for (const [re, rep] of rules) {
      const next = out.replace(re, rep);
      if (next !== out) {
        out = next;
        changed = true;
      }
    }
    return changed ? out : null;
  }

  function translateDynamicText(text) {
    if (!text) return null;
    const trimmed = text.trim();
    if (!trimmed) return null;
    if (EXACT_DYNAMIC_ZH.has(trimmed)) return EXACT_DYNAMIC_ZH.get(trimmed);
    if (PROFILE_LABEL_ZH[trimmed]) return PROFILE_LABEL_ZH[trimmed];

    let m;
    // Overnight night selector: "Night of Tue 8 Dec 2026"
    if ((m = /^Night of ([A-Z][a-z]{2}),? (\d{1,2}) ([A-Z][a-z]{2}) (\d{4})$/.exec(trimmed))) {
      const dayZh = formatZhDay(m[1], m[2], m[3]);
      if (dayZh) return `${m[4]}年${dayZh}夜間`;
    }
    // Overnight subtitle (#night-intro)
    if (
      (m =
        /^Night of ([A-Z][a-z]{2}),? (\d{1,2}) ([A-Z][a-z]{2}): (\d+) recordings? from (\d+) cameras? checked(?:, (\d+) still to scan)?(?:, (\d+) could not be read)?\. Open a candidate to review its evidence\.$/.exec(
          trimmed,
        ))
    ) {
      const dayZh = formatZhDay(m[1], m[2], m[3]);
      if (dayZh) {
        return `${dayZh}夜間：已檢查 ${m[5]} 支攝影機共 ${m[4]} 段錄影${m[6] ? `，尚有 ${m[6]} 段待掃描` : ''}${m[7] ? `，${m[7]} 段無法讀取` : ''}。點選任一候選以審查影像證據。`;
      }
    }
    // Overnight row date: "Wed 9 Dec"
    if ((m = /^([A-Z][a-z]{2}),? (\d{1,2}) ([A-Z][a-z]{2})$/.exec(trimmed))) {
      const dayZh = formatZhDay(m[1], m[2], m[3]);
      if (dayZh) return dayZh;
    }
    // Overnight notice summary
    if (
      (m =
        /^(\d+) events? \((\d+) candidates?\) from (.+)\. Repeated candidates of one forklift are one event\. The visual check is advisory: open each one and check the frames\.$/.exec(
          trimmed,
        ))
    ) {
      return `來自 ${m[3]}：共 ${m[1]} 件事件（${m[2]} 筆候選）。同一台堆高機的連續候選會合併為同一事件。視覺檢查僅供參考，請點開逐一核對畫面。`;
    }
    if ((m = /^None found so far: (\d+) recordings? of this night still to scan\.$/.exec(trimmed))) {
      return `目前尚無候選事件：昨夜尚有 ${m[1]} 段錄影待掃描。`;
    }
    if ((m = /^The overnight list could not be loaded: (.+)$/.exec(trimmed))) {
      return `無法載入昨夜清單：${m[1]}`;
    }
    // Overnight footer
    if ((m = /^Times are the site's wall-clock time \(UTC([^)]+)\)\. Window (.+)\.$/.exec(trimmed))) {
      return `時間為廠區當地時間（UTC${m[1]}）。掃描時段：${m[2] === 'all day' ? '全天' : m[2]}。`;
    }
    // Candidate / review counters
    if ((m = /^(\d+) of (\d+) candidates? resolved$/.exec(trimmed))) {
      return `已處理 ${m[1]}／${m[2]} 筆候選`;
    }
    if ((m = /^(\d+) linked observations?$/.exec(trimmed))) {
      return `${m[1]} 筆對應影格`;
    }
    if ((m = /^(\d+) observations? →$/.exec(trimmed))) {
      return `${m[1]} 筆觀察 →`;
    }
    // Verdict pills & WHY DISMISSED pills
    if ((m = /^(\d+) · Both seen$/.exec(trimmed))) {
      return `${m[1]} · 雙方皆確認`;
    }
    if ((m = /^(\d+) · Check candidate$/.exec(trimmed))) {
      return `${m[1]} · 建議複查`;
    }
    if ((m = /^(\d+) · Not checked$/.exec(trimmed))) {
      return `${m[1]} · 尚未複查`;
    }
    if ((m = /^(\d+) · (.+)$/.exec(trimmed)) && SHORT_REASON_EN_TO_ZH[m[2]]) {
      return `${m[1]} · ${SHORT_REASON_EN_TO_ZH[m[2]]}`;
    }
    if ((m = /^− Dismissed · (.+)$/.exec(trimmed))) {
      return `− 已駁回 · ${SHORT_REASON_EN_TO_ZH[m[1]] || m[1]}`;
    }
    // Evidence coverage badge & card link-chip & basis
    if ((m = /^✓ (\d+) of (\d+) sentences? linked( · saved version)?$/.exec(trimmed))) {
      return `✓ ${m[1]}/${m[2]} 句已連結證據${m[3] ? ' · 已儲存版本' : ''}`;
    }
    if ((m = /^Needs review · (\d+) sentences? without a link( · saved version)?$/.exec(trimmed))) {
      return `待複查 · ${m[1]} 句缺少證據連結${m[2] ? ' · 已儲存版本' : ''}`;
    }
    if ((m = /^(\d+) sentences? accepted as written( · saved version)?$/.exec(trimmed))) {
      return `${m[1]} 句已由主管接受原句${m[2] ? ' · 已儲存版本' : ''}`;
    }
    if ((m = /^(\d+) sentences? without an evidence link$/.exec(trimmed))) {
      return `${m[1]} 句缺少證據連結`;
    }
    if ((m = /^Cites (.+), which (?:is|are) not in the observation record\.( Accepted as written\.)?$/.exec(trimmed))) {
      return `引用了 ${m[1]}，但觀察紀錄中沒有此編號。${m[2] ? '已由主管接受原句。' : ''}`;
    }
    if ((m = /^Visual check (.+)$/.exec(trimmed))) {
      return `視覺檢查 ${m[1]}`;
    }
    // Event range (#event-range)
    if (
      (m =
        /^Observed incident time · ([^·(]+?)(?: \(([^)]+) into the recording\))? · Playback window · ([^·]+) · Candidate (\d+)$/.exec(
          trimmed,
        ))
    ) {
      return `觀測事件時間 · ${m[1].trim()}${m[2] ? `（影片內 ${m[2]}）` : ''} · 播放區段 · ${m[3].trim()} · 候選 #${m[4]}`;
    }
    // Look meta (#look-meta)
    if (
      (m =
        /^(.+?) · key frame ([^·]+) · forklift ([^,]+), person ([^·]+?)( · it did not see both, so check the frame before dismissing)?$/.exec(
          trimmed,
        ))
    ) {
      return `${m[1]} · 關鍵影格 ${m[2].trim()} · 堆高機：${translateYnZh(m[3])}、人員：${translateYnZh(m[4])}${m[5] ? ' · 未同時看到兩者，駁回前請先核對畫面' : ''}`;
    }
    if ((m = /^The description could not be written: (.+)$/.exec(trimmed))) {
      return `無法產生畫面說明：${m[1]}`;
    }
    // Search approach help drawer (#profile-help) & recorded profile
    if ((m = /^For the next review: (.+)$/.exec(trimmed))) {
      const zhDesc = PROFILE_DESC_ZH[m[1]];
      return zhDesc ? `下次分析將使用：${zhDesc}` : `下次分析將使用：${m[1]}`;
    }
    if ((m = /^This review: (.+)$/.exec(trimmed))) {
      return `本次模式：${PROFILE_LABEL_ZH[m[1]] || m[1]}`;
    }
    if ((m = /^Draft method: (.+)$/.exec(trimmed))) {
      return `草稿來源：${m[1]}`;
    }
    // Overnight progress & per-row counts
    if ((m = /^(\d+) of (\d+) reviewed$/.exec(trimmed))) {
      return `已審查 ${m[1]}／${m[2]}`;
    }
    if ((m = /^Detector confidence ([0-9.]+|—)$/.exec(trimmed))) {
      return `信心度 ${m[1]}`;
    }
    if (
      (m =
        /^Morning review: (\d+) of (\d+) events? done · (\d+) of (\d+) candidates? reviewed or dismissed$/.exec(
          trimmed,
        ))
    ) {
      return `晨間審查：已完成 ${m[1]}／${m[2]} 件 · 已處理 ${m[3]}／${m[4]} 筆候選`;
    }
    if ((m = /^Morning review complete: all (\d+) events? reviewed or dismissed$/.exec(trimmed))) {
      return `晨間審查完成：全部 ${m[1]} 件皆已處理`;
    }
    // Overnight candidate details summary
    if (
      (m =
        /^(\d+)(?: of (\d+))? candidates(?: match)? · (\d+) both seen · over (.+)$/.exec(trimmed))
    ) {
      const head = m[2] ? `符合 ${m[1]}/${m[2]} 筆候選` : `${m[1]} 筆候選`;
      return `${head} · ${m[3]} 筆雙方皆確認 · 歷時 ${translateDurationZh(m[4])}`;
    }
    // Overnight summary stats
    if ((m = /^(\d+) of (\d+)$/.exec(trimmed))) {
      return `${m[1]} / ${m[2]}`;
    }
    if (/^(?:\d+ min \d+ s|\d+ h \d+ min|\d+ s|[0-9.]+ min|[0-9.]+ h)$/.test(trimmed)) {
      return translateDurationZh(trimmed);
    }
    // Device strip & scan status
    if ((m = /^Running now · (\d+) files? in this step$/.exec(trimmed))) {
      return `執行中 · 此階段共 ${m[1]} 檔`;
    }
    if ((m = /^(\d+) files? waiting$/.exec(trimmed))) {
      return `${m[1]} 檔等待中`;
    }
    if ((m = /^(\d+) files? · (.+) this session$/.exec(trimmed))) {
      return `本次已完成 ${m[1]} 檔 · ${translateDurationZh(m[2])}`;
    }
    if ((m = /^Running (.+)$/.exec(trimmed)) && PHASE_ZH[m[1]]) {
      return `執行中：${PHASE_ZH[m[1]]}`;
    }
    if ((m = /^Paused: (.+)$/.exec(trimmed))) {
      return `已暫停：${m[1]}`;
    }
    if ((m = /^UGen300 · (ready|loading|failed|unknown)$/.exec(trimmed))) {
      const st = { ready: '就緒', loading: '載入中', failed: '異常', unknown: '未知' }[m[1]];
      return `UGen300 · ${st}`;
    }
    if (
      (m =
        /^(\d+) to scan · (\d+) settling · (\d+) done · (\d+) failed · (\d+) outside window(?: · (\d+) removed before settling)?$/.exec(
          trimmed,
        ))
    ) {
      return `待掃描 ${m[1]} · 等待寫入 ${m[2]} · 完成 ${m[3]} · 失敗 ${m[4]} · 時段外 ${m[5]}${m[6] ? ` · 寫入前移除 ${m[6]}` : ''}`;
    }
    if ((m = /^None waiting · waiting: (.+)$/.exec(trimmed))) {
      const rest = m[1]
        .replace(/detection/g, '偵測')
        .replace(/visual checks/g, '視覺檢查')
        .replace(/drafts/g, '草稿');
      return `目前無待處理檔案 · 等待中：${rest}`;
    }
    if (
      (m =
        /^(\d+ h \d+ min|\d+ min \d+ s|\d+ s) of footage, (\d+ h \d+ min|\d+ min \d+ s|\d+ s) of processing summed per file, all scanned files$/.exec(
          trimmed,
        ))
    ) {
      return `已掃描全部檔案：總錄影 ${translateDurationZh(m[1])}，逐檔累計處理時間 ${translateDurationZh(m[2])}`;
    }
    if (
      (m =
        /^(\d+ h \d+ min|\d+ min \d+ s|\d+ s) of footage in (\d+ h \d+ min|\d+ min \d+ s|\d+ s) elapsed \(([^)]+)× real time\) this session$/.exec(
          trimmed,
        ))
    ) {
      return `本次工作階段：處理 ${translateDurationZh(m[1])} 錄影，實際耗時 ${translateDurationZh(m[2])}（${m[3]}× 即時倍率）`;
    }
    // Static recurring box item description (preserves camera name)
    if (
      (m =
        /^(.+?): similar forklift boxes appeared in (\d+)% of sampled 10-second windows, ([^,]+), across (\d+) recordings?\. Repeated forklift-like box in sampled footage — confirm this is fixed equipment before saving a rule$/.exec(
          trimmed,
        ))
    ) {
      return `${m[1]}：在 ${m[2]}% 的 10 秒取樣視窗中（${m[3]}，共 ${m[4]} 段錄影）於同一位置重複出現堆高機框 — 請確認此處為固定機具後再儲存忽略規則。`;
    }
    if ((m = /^Suggestions could not be loaded: (.+)$/.exec(trimmed))) {
      return `無法載入建議清單：${m[1]}`;
    }
    // Export dialog: #pdf-status, #form-status, #chain-status
    if ((m = /^PDFs are printed on this PC by (.+), headless\.$/.exec(trimmed))) {
      return `PDF 由本機 ${m[1]} 無介面列印產生。`;
    }
    if (
      (m =
        /^English form: (\d+) pages?, one per candidate that was not dismissed, with the brief as written, the evidence frames, the hashes and a sign-off box\.$/.exec(
          trimmed,
        ))
    ) {
      return `英文表單：共 ${m[1]} 頁（每筆未駁回候選一頁），包含簡報原文、證據影格、雜湊值與簽核欄。`;
    }
    if ((m = /^Drafting the Chinese text \((\d+) of (\d+) briefs?\)…$/.exec(trimmed))) {
      return `正在產生繁體中文草稿（第 ${m[1]}／${m[2]} 份簡報）…`;
    }
    if (
      (m = /^The Chinese text could not be drafted: (.+) The form prints those sentences in English\.$/.exec(
        trimmed,
      ))
    ) {
      return `無法產生中文草稿：${m[1]} 表單中這些句子將以英文印出。`;
    }
    const formComp = translateFormStatusComposite(trimmed);
    if (formComp) return formComp;

    if (
      (m =
        /^✓ Hash chain verified: (\d+) (?:entry|entries), head ([0-9a-f]+…)( · the source video matches its anchored SHA-256)?$/.exec(
          trimmed,
        ))
    ) {
      return `✓ 雜湊鏈驗證通過：共 ${m[1]} 筆紀錄，鏈頭 ${m[2]}${m[3] ? ' · 原始影片與錨定 SHA-256 一致' : ''}`;
    }
    if ((m = /^Hash chain broken(?: at entry (\d+))?: (.+)$/.exec(trimmed))) {
      return `雜湊鏈異常${m[1] !== undefined ? `（第 ${m[1]} 筆）` : ''}：${m[2]}`;
    }
    if ((m = /^The hash chain could not be checked: (.+)$/.exec(trimmed))) {
      return `無法驗證雜湊鏈：${m[1]}`;
    }
    // Review notices, errors, voice status
    if ((m = /^MOMENT (\d+)$/.exec(trimmed))) {
      return `片段 ${m[1]}`;
    }
    if ((m = /^(\d+) candidate moments? found\. Inspect the evidence before marking a brief reviewed\.$/.exec(trimmed))) {
      return `共偵測到 ${m[1]} 筆候選事件，請核對影像證據後再標記已審查。`;
    }
    if ((m = /^Could not save: (.+)$/.exec(trimmed))) {
      return `無法儲存：${m[1]}`;
    }
    if ((m = /^Uploading (.+) to the local workspace…$/.exec(trimmed))) {
      return `正在上傳 ${m[1]} 至本機工作區…`;
    }
    if ((m = /^Scanning (.+)$/.exec(trimmed))) {
      return `正在掃描 ${m[1]}…`;
    }
    if ((m = /^Writing the local draft \((\d+) of (\d+) candidates?\)…$/.exec(trimmed))) {
      return `正在本機撰寫草稿（第 ${m[1]}／${m[2]} 筆候選）…`;
    }
    if ((m = /^Analysis could not finish: (.+)$/.exec(trimmed))) {
      return `分析未能完成：${m[1]}`;
    }
    if ((m = /^Upload failed: (.+)$/.exec(trimmed))) {
      return `上傳失敗：${m[1]}`;
    }
    if ((m = /^The draft could not be written: (.+) The evidence remains available for review\.$/.exec(trimmed))) {
      return `無法產生草稿：${m[1]} 影像證據仍可正常審查。`;
    }
    if ((m = /^Recording… (\d+) s of (\d+) s\. Press Stop when done\.$/.exec(trimmed))) {
      return `錄音中… ${m[1]} / ${m[2]} 秒，完成後請按「停止錄音」。`;
    }
    if ((m = /^The note could not be transcribed: (.+)$/.exec(trimmed))) {
      return `語音轉錄失敗：${m[1]}`;
    }
    return null;
  }

  function translateNightRowAriaLabel(label) {
    const m = /^(.+?) at (\d{2}:\d{2}:\d{2}|—): (\d+) candidates?, (✓ Both seen|Check candidate|Not checked)\. Open review\.$/.exec(
      label || '',
    );
    if (!m) return null;
    const verdictZh = EXACT_DYNAMIC_ZH.get(m[4]) || m[4];
    return `${m[1]} 於 ${m[2]}：共 ${m[3]} 筆候選，${verdictZh}。開啟審查。`;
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
        '#look-description',
        '#look-meta',
        '#recording-type',
        '#recording-title',
        '#recorded-profile',
        '#source-badge',
        '#event-range',
        '#generation-label',
        '#profile-help',
        '#night-intro',
        '#night-notice',
        '#night-footer',
        '#stat-cameras',
        '#stat-footage',
        '#stat-processing',
        '#voice-availability',
        '#voice-state',
        '#voice-meta',
        '#voice-status',
        '#queue-status',
        '#evidence-count',
        '#event-order-note',
        '#save-status',
        '#notice',
        '#scan-state',
        '#device-headline',
        '#device-now',
        '#device-strip .device-steps em',
        '#review-progress-text',
        '#voice-record',
        '#prepare-form',
        '#pdf-status',
        '#form-status',
        '#chain-status',
        '#coverage-badge',
        '#method-label',
        '#coverage-list .basis',
        '#coverage-list .coverage-link',
        '#frames .frame-placeholder',
        '#hour-grid .frame-placeholder',
        '#night-list .empty-state',
        '#events .empty-state',
        '#stat-verdicts .pill',
        '#stat-reasons .pill',
        '#events .event-meta span:first-child',
        '#events .event-bottom span',
        '#events .look-chip',
        '#events .link-chip',
        '#night-list .pill',
        '#night-list .confidence-chip',
        '#night-list .severity-chip',
        '#night-list .night-open',
        '#night-list .night-bottom > span',
        '#night-list .night-time span',
        '#night-list .night-time small',
        '#night-list .night-thumb span',
        '#night-list .night-candidates summary',
        '#night-list .night-candidates a > span',
        '#night-list .night-candidates .reason',
        '#night-list .night-candidates a small',
        '#scan-status dt',
        '#scan-status dd',
        '#static-list .empty',
        '#static-list .static-item p',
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
            setText(el, translated);
          } else if (el.dataset.zhTranslated && currentText !== el.dataset.zhTranslated) {
            delete el.dataset.enOriginal;
            delete el.dataset.zhTranslated;
          }
        } else if (el.dataset.enOriginal) {
          if (currentText === el.dataset.zhTranslated) {
            setText(el, el.dataset.enOriginal);
          }
          delete el.dataset.enOriginal;
          delete el.dataset.zhTranslated;
        }
      });

      // Translate overnight row aria-labels while preserving camera names
      document.querySelectorAll('#night-list .night-row').forEach((row) => {
        const curLabel = row.getAttribute('aria-label') || '';
        if (currentLang === 'zh-TW') {
          const translated = translateNightRowAriaLabel(curLabel);
          if (translated && translated !== curLabel) {
            row.dataset.enAriaLabel = curLabel;
            row.dataset.zhAriaLabel = translated;
            setAttr(row, 'aria-label', translated);
          }
        } else if (row.dataset.enAriaLabel) {
          if (curLabel === row.dataset.zhAriaLabel) {
            setAttr(row, 'aria-label', row.dataset.enAriaLabel);
          }
          delete row.dataset.enAriaLabel;
          delete row.dataset.zhAriaLabel;
        }
      });

      // Dynamic select options: #filter-camera, #night, #search-profile, #sample
      const camSel = byId('filter-camera');
      if (camSel && camSel.options.length && camSel.options[0].value === '') {
        setText(camSel.options[0], currentLang === 'zh-TW' ? '所有攝影機' : 'All cameras');
      }

      const localizeDynamicOptions = (sel) => {
        if (!sel) return;
        for (const opt of sel.options) {
          const txt = opt.textContent;
          if (currentLang === 'zh-TW') {
            const translated = translateDynamicText(txt);
            if (translated && translated !== txt) {
              opt.dataset.enOriginal = txt;
              opt.dataset.zhTranslated = translated;
              setText(opt, translated);
            }
          } else if (opt.dataset.enOriginal) {
            if (txt === opt.dataset.zhTranslated) {
              setText(opt, opt.dataset.enOriginal);
            }
            delete opt.dataset.enOriginal;
            delete opt.dataset.zhTranslated;
          }
        }
      };

      localizeDynamicOptions(byId('night'));
      localizeDynamicOptions(byId('search-profile'));
      const sampleSel = byId('sample');
      if (sampleSel && sampleSel.options.length && sampleSel.options[0].value === '') {
        const opt = sampleSel.options[0];
        const txt = opt.textContent;
        if (currentLang === 'zh-TW') {
          const translated = translateDynamicText(txt);
          if (translated && translated !== txt) {
            opt.dataset.enOriginal = txt;
            opt.dataset.zhTranslated = translated;
            setText(opt, translated);
          }
        } else if (opt.dataset.enOriginal) {
          if (txt === opt.dataset.zhTranslated) setText(opt, opt.dataset.enOriginal);
          delete opt.dataset.enOriginal;
          delete opt.dataset.zhTranslated;
        }
      }
    } finally {
      translatingDom = false;
    }
  }

  function applyLanguage(lang) {
    withObserverPaused(() => {
      currentLang = lang === 'zh-TW' ? 'zh-TW' : 'en';
      try {
        localStorage.setItem('tracebrief.uiLang', currentLang);
      } catch {}
      const nextDocLang = currentLang === 'zh-TW' ? 'zh-Hant-TW' : 'en';
      if (document.documentElement.lang !== nextDocLang) {
        document.documentElement.lang = nextDocLang;
      }

      document.querySelectorAll('.ui-lang-btn').forEach((btn) => {
        setAttr(btn, 'aria-pressed', btn.dataset.uiLang === currentLang);
      });

      document.querySelectorAll('[data-i18n]').forEach((el) => {
        const key = el.dataset.i18n;
        if (currentLang === 'zh-TW' && ZH_TW[key]) {
          setText(el, ZH_TW[key]);
        } else if (el.dataset.i18nEn !== undefined) {
          setText(el, el.dataset.i18nEn);
        }
      });

      for (const [id, map] of Object.entries(SELECT_OPTION_ZH)) {
        const sel = byId(id);
        if (!sel) continue;
        const orig = originalSelectOptions.get(id) || {};
        for (const opt of sel.options) {
          if (currentLang === 'zh-TW' && map[opt.value] !== undefined) {
            setText(opt, map[opt.value]);
          } else if (orig[opt.value] !== undefined) {
            setText(opt, orig[opt.value]);
          }
        }
      }

      for (const [id, zh] of Object.entries(PLACEHOLDER_ZH)) {
        const el = byId(id);
        const target = currentLang === 'zh-TW' ? zh : originalPlaceholders.get(id) || '';
        if (el && el.placeholder !== target) el.placeholder = target;
      }

      renderDismissChips();
      renderDismissPopover();
      compactConfidenceChips();
      applyDynamicLocalization();
      drawVideoBoxes();
    });
  }

  // =========================================================================
  // 2. Theme Toggle & Search Profile Info Drawer
  // =========================================================================
  function applyTheme(theme) {
    const mode = theme === 'dark' ? 'dark' : 'light';
    setDataset(document.documentElement, 'theme', mode);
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
        setHidden(drawer, !open);
        setAttr(toggle, 'aria-expanded', open);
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
    setText(tc, fmtPrecise(cur));

    if (playhead) {
      if (dur > 0 && video.src) {
        toggleClass(playhead, 'active', true);
        const leftVal = `${Math.max(0, Math.min(100, (cur / dur) * 100))}%`;
        if (playhead.style.left !== leftVal) playhead.style.left = leftVal;
      } else {
        toggleClass(playhead, 'active', false);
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
      frameBtns.forEach((btn) => toggleClass(btn, 'active-frame', btn === best && bestDist <= 2.5));
    }

    const playBtn = byId('v-play');
    if (playBtn) {
      const wantState = video.paused ? 'play' : 'pause';
      if (playBtn.dataset.iconState !== wantState) {
        playBtn.dataset.iconState = wantState;
        playBtn.innerHTML = video.paused ? PLAY_SVG : PAUSE_SVG;
      }
    }
  }

  function stepVideo(delta) {
    const video = byId('video');
    if (!video || !video.src) return;
    video.pause();
    const dur = Number.isFinite(video.duration) ? video.duration : Infinity;
    video.currentTime = Math.max(0, Math.min(dur, (video.currentTime || 0) + delta));
    updateTransport();
    drawVideoBoxes();
  }

  function replayCandidate() {
    const video = byId('video');
    if (!video || !video.src) return;
    const firstFrame = document.querySelector('#frames button.frame');
    if (firstFrame) firstFrame.click();
    video.play().catch(() => {});
  }

  // =========================================================================
  // 3b. Sampled-Frame Bounding-Box Overlay on Video Canvas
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
    let bestDist = 0.05;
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

    // Corner badge naming the sampled frame time (avoid overlapping #source-badge)
    const frameTime = fmtPrecise(bestFrame.time_s);
    const badgeText =
      currentLang === 'zh-TW'
        ? `偵測框 · 取樣畫面 ${frameTime}`
        : `Detector boxes · frame ${frameTime}`;
    ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, sans-serif';
    const bPadX = 8;
    const bW = ctx.measureText(badgeText).width + bPadX * 2;
    const bH = 22;
    const bX = Math.max(10, cw - bW - 10);
    let bY = 10;
    const sourceBadge = byId('source-badge');
    if (sourceBadge && !sourceBadge.hidden) {
      const sbRight = sourceBadge.offsetLeft + sourceBadge.offsetWidth;
      const sbBottom = sourceBadge.offsetTop + sourceBadge.offsetHeight;
      if (bX < sbRight + 8 && bY < sbBottom + 4) {
        bY = sbBottom + 6;
      }
    }
    ctx.fillStyle = 'rgba(11, 17, 23, 0.84)';
    ctx.fillRect(bX, bY, bW, bH);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.36)';
    ctx.lineWidth = 1;
    ctx.strokeRect(bX + 0.5, bY + 0.5, bW - 1, bH - 1);
    ctx.fillStyle = '#f1f5f9';
    ctx.fillText(badgeText, bX + bPadX, bY + 15);
  }

  function toggleBoxes() {
    showBoxes = !showBoxes;
    const btn = byId('v-boxes');
    if (btn) {
      toggleClass(btn, 'active', showBoxes);
      setAttr(btn, 'aria-pressed', showBoxes);
    }
    drawVideoBoxes();
  }

  function initTransport() {
    const video = byId('video');
    if (!video) return;
    for (const ev of ['timeupdate', 'loadedmetadata', 'play', 'pause', 'seeked']) {
      video.addEventListener(ev, () => {
        withObserverPaused(() => {
          updateTransport();
          drawVideoBoxes();
        });
      });
    }
    window.addEventListener('resize', () => {
      drawVideoBoxes();
      autoSizeBriefTitle();
    });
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
        document.querySelectorAll('.speed-btn').forEach((b) => toggleClass(b, 'active', b === btn));
      });
    });
  }

  // =========================================================================
  // 4. Brief Panel Tabs, Auto-Sizing Title, Quick Dismiss & Confirmed Toast
  // =========================================================================
  let toastTimer = null;
  let pendingAction = null;

  function showToast(message) {
    const toast = byId('action-toast');
    const text = byId('action-toast-text');
    const nextBtn = byId('action-toast-next');
    if (!toast || !text) return;
    setText(text, message);
    const hasNext = Boolean(byId('next-unreviewed') && !byId('next-unreviewed').hidden);
    if (nextBtn) setHidden(nextBtn, !hasNext);
    setHidden(toast, false);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      setHidden(toast, true);
    }, 3600);
  }

  function checkPendingActionToast() {
    if (!pendingAction || !pendingAction.armed) return;
    const appState = typeof state !== 'undefined' ? state : null;
    if (appState?.saving) return;
    if (appState?.event?.id && pendingAction.eventId && appState.event.id !== pendingAction.eventId) {
      pendingAction = null;
      return;
    }
    const statusEl = byId('save-status');
    const currentStatusText = (statusEl?.textContent || '').trim();
    const raw =
      statusEl?.dataset.enOriginal && currentStatusText === statusEl.dataset.zhTranslated
        ? statusEl.dataset.enOriginal.trim()
        : currentStatusText;
    const kind = pendingAction.type;

    if (kind === 'reviewed') {
      if (
        /^(Saved and marked reviewed\.|Marked reviewed\.)/.test(raw) ||
        (/^Saved\. You edited/.test(raw) && appState?.event?.status === 'reviewed')
      ) {
        pendingAction = null;
        showToast(currentLang === 'zh-TW' ? '已標記為「已審查」' : 'Marked reviewed');
        return;
      }
      if (
        /^(Could not save:|Link each unsupported sentence|Stop the voice recording first)/.test(raw)
      ) {
        pendingAction = null;
      }
    } else if (kind === 'dismissed') {
      if (
        /^Candidate dismissed\./.test(raw) ||
        (/^Saved\. You edited/.test(raw) && appState?.event?.status === 'dismissed')
      ) {
        pendingAction = null;
        showToast(currentLang === 'zh-TW' ? '已駁回此候選事件' : 'Candidate dismissed');
        return;
      }
      if (
        /^(Could not save:|Choose a dismiss reason|Add a reviewer note|Stop the voice recording first)/.test(
          raw,
        )
      ) {
        pendingAction = null;
      }
    }
  }

  function armPendingAction(type) {
    const appState = typeof state !== 'undefined' ? state : null;
    if (!appState?.event) return;
    const action = { type, eventId: appState.event.id, armed: Boolean(appState.saving) };
    pendingAction = action;
    if (action.armed) return;
    setTimeout(() => {
      if (pendingAction !== action) return;
      if (appState.saving) {
        action.armed = true;
      } else {
        // Validation or lock stopped save() synchronously — never show a toast.
        pendingAction = null;
      }
    }, 0);
  }

  let lastTitleVal = null;
  let lastTitleWidth = 0;
  function autoSizeBriefTitle() {
    const el = byId('brief-title');
    if (!el || el.tagName !== 'TEXTAREA') return;
    const w = el.clientWidth;
    if (!w) return;
    if (el.value === lastTitleVal && w === lastTitleWidth) return;
    lastTitleVal = el.value;
    lastTitleWidth = w;
    el.style.height = 'auto';
    el.style.height = `${Math.max(32, el.scrollHeight)}px`;
  }

  function activateBriefTab(name) {
    document.querySelectorAll('.brief-tab').forEach((tab) => {
      const on = tab.dataset.briefTab === name;
      toggleClass(tab, 'active', on);
      setAttr(tab, 'aria-selected', on);
    });
    document.querySelectorAll('.brief-pane').forEach((pane) => {
      toggleClass(pane, 'active', pane.dataset.briefPane === name);
    });
  }

  function initBriefTabs() {
    document.querySelectorAll('.brief-tab').forEach((tab) => {
      tab.addEventListener('click', () => activateBriefTab(tab.dataset.briefTab));
    });

    const titleEl = byId('brief-title');
    if (titleEl && titleEl.tagName === 'TEXTAREA') {
      titleEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          titleEl.blur();
        }
      });
      titleEl.addEventListener('input', () => {
        if (/[\r\n]/.test(titleEl.value)) {
          titleEl.value = titleEl.value.replace(/[\r\n]+/g, ' ');
        }
        autoSizeBriefTitle();
      });
    }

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
          setHidden(pop, !pop.hidden);
          return;
        }
        if (reason === 'other' && !notes) {
          if (pop) setHidden(pop, true);
          activateBriefTab('notes');
          const card = byId('dismiss-section');
          if (card) {
            card.classList.add('highlight');
            card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            setTimeout(() => card.classList.remove('highlight'), 2200);
          }
        } else {
          if (pop) setHidden(pop, true);
        }
      },
      true,
    );

    byId('dismiss')?.addEventListener('click', () => {
      armPendingAction('dismissed');
    });

    byId('close-dismiss-popover')?.addEventListener('click', () => {
      if (byId('dismiss-popover')) setHidden(byId('dismiss-popover'), true);
    });

    document.addEventListener('click', (e) => {
      const pop = byId('dismiss-popover');
      if (!pop || pop.hidden) return;
      if (!pop.contains(e.target) && e.target !== byId('dismiss')) setHidden(pop, true);
    });

    byId('approve')?.addEventListener('click', () => {
      armPendingAction('reviewed');
    });

    byId('action-toast-next')?.addEventListener('click', () => {
      byId('next-unreviewed')?.click();
      setHidden(byId('action-toast'), true);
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
        if (pop) setHidden(pop, true);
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
      toggleClass(chip, 'active', chip.dataset.reason === val);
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
    setText(byId('lightbox-time'), timeText || '—');
    setText(
      byId('lightbox-title'),
      title || (currentLang === 'zh-TW' ? '證據影格放大檢視' : 'Evidence frame'),
    );
    setText(byId('lightbox-caption'), caption || '');
    setHidden(byId('lightbox-caption'), !caption);
    lightboxSeekTarget = onSeek || null;
    setHidden(byId('lightbox-seek'), !onSeek);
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
        timeText: byId('look-verdict')?.textContent || 'Visual check',
        title: currentLang === 'zh-TW' ? '視覺檢查裁切畫面' : 'Visual check crop',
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
      const labelSpan = frameBtn.querySelector('span:not(.frame-zoom-trigger)');
      if (labelSpan && labelSpan.textContent.startsWith('↗ ')) {
        setText(labelSpan, labelSpan.textContent.replace(/^↗\s*/, ''));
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
      if (chip.dataset.rawConf !== raw) chip.dataset.rawConf = raw;
      const m = /([0-9.]+|—)$/.exec(raw);
      if (m) {
        setText(chip, currentLang === 'zh-TW' ? `信心 ${m[1]}` : `Conf ${m[1]}`);
      }
    });
  }

  function enhanceCandidateCards() {
    const cards = Array.from(document.querySelectorAll('#events .event-card'));
    const unreviewedCards = [];
    let resolved = 0;
    for (const card of cards) {
      const bottomText = card.querySelector('.event-bottom')?.textContent || '';
      const isReviewed = /Reviewed|已審查/.test(bottomText);
      const isDismissed = /Dismissed|已駁回/.test(bottomText);
      const st = isDismissed ? 'dismissed' : isReviewed ? 'reviewed' : 'draft';
      setDataset(card, 'status', st);
      if (st === 'draft') unreviewedCards.push(card);
      else resolved += 1;
    }

    // Update Triage Progress Bar & Semantic Status Dot
    const barWrap = byId('triage-bar-wrap');
    const barFill = byId('triage-bar-fill');
    const ratio = byId('triage-ratio');
    const dot = byId('queue-dot');
    if (cards.length > 0) {
      setHidden(barWrap, false);
      const pct = `${Math.round((resolved / cards.length) * 100)}%`;
      if (barFill && barFill.style.width !== pct) barFill.style.width = pct;
      if (ratio) {
        setHidden(ratio, false);
        setText(ratio, `${resolved}/${cards.length}`);
      }
      setDataset(dot, 'state', resolved === cards.length ? 'ok' : 'pending');
    } else {
      setHidden(barWrap, true);
      setHidden(ratio, true);
      setDataset(dot, 'state', 'idle');
    }

    const nextBtn = byId('next-unreviewed');
    if (nextBtn) {
      const hasOtherUnreviewed = unreviewedCards.some((c) => !c.classList.contains('selected'));
      setHidden(nextBtn, !hasOtherUnreviewed);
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
      toggleClass(pill, 'active-filter', filter.value === key);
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
    setText(obsBadge, String(obsCount));

    const hasNotes = Boolean(
      byId('supervisor-note')?.value?.trim() ||
        byId('review-notes')?.value?.trim() ||
        byId('dismiss-reason')?.value,
    );
    setHidden(byId('tab-notes-dot'), !hasNotes);

    const briefForm = byId('brief-form');
    const lookBox = byId('look-box');
    if (briefForm && lookBox && briefForm.hidden) {
      setHidden(lookBox, true);
    }

    const back = byId('back-overnight');
    if (back) {
      const fromOvernight =
        new URLSearchParams(location.search).has('review') ||
        /Overnight|昨夜排程/.test(byId('recording-type')?.textContent || '');
      setHidden(back, !fromOvernight);
    }

    autoSizeBriefTitle();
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
    withObserverPaused(() => {
      checkPendingActionToast();
      enhanceFrames();
      enhanceCandidateCards();
      enhanceVerdictPills();
      enhanceHeatmapClicks();
      syncBriefIndicators();
      updateTransport();
      drawVideoBoxes();
      if (currentLang === 'zh-TW') applyDynamicLocalization();
    });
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
    bodyObserver = new MutationObserver(() => {
      if (translatingDom || scheduled) return;
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        runAllEnhancements();
      });
    });
    bodyObserver.observe(document.body, OBSERVER_OPTS);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();

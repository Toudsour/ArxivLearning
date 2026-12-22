/* ==========================================================================
   《从 GPT-2 到前沿 LLM》 · 共享导航、目录、进度与工具库
   零外部依赖 · 100% file:// 离线可用
   ========================================================================== */
(() => {
  const PARTS = [
    [1, '从零搭起一台 GPT-2'],
    [2, '现代 Transformer 架构升级'],
    [3, 'Scaling Laws 与预训练方法'],
    [4, 'MoE 与超大规模训练系统'],
    [5, '突破长序列：线性、稀疏与混合 Attention'],
    [6, 'Post-Training 与偏好对齐'],
    [7, '深度推理、RLVR 与现代蒸馏'],
    [8, '多模态、Tool Use 与 Agent'],
    [9, '推理加速与部署优化'],
    [10, '2026 前沿架构与科学评测'],
  ];

  // [num, partNum, shortTitle]
  const CHAPTERS = [
    [1, 1, '自回归语言模型与 Cross-Entropy'],
    [2, 1, 'Tokenizer 与 Embedding'],
    [3, 1, 'Self-Attention 与 Multi-Head'],
    [4, 1, '组装 Transformer Block'],
    [5, 1, '反向传播、AdamW 与 LR 调度'],
    [6, 1, 'Sampling 策略与 KV Cache'],
    [7, 2, 'RMSNorm、SwiGLU 与 QK-Norm'],
    [8, 2, '旋转位置编码 RoPE'],
    [9, 2, '拉长 Context Window'],
    [10, 2, 'MQA、GQA 与 MLA'],
    [11, 2, 'FlashAttention'],
    [12, 3, 'Scaling Laws'],
    [13, 3, '预训练数据工程'],
    [14, 3, '预训练配方与 Mid-training'],
    [15, 3, '训练稳定性与 μP'],
    [16, 3, '矩阵级优化器 Muon'],
    [17, 4, 'MoE 架构演进'],
    [18, 4, 'MoE 负载均衡'],
    [19, 4, '分布式并行训练'],
    [20, 4, 'DualPipe 与流水线调度'],
    [21, 4, 'FP8 混合精度训练'],
    [22, 5, 'Sliding Window 与 Attention Sink'],
    [23, 5, 'SSM 与 Linear Attention'],
    [24, 5, 'Gated DeltaNet 与 KDA'],
    [25, 5, 'Sparse Attention'],
    [26, 5, 'CSA、HCA 与跨层复用'],
    [27, 6, '指令微调 SFT'],
    [28, 6, 'LoRA 与 QLoRA'],
    [29, 6, 'RLHF、Reward Model 与 PPO'],
    [30, 6, 'DPO 与在线偏好优化'],
    [31, 7, 'CoT 与 Test-Time Compute'],
    [32, 7, 'RLVR 与 GRPO (DeepSeek-R1)'],
    [33, 7, 'DAPO、CISPO 与 GSPO'],
    [34, 7, '异步 RL 与混合思考'],
    [35, 7, '现代蒸馏与 OPD / MOPD'],
    [36, 8, '视觉与 Native Multimodal'],
    [37, 8, '全模态 Omni 与端侧模型'],
    [38, 8, 'RAG 与 Tool Use'],
    [39, 8, 'Agentic RL 与多智能体'],
    [40, 9, '推理引擎与缓存调度'],
    [41, 9, '推理量化实战'],
    [42, 9, 'Speculative Decoding 与 MTP'],
    [43, 10, 'mHC、AttnRes 与深度通路'],
    [44, 10, 'Engram 与 Conditional Memory'],
    [45, 10, '2026 前沿架构全景拆解'],
    [46, 10, '科学评测与技术报告拆读'],
  ];

  const pad = n => String(n).padStart(2, '0');
  const chFile = n => `chapter-${pad(n)}.html`;
  const partFile = p => `part-${pad(p)}.html`;
  const FLOW = [
    { type: 'preface', num: 0, href: 'preface.html', label: '全书导读 · 一次回答背后的模型与系统' },
  ];
  PARTS.forEach(([pn, pt]) => {
    FLOW.push({ type: 'part', num: pn, href: partFile(pn), label: `第 ${pad(pn)} 篇导读 · ${pt}` });
    CHAPTERS.filter(c => c[1] === pn).forEach(([cn, , ct]) => {
      FLOW.push({ type: 'chapter', num: cn, part: pn, href: chFile(cn), label: `${pad(cn)}　${ct}` });
    });
  });
  const STORAGE_READ = 'llm_book_read_v1';
  const STORAGE_LAST = 'llm_book_last_v1';
  const STORAGE_FONT = 'llm_book_font_v1';

  const getReadSet = () => {
    try { return new Set(JSON.parse(localStorage.getItem(STORAGE_READ) || '[]')); }
    catch { return new Set(); }
  };
  const saveReadSet = s => {
    try { localStorage.setItem(STORAGE_READ, JSON.stringify([...s].sort((a, b) => a - b))); }
    catch {}
  };

  window.BookUI = {
    PARTS,
    CHAPTERS,
    pad,
    chFile,
    partFile,
    FLOW,
    getReadSet,
    getLastChapter: () => {
      try { return Number(localStorage.getItem(STORAGE_LAST) || '0') || 0; } catch { return 0; }
    },
    getLastStop: () => {
      try {
        const v = String(localStorage.getItem(STORAGE_LAST) || '');
        if (v === 'preface') return { type: 'preface', num: 0 };
        if (/^p\d+$/.test(v)) {
          const pn = Number(v.slice(1));
          return pn >= 1 && pn <= PARTS.length ? { type: 'part', num: pn } : null;
        }
        const n = Number(v);
        return n >= 1 && n <= CHAPTERS.length ? { type: 'chapter', num: n } : null;
      } catch { return null; }
    },
    clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
    softmax: arr => {
      const m = Math.max(...arr);
      const ex = arr.map(x => Math.exp(x - m));
      const s = ex.reduce((a, b) => a + b, 0);
      return ex.map(x => x / s);
    },
    fmtBytes: b => {
      if (b >= 2 ** 40) return (b / 2 ** 40).toFixed(2) + ' TiB';
      if (b >= 2 ** 30) return (b / 2 ** 30).toFixed(2) + ' GiB';
      if (b >= 2 ** 20) return (b / 2 ** 20).toFixed(1) + ' MiB';
      if (b >= 2 ** 10) return (b / 2 ** 10).toFixed(1) + ' KiB';
      return b.toFixed(0) + ' B';
    },
    esc: s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
  };

  function applyFont(px) {
    const v = Math.max(14, Math.min(20, px));
    document.documentElement.style.setProperty('--font-size', v + 'px');
    try { localStorage.setItem(STORAGE_FONT, String(v)); } catch {}
    return v;
  }

  let fontSize = 16;
  try {
    const saved = Number(localStorage.getItem(STORAGE_FONT));
    if (saved >= 14 && saved <= 20) fontSize = applyFont(saved);
  } catch {}

  document.addEventListener('DOMContentLoaded', () => {
    const curNum = Number(document.body.dataset.chapter || '0');
    const curPart = Number(document.body.dataset.part || '0');
    const isPreface = document.body.dataset.preface === '1';
    if (!curNum && !curPart && !isPreface) return; // index.html or custom page
    const isPart = !curNum && !isPreface && curPart > 0;
    const isEssay = isPreface || isPart;

    try { localStorage.setItem(STORAGE_LAST, isPreface ? 'preface' : (isPart ? `p${curPart}` : String(curNum))); } catch {}

    const chMeta = isEssay ? null : (CHAPTERS.find(c => c[0] === curNum) || [curNum, 1, '']);
    const partMeta = isPreface ? null : (PARTS.find(p => p[0] === (isPart ? curPart : chMeta[1])) || [1, '']);
    const flowIdx = FLOW.findIndex(x => isPreface ? x.type === 'preface' : (isPart ? (x.type === 'part' && x.num === curPart) : (x.type === 'chapter' && x.num === curNum)));
    const prevStop = flowIdx > 0 ? FLOW[flowIdx - 1] : null;
    const nextStop = flowIdx >= 0 && flowIdx < FLOW.length - 1 ? FLOW[flowIdx + 1] : null;
    const readSet = getReadSet();

    // Progress bar
    const prog = document.createElement('div');
    prog.id = 'read-progress';
    document.body.prepend(prog);

    // Topbar
    const crumbText = isPreface
      ? '全书导读'
      : (isPart ? `第 ${pad(partMeta[0])} 篇导读 · ${partMeta[1]}` : `第 ${pad(partMeta[0])} 篇 · 第 ${pad(curNum)} 章 ${chMeta[2]}`);
    const rightAction = isEssay
      ? `<span class="tb-pill">${isPreface ? '全书导读' : '篇导读'}</span>`
      : `<button type="button" class="tb-btn${readSet.has(curNum) ? ' is-done' : ''}" id="mark-read">${readSet.has(curNum) ? '✓ 已读' : '标记已读'}</button>`;
    const topbar = document.createElement('header');
    topbar.className = 'book-topbar';
    topbar.innerHTML = `
      <div class="tb-left">
        <button type="button" class="tb-btn" id="menu-toggle" aria-label="打开目录">☰ 目录</button>
        <a class="tb-brand" href="index.html">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M12 5.5C9.5 3.6 5.5 3.2 2.5 4.2v14.6c3-1 7-.6 9.5 1.3 2.5-1.9 6.5-2.3 9.5-1.3V4.2c-3-1-7-.6-9.5 1.3zm0 0v14.6"/></svg>
          <span>从 GPT-2 到前沿 LLM</span>
        </a>
        <span class="tb-sep">/</span>
        <span class="tb-crumb">${window.BookUI.esc(crumbText)}</span>
      </div>
      <div class="tb-right">
        <a class="tb-link" href="outline.html">大纲</a>
        <button type="button" class="tb-btn" id="font-dec" aria-label="缩小字号">A−</button>
        <button type="button" class="tb-btn" id="font-inc" aria-label="放大字号">A+</button>
        ${rightAction}
      </div>`;
    prog.after(topbar);

    // Wrap existing <article> into .book-shell with sidebar
    const article = document.querySelector('article.chapter-article');
    if (article) {
      if (!isEssay) {
        const backToMap = `<a href="${partFile(chMeta[1])}#overview">回看第 ${pad(chMeta[1])} 篇全图</a>`;
        article.querySelector('.meta-strip')?.insertAdjacentHTML('beforeend', `<span>${backToMap}</span>`);
        if (nextStop?.type === 'part' || !nextStop) {
          article.querySelector('.summary-box')?.insertAdjacentHTML('beforeend', `<div>${backToMap}</div>`);
        }
      }
      const shell = document.createElement('div');
      shell.className = 'book-shell';

      const sidebar = document.createElement('aside');
      sidebar.className = 'book-sidebar';
      sidebar.id = 'book-sidebar';
      sidebar.setAttribute('aria-label', '章节与全书目录');

      const headings = [...article.querySelectorAll('h2[id], h3[id]')];
      const pageTocHtml = headings.length
        ? headings.map(h => `<a href="#${h.id}" class="${h.tagName === 'H3' ? 'is-h3' : ''}">${window.BookUI.esc(h.textContent.trim())}</a>`).join('')
        : '<p style="color:var(--muted);padding:0.4rem">本章暂无子目录</p>';

      const prefaceRow = `<a href="preface.html" class="ft-preface${isPreface ? ' is-current' : ''}">` +
        `<span class="ft-num">序</span><span>全书导读：模型与系统</span></a>`;
      const fullTocHtml = prefaceRow + PARTS.map(([pn, pt]) => {
        const introRow = `<a href="${partFile(pn)}" class="ft-intro${isPart && pn === curPart ? ' is-current' : ''}">` +
          `<span class="ft-num">导</span><span>本篇导读</span></a>`;
        const rows = CHAPTERS.filter(c => c[1] === pn).map(([cn, , ct]) =>
          `<a href="${chFile(cn)}" class="${!isEssay && cn === curNum ? 'is-current' : ''}" data-cn="${cn}">` +
          `<span class="ft-num">${pad(cn)}</span><span>${window.BookUI.esc(ct)}</span>` +
          `<span class="ft-chk">${readSet.has(cn) ? '✓' : ''}</span></a>`
        ).join('');
        return `<div class="ft-part">第 ${pad(pn)} 篇 · ${window.BookUI.esc(pt)}</div>${introRow}${rows}`;
      }).join('');

      sidebar.innerHTML = `
        <div class="sb-tabs">
          <button type="button" class="sb-tab is-active" data-tab="page">本页目录</button>
          <button type="button" class="sb-tab" data-tab="full">全书目录</button>
        </div>
        <nav class="page-toc" id="sb-page">${pageTocHtml}</nav>
        <nav class="full-toc" id="sb-full" hidden>${fullTocHtml}</nav>
        <div class="sb-progress">
          <div id="sb-prog-text">已读 ${readSet.size} / ${CHAPTERS.length} 章</div>
          <div class="sb-bar"><i id="sb-prog-bar" style="width:${(readSet.size / CHAPTERS.length * 100).toFixed(1)}%"></i></div>
        </div>`;

      const main = document.createElement('main');
      main.className = 'book-main';
      article.parentNode.insertBefore(shell, article);
      main.appendChild(article);

      // Append prev/next nav if not manually present
      if (!article.querySelector('.ch-nav')) {
        const nav = document.createElement('nav');
        nav.className = 'ch-nav';
        nav.setAttribute('aria-label', '章节翻页');
        const prevTag = prevStop ? (prevStop.type === 'preface' ? '← 全书导读' : (prevStop.type === 'part' ? '← 本篇导读' : '← 上一章')) : '';
        const nextTag = nextStop ? (nextStop.type === 'part' ? (isPreface ? '进入第一篇 →' : '下一篇导读 →') : (isPart ? '开始阅读正文 →' : '下一章 →')) : '';
        nav.innerHTML = `
          ${prevStop ? `<a href="${prevStop.href}"><small>${prevTag}</small><strong>${window.BookUI.esc(prevStop.label)}</strong></a>` : '<span></span>'}
          <a class="nav-mid" href="index.html">返回目录</a>
          ${nextStop ? `<a class="nav-next" href="${nextStop.href}"><small>${nextTag}</small><strong>${window.BookUI.esc(nextStop.label)}</strong></a>` : '<span></span>'}`;
        article.appendChild(nav);
      }

      shell.append(sidebar, main);

      // Sidebar tab switching
      const tabs = [...sidebar.querySelectorAll('.sb-tab')];
      tabs.forEach(t => t.addEventListener('click', () => {
        const isPage = t.dataset.tab === 'page';
        tabs.forEach(x => x.classList.toggle('is-active', x === t));
        sidebar.querySelector('#sb-page').hidden = !isPage;
        sidebar.querySelector('#sb-full').hidden = isPage;
        if (!isPage) {
          const curLink = sidebar.querySelector('.full-toc a.is-current');
          if (curLink) curLink.scrollIntoView({ block: 'center' });
        }
      }));

      // Mobile drawer
      const backdrop = document.createElement('div');
      backdrop.className = 'drawer-backdrop';
      backdrop.hidden = true;
      document.body.appendChild(backdrop);
      const closeDrawer = () => { sidebar.classList.remove('is-open'); backdrop.hidden = true; };
      topbar.querySelector('#menu-toggle').onclick = () => {
        const open = sidebar.classList.toggle('is-open');
        backdrop.hidden = !open;
      };
      backdrop.onclick = closeDrawer;
      sidebar.querySelectorAll('a').forEach(a => a.addEventListener('click', closeDrawer));

      // Scroll-spy for page TOC
      const tocLinks = [...sidebar.querySelectorAll('#sb-page a')];
      if (headings.length && tocLinks.length) {
        const spy = () => {
          let active = headings[0];
          for (const h of headings) {
            if (h.getBoundingClientRect().top <= 120) active = h;
          }
          tocLinks.forEach(a => {
            if (active && a.getAttribute('href') === '#' + active.id) a.setAttribute('aria-current', 'location');
            else a.removeAttribute('aria-current');
          });
        };
        window.addEventListener('scroll', spy, { passive: true });
        spy();
      }
    }

    // Font size controls
    topbar.querySelector('#font-dec').onclick = () => { fontSize = applyFont(fontSize - 1); };
    topbar.querySelector('#font-inc').onclick = () => { fontSize = applyFont(fontSize + 1); };

    // Mark read toggle
    const markBtn = topbar.querySelector('#mark-read');
    if (markBtn) markBtn.onclick = () => {
      const s = getReadSet();
      if (s.has(curNum)) s.delete(curNum);
      else s.add(curNum);
      saveReadSet(s);
      const done = s.has(curNum);
      markBtn.classList.toggle('is-done', done);
      markBtn.textContent = done ? '✓ 已读' : '标记已读';
      const chk = document.querySelector(`.full-toc a[data-cn="${curNum}"] .ft-chk`);
      if (chk) chk.textContent = done ? '✓' : '';
      const pt = document.getElementById('sb-prog-text');
      const pb = document.getElementById('sb-prog-bar');
      if (pt) pt.textContent = `已读 ${s.size} / ${CHAPTERS.length} 章`;
      if (pb) pb.style.width = (s.size / CHAPTERS.length * 100).toFixed(1) + '%';
    };

    // Reading progress bar
    const updateProg = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      prog.style.width = max > 0 ? Math.min(100, window.scrollY / max * 100).toFixed(1) + '%' : '0%';
    };
    window.addEventListener('scroll', updateProg, { passive: true });
    updateProg();

    // Code copy buttons
    document.querySelectorAll('.code-wrap').forEach(wrap => {
      const btn = wrap.querySelector('.code-copy');
      const pre = wrap.querySelector('pre');
      if (btn && pre) {
        btn.onclick = () => {
          navigator.clipboard?.writeText(pre.textContent).then(() => {
            btn.textContent = '已复制';
            setTimeout(() => (btn.textContent = '复制'), 1200);
          });
        };
      }
    });

    // Image lightbox
    document.querySelectorAll('figure.paper-fig img').forEach(img => {
      img.addEventListener('click', () => {
        const box = document.createElement('div');
        box.id = 'img-lightbox';
        const cap = img.closest('figure')?.querySelector('figcaption')?.textContent || img.alt || '';
        box.innerHTML = `<img src="${img.src}" alt="${window.BookUI.esc(img.alt || '')}"><p>${window.BookUI.esc(cap)}</p>`;
        const close = () => box.remove();
        box.onclick = close;
        document.addEventListener('keydown', function escFn(e) {
          if (e.key === 'Escape') { close(); document.removeEventListener('keydown', escFn); }
        });
        document.body.appendChild(box);
      });
    });

    // Keyboard prev/next chapter
    document.addEventListener('keydown', e => {
      if (e.target.closest('input, textarea, select, button')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'ArrowLeft' && prevStop) location.href = prevStop.href;
      if (e.key === 'ArrowRight' && nextStop) location.href = nextStop.href;
    });
  });
})();

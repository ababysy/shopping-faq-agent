(() => {
  'use strict';

  const MODES = {
    customer: {
      eyebrow: '顾客咨询',
      title: '有什么可以帮您？',
      subtitle: '常见问题秒回，复杂问题交给 Agent。',
      welcome: '您好呀～我是墨问店铺助手。发货、物流、退换、尺码、优惠都可以问我哟～',
      placeholder: '描述您的问题，例如「什么时候发货」…',
      quick: [
        { label: '发货时间', message: '什么时候发货' },
        { label: '退换货', message: '支持七天无理由吗' },
        { label: '查订单物流', message: '帮我查订单 SO2026000141 到哪了' },
        { label: '推荐商品', message: '推荐一款外套' }
      ]
    },
    merchant: {
      eyebrow: '商家工作台',
      title: '今天想先看什么？',
      subtitle: '库存、补货、客户画像，一句话查清。',
      welcome: '这里是商家工作台。可以问库存总览、补货清单、品类明细、客户画像或销售概览。',
      placeholder: '例如「哪些要补货」「看一下客户 138****0001 的画像」…',
      quick: [
        { label: '库存总览', message: '现在库存怎么样' },
        { label: '补货清单', message: '哪些要补货' },
        { label: '女装库存', message: '女装类库存明细' },
        { label: '客户画像', message: '看一下客户 138****0001 的画像' },
        { label: '销售概览', message: '最近7天销售怎么样' }
      ]
    }
  };

  const TOOL_NAMES = {
    query_order: '订单查询',
    query_logistics: '物流查询',
    search_product: '商品检索',
    get_policy: '政策检索',
    handoff: '转人工',
    inventory_overview: '库存总览',
    low_stock: '低库存',
    category_inventory: '品类库存',
    customer_profile: '客户画像',
    sales_summary: '销售概览',
    product_detail: '商品详情'
  };

  const state = {
    mode: localStorage.getItem('mowen_mode') || 'customer',
    sessions: {
      customer: localStorage.getItem('mowen_session_customer') || '',
      merchant: localStorage.getItem('mowen_session_merchant') || ''
    },
    messages: { customer: [], merchant: [] },
    traces: { customer: [], merchant: [] },
    sources: { customer: [], merchant: [] },
    busy: false,
    metricsLoaded: false
  };

  if (!MODES[state.mode]) state.mode = 'customer';

  const $ = (selector) => document.querySelector(selector);
  const messagesEl = $('#messages');
  const quickEl = $('#quick-prompts');
  const form = $('#chat-form');
  const input = $('#input');
  const sendBtn = $('#send');
  const traceEl = $('#tool-trace');
  const traceCount = $('#trace-count');
  const sourcesEl = $('#sources');
  const sourceCount = $('#source-count');
  const sideSession = $('#side-session');
  const sessionIdEl = $('#session-id');
  const sessionModeEl = $('#session-mode');
  const healthDot = $('#health-dot');
  const healthText = $('#health-text');
  const metricsEl = $('#metrics');
  const metricRefresh = $('#metric-refresh');
  const topNew = $('#top-new');
  const sideNew = $('#side-new');
  const modeButtons = Array.from(document.querySelectorAll('.mode-btn'));

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function shortId(sessionId) {
    return sessionId ? sessionId.slice(0, 8) : '新会话';
  }

  function currentList(key) {
    return state[key][state.mode];
  }

  function ensureWelcome(mode) {
    if (!state.messages[mode].length) {
      state.messages[mode].push({
        role: 'assistant',
        text: MODES[mode].welcome,
        tools: [],
        sources: [],
        streaming: false
      });
    }
  }

  function setSession(mode, sessionId) {
    state.sessions[mode] = sessionId || '';
    if (sessionId) {
      localStorage.setItem(`mowen_session_${mode}`, sessionId);
    } else {
      localStorage.removeItem(`mowen_session_${mode}`);
    }
    updateSessionUI();
  }

  function updateSessionUI() {
    const session = state.sessions[state.mode];
    sideSession.textContent = shortId(session);
    sessionIdEl.textContent = session ? shortId(session) : '—';
    sessionModeEl.textContent = state.mode === 'customer' ? '顾客端' : '商家端';
  }

  function applyMode(mode, focus = true) {
    if (!MODES[mode] || state.busy) return;
    state.mode = mode;
    localStorage.setItem('mowen_mode', mode);
    document.documentElement.dataset.mode = mode;
    document.body.dataset.mode = mode;

    modeButtons.forEach((button) => {
      const active = button.dataset.mode === mode;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
    });

    $('#eyebrow').textContent = MODES[mode].eyebrow;
    $('#title').textContent = MODES[mode].title;
    $('#subtitle').textContent = MODES[mode].subtitle;
    input.placeholder = MODES[mode].placeholder;
    metricsEl.hidden = mode !== 'merchant';

    renderQuickPrompts();
    ensureWelcome(mode);
    renderAll();
    updateSessionUI();

    if (mode === 'merchant') loadMetrics();
    if (focus) input.focus();
  }

  function renderQuickPrompts() {
    quickEl.innerHTML = '';
    MODES[state.mode].quick.forEach((item) => {
      const button = el('button', 'prompt-btn', item.label);
      button.type = 'button';
      button.disabled = state.busy;
      button.addEventListener('click', () => {
        input.value = item.message;
        autoGrow();
        input.focus();
      });
      quickEl.append(button);
    });
  }

  function sourceLabel(source) {
    if (source.type === 'customer_profile') {
      return `${source.name || '客户'} · ${source.phone_masked || ''}`.trim();
    }
    return source.category || '知识库';
  }

  function renderMessages() {
    messagesEl.innerHTML = '';
    state.messages[state.mode].forEach((message) => {
      const row = el('div', `msg ${message.role}${message.error ? ' is-error' : ''}`);
      const avatarText = message.role === 'user'
        ? (state.mode === 'customer' ? '客' : '商')
        : '墨';
      row.append(el('div', 'avatar', avatarText));

      const wrap = el('div', 'bubble-wrap');
      const bubble = el('div', 'bubble');
      if (message.streaming && !message.text) {
        const typing = el('span', 'typing');
        typing.append(el('i'), el('i'), el('i'));
        if (message.status) typing.append(el('span', 'typing-label', message.status));
        bubble.append(typing);
      } else {
        bubble.textContent = message.text || '';
      }
      wrap.append(bubble);

      if (message.tools && message.tools.length) {
        const chips = el('div', 'msg-tools');
        const seen = new Set();
        message.tools.forEach((tool) => {
          const name = TOOL_NAMES[tool.tool] || tool.tool;
          if (seen.has(name)) return;
          seen.add(name);
          chips.append(el('span', 'tool-chip', name));
        });
        wrap.append(chips);
      }

      if (message.sources && message.sources.length) {
        const chips = el('div', 'msg-sources');
        const seen = new Set();
        message.sources.slice(0, 4).forEach((source) => {
          const label = sourceLabel(source);
          if (seen.has(label)) return;
          seen.add(label);
          chips.append(el('span', 'source-chip', label));
        });
        wrap.append(chips);
      }

      row.append(wrap);
      messagesEl.append(row);
    });
    scrollToBottom();
  }

  function renderTrace() {
    traceEl.innerHTML = '';
    const traces = currentList('traces');
    traceCount.textContent = String(traces.length);
    if (!traces.length) {
      traceEl.append(el('p', 'empty', '本轮还没有工具调用。'));
      return;
    }
    traces.forEach((item) => {
      const node = el('div', `trace-item${item.ok === false ? ' is-fail' : ''}`);
      node.append(el('div', 'trace-name', TOOL_NAMES[item.tool] || item.tool || '工具'));
      const meta = [item.summary || '', item.latency_ms ? `${Math.round(item.latency_ms)}ms` : '']
        .filter(Boolean)
        .join(' · ');
      node.append(el('div', 'trace-meta', meta));
      if (item.data) {
        const details = el('details', 'trace-detail');
        details.append(el('summary', null, '查看数据'));
        details.append(toolCard(item));
        node.append(details);
      }
      traceEl.append(node);
    });
  }

  function renderSources() {
    sourcesEl.innerHTML = '';
    const sources = currentList('sources');
    sourceCount.textContent = String(sources.length);
    if (!sources.length) {
      sourcesEl.append(el('p', 'empty', '暂无引用。'));
      return;
    }
    sources.forEach((source) => {
      const item = el('div', 'source-item');
      item.append(el('div', 'source-cat', sourceLabel(source)));
      const question = source.question || source.name || '知识库条目';
      item.append(el('div', 'source-q', question));
      if (typeof source.score === 'number') {
        item.append(el('div', 'source-score', `相似度 ${source.score.toFixed(3)}`));
      }
      sourcesEl.append(item);
    });
  }

  function renderAll() {
    renderMessages();
    renderTrace();
    renderSources();
    updateSessionUI();
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function autoGrow() {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
  }

  function formatNumber(value) {
    if (value === undefined || value === null || value === '') return '—';
    if (typeof value === 'number') return value.toLocaleString('zh-CN');
    return String(value);
  }

  function formatMoney(value) {
    if (value === undefined || value === null || value === '') return '—';
    return `¥${Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 2 })}`;
  }

  function statGrid(items) {
    const grid = el('div', 'stat-grid');
    items.forEach(([label, value]) => {
      const box = el('div', 'stat');
      box.append(el('b', null, formatNumber(value)));
      box.append(el('span', null, label));
      grid.append(box);
    });
    return grid;
  }

  function dataRow(label, value) {
    const row = el('div', 'data-row');
    row.append(el('span', null, label));
    row.append(el('span', null, value));
    return row;
  }

  function toolCard(item) {
    const card = el('div', 'tool-card');
    const data = item.data;
    if (!data) {
      card.append(el('p', 'empty', item.summary || '无数据'));
      return card;
    }

    switch (item.tool) {
      case 'inventory_overview':
        card.append(statGrid([
          ['总 SKU', data.sku_count],
          ['总库存', data.total_stock],
          ['低库存', data.low_stock_records],
          ['缺货 SKU', data.out_of_stock_skus]
        ]));
        break;
      case 'low_stock':
        (data || []).slice(0, 4).forEach((row) => {
          card.append(dataRow(
            `${row.name} · ${row.warehouse}`,
            `库存 ${row.stock} / 安全 ${row.safety_stock}`
          ));
        });
        break;
      case 'category_inventory':
        (data || []).slice(0, 4).forEach((row) => {
          card.append(dataRow(`${row.name} · ${row.sku}`, `总库存 ${row.total_stock}`));
        });
        break;
      case 'customer_profile': {
        const customer = data.customer || {};
        const head = el('div', 'profile-head');
        head.append(el('strong', null, customer.name || '客户'));
        head.append(el('span', null, customer.phone_masked || ''));
        card.append(head);
        card.append(statGrid([
          ['订单', data.order_count],
          ['有效消费', formatMoney(data.total_spend)],
          ['客单价', formatMoney(data.avg_order)],
          ['会员', customer.member_level || '—']
        ]));
        if (Array.isArray(customer.tags) && customer.tags.length) {
          const tags = el('div', 'tag-list');
          customer.tags.forEach((tag) => tags.append(el('span', 'tag', tag)));
          card.append(tags);
        }
        (data.preferred_categories || []).slice(0, 3).forEach((row) => {
          card.append(dataRow(`偏好 · ${row.category}`, `${row.quantity} 件`));
        });
        break;
      }
      case 'sales_summary':
        card.append(statGrid([
          ['订单', data.order_count],
          ['GMV', formatMoney(data.gmv)],
          ['有效单', data.valid_order_count],
          ['客单价', formatMoney(data.avg_order_value)]
        ]));
        (data.top_categories || []).slice(0, 3).forEach((row) => {
          card.append(dataRow(`热销 · ${row.category}`, formatMoney(row.gmv)));
        });
        break;
      case 'query_order':
        card.append(dataRow('订单号', data.order_no));
        card.append(dataRow('状态', data.status));
        card.append(dataRow('金额', formatMoney(data.total_amount)));
        if (data.items && data.items.length) {
          card.append(dataRow('商品', data.items.map((row) => row.name).join('、')));
        }
        break;
      case 'query_logistics':
        card.append(dataRow('承运商', data.carrier));
        card.append(dataRow('单号', data.tracking_no));
        card.append(dataRow('状态', data.status));
        card.append(dataRow('预计到达', data.eta));
        break;
      case 'search_product':
        (data || []).slice(0, 4).forEach((row) => {
          card.append(dataRow(`${row.name} · ${row.sku}`, `${formatMoney(row.price)} · 库存 ${row.stock}`));
        });
        break;
      case 'get_policy':
        (data || []).slice(0, 3).forEach((row) => {
          card.append(dataRow(row.question, row.answer.slice(0, 48)));
        });
        break;
      case 'product_detail':
        card.append(dataRow('商品', `${data.name} · ${data.sku}`));
        card.append(dataRow('价格', formatMoney(data.price)));
        (data.warehouses || []).forEach((row) => {
          card.append(dataRow(row.warehouse, `库存 ${row.stock} / 安全 ${row.safety_stock}`));
        });
        break;
      default:
        card.append(el('p', 'empty', item.summary || '无数据'));
    }
    return card;
  }

  function setBusy(busy) {
    state.busy = busy;
    sendBtn.disabled = busy;
    input.disabled = busy;
    modeButtons.forEach((button) => { button.disabled = busy; });
    topNew.disabled = busy;
    sideNew.disabled = busy;
    metricRefresh.disabled = busy;
    quickEl.querySelectorAll('button').forEach((button) => { button.disabled = busy; });
    messagesEl.setAttribute('aria-busy', String(busy));
  }

  async function readSSE(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r/g, '');
      let index = buffer.indexOf('\n\n');
      while (index >= 0) {
        const frame = buffer.slice(0, index);
        buffer = buffer.slice(index + 2);
        let event = 'message';
        let data = '';
        frame.split('\n').forEach((line) => {
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) data += line.slice(5).trim();
        });
        if (data) {
          try {
            onEvent(event, JSON.parse(data));
          } catch (error) {
            // ignore malformed frame
          }
        }
        index = buffer.indexOf('\n\n');
      }
    }
  }

  function applyDone(mode, assistant, data) {
    assistant.text = data.reply || assistant.text;
    assistant.tools = Array.isArray(data.tool_calls) ? data.tool_calls : [];
    assistant.sources = Array.isArray(data.sources) ? data.sources : [];
    assistant.streaming = false;
    assistant.status = '';
    assistant.error = false;
    if (data.session_id) setSession(mode, data.session_id);
    state.traces[mode] = assistant.tools.slice();
    state.sources[mode] = assistant.sources.slice();
    renderAll();
  }

  async function streamTurn(mode, message, assistant) {
    const payload = { message };
    if (state.sessions[mode]) payload.session_id = state.sessions[mode];
    const response = await fetch(`/api/chat/${mode}/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (response.status === 429) {
      const rateErr = new Error('请求太频繁，请稍后再试。');
      rateErr.rateLimited = true;
      throw rateErr;
    }
    if (!response.ok || !response.body) throw new Error('stream unavailable');

    let streamError = null;
    await readSSE(response, (event, data) => {
      if (event === 'meta') {
        if (data.session_id) setSession(mode, data.session_id);
      } else if (event === 'status') {
        assistant.status = data.text || '';
        if (!assistant.text) renderMessages();
      } else if (event === 'tool') {
        assistant.tools = assistant.tools || [];
        assistant.tools.push({ ...data, data: null });
        state.traces[mode] = assistant.tools.slice();
        renderTrace();
        renderMessages();
      } else if (event === 'delta') {
        assistant.text += data.text || '';
        assistant.status = '';
        renderMessages();
      } else if (event === 'done') {
        applyDone(mode, assistant, data);
      } else if (event === 'error') {
        streamError = new Error(data.message || 'stream error');
      }
    });
    if (streamError) throw streamError;
    if (assistant.streaming) throw new Error('stream ended unexpectedly');
  }

  async function fallbackTurn(mode, message, assistant) {
    const payload = { message };
    if (state.sessions[mode]) payload.session_id = state.sessions[mode];
    const response = await fetch(`/api/chat/${mode}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!response.ok) throw new Error('request failed');
    const data = await response.json();
    applyDone(mode, assistant, data);
  }

  async function sendMessage(text) {
    const message = String(text || '').trim();
    if (!message || state.busy) return;
    const mode = state.mode;
    ensureWelcome(mode);
    state.messages[mode].push({ role: 'user', text: message });
    const assistant = {
      role: 'assistant',
      text: '',
      streaming: true,
      status: '正在理解您的问题…',
      tools: [],
      sources: [],
      error: false
    };
    state.messages[mode].push(assistant);
    state.traces[mode] = [];
    state.sources[mode] = [];
    input.value = '';
    autoGrow();
    renderAll();
    setBusy(true);

    try {
      await streamTurn(mode, message, assistant);
    } catch (error) {
      if (error && error.rateLimited) {
        assistant.streaming = false;
        assistant.error = true;
        assistant.status = '';
        assistant.text = error.message;
        renderAll();
      } else {
        try {
          await fallbackTurn(mode, message, assistant);
        } catch (fallbackError) {
          assistant.streaming = false;
          assistant.error = true;
          assistant.status = '';
          assistant.text = '服务暂时不可用，请稍后重试。';
          renderAll();
        }
      }
    } finally {
      setBusy(false);
      renderAll();
      input.focus();
    }
  }

  async function loadMetrics(force = false) {
    if (state.metricsLoaded && !force) return;
    try {
      const response = await fetch('/api/merchant/overview');
      if (!response.ok) throw new Error('overview failed');
      const result = await response.json();
      const data = result && result.ok ? result.data : null;
      $('#metric-sku').textContent = data ? formatNumber(data.sku_count) : '—';
      $('#metric-stock').textContent = data ? formatNumber(data.total_stock) : '—';
      $('#metric-low').textContent = data ? formatNumber(data.low_stock_records) : '—';
      $('#metric-out').textContent = data ? formatNumber(data.out_of_stock_skus) : '—';
      state.metricsLoaded = Boolean(data);
    } catch (error) {
      $('#metric-sku').textContent = '—';
      $('#metric-stock').textContent = '—';
      $('#metric-low').textContent = '—';
      $('#metric-out').textContent = '—';
    }
  }

  async function checkHealth() {
    try {
      const response = await fetch('/health');
      if (response.ok) {
        healthDot.classList.add('is-ok');
        healthDot.classList.remove('is-bad');
        healthText.textContent = '服务在线';
      } else {
        healthDot.classList.remove('is-ok');
        healthText.textContent = '服务启动中';
      }
    } catch (error) {
      healthDot.classList.add('is-bad');
      healthDot.classList.remove('is-ok');
      healthText.textContent = '服务离线';
    }
  }

  function newSession() {
    if (state.busy) return;
    const mode = state.mode;
    setSession(mode, '');
    state.messages[mode] = [];
    state.traces[mode] = [];
    state.sources[mode] = [];
    ensureWelcome(mode);
    input.value = '';
    autoGrow();
    renderAll();
    input.focus();
  }

  modeButtons.forEach((button) => {
    button.addEventListener('click', () => applyMode(button.dataset.mode));
  });
  topNew.addEventListener('click', newSession);
  sideNew.addEventListener('click', newSession);
  metricRefresh.addEventListener('click', () => loadMetrics(true));

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    sendMessage(input.value);
  });

  input.addEventListener('input', autoGrow);
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  window.addEventListener('pageshow', () => {
    renderAll();
  });

  const params = new URLSearchParams(window.location.search);
  const modeParam = params.get('mode');
  if (MODES[modeParam]) state.mode = modeParam;

  ensureWelcome('customer');
  ensureWelcome('merchant');
  applyMode(state.mode, false);
  checkHealth();

  const autoAsk = params.get('ask');
  if (autoAsk) {
    window.setTimeout(() => sendMessage(autoAsk), 500);
  }
})();

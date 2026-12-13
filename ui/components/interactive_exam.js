function node(tag, text) {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
}

function button(text, click) {
    const element = node("button", text);
    element.type = "button";
    element.addEventListener("click", click);
    return element;
}

const pendingActions = new Map();

function addHighlighter(root, key) {
    if (!globalThis.Highlight || !CSS.highlights) return;
    const stem = root.closest(".st-key-question_card")?.querySelector(".ef-stem, .ef-stem-hi, .st-key-stem_table");
    if (!stem) return;
    let phrases = [];
    try { phrases = JSON.parse(sessionStorage.getItem(key) || "[]"); } catch {}

    function paint() {
        const walker = document.createTreeWalker(stem, NodeFilter.SHOW_TEXT);
        const ranges = [];
        while (walker.nextNode()) {
            const text = walker.currentNode;
            for (const phrase of phrases) {
                const at = text.data.indexOf(phrase);
                if (at === -1) continue;
                const range = new Range();
                range.setStart(text, at);
                range.setEnd(text, at + phrase.length);
                ranges.push(range);
            }
        }
        CSS.highlights.set("examforge-stem", new Highlight(...ranges));
        try { sessionStorage.setItem(key, JSON.stringify(phrases)); } catch {}
    }
    const tools = node("div");
    tools.className = "ef-filters";
    const feedback = node("span");
    feedback.setAttribute("role", "status");
    const mark = button("Highlight selection", () => {
        const selection = getSelection();
        const phrase = selection.toString().trim();
        if (!phrase || phrase.length > 240 || !stem.contains(selection.anchorNode)
            || selection.anchorNode !== selection.focusNode) {
            feedback.textContent = "Select a short phrase in the question first.";
            return;
        }
        if (!phrases.includes(phrase)) phrases = [...phrases.slice(-19), phrase];
        paint();
        feedback.textContent = "Highlight saved for this tab.";
        selection.removeAllRanges();
    });
    mark.addEventListener("pointerdown", event => event.preventDefault());
    const clear = button("Clear highlights", () => {
        phrases = [];
        paint();
        feedback.textContent = "Highlights cleared.";
    });
    tools.append(mark, clear);
    root.append(tools, feedback);
    paint();
}

function renderChoices(root, data, send) {
    let selected = data.selected;
    const struck = new Set(data.struck);
    const choices = new Map();
    const strikes = new Map();

    function paint() {
        for (const [letter, choice] of choices) {
            choice.setAttribute("aria-pressed", String(selected === letter));
            choice.dataset.struck = String(struck.has(letter));
        }
        for (const [letter, control] of strikes) {
            control.setAttribute("aria-pressed", String(struck.has(letter)));
            const hint = (struck.has(letter) ? "Restore" : "Eliminate") + " option " + letter;
            control.title = hint;
            control.setAttribute("aria-label", hint);
            control.textContent = struck.has(letter) ? "↶" : "⊘";
        }
    }
    function sync() {
        send("choices", {selected, struck: [...struck]});
    }
    function choose(letter) {
        if (selected === letter && !struck.has(letter)) return;
        struck.delete(letter);
        selected = letter;
        paint();
        sync();
    }
    for (const {letter, text} of data.options) {
        const row = node("div");
        row.className = "ef-choice-row";
        const choice = button(undefined, () => choose(letter));
        choice.className = "ef-choice";
        choice.dataset.efPick = letter;
        choice.append(node("strong", letter), node("span", text));
        const strike = button("", () => {
            if (struck.has(letter)) struck.delete(letter);
            else struck.add(letter);
            paint();
            sync();
        });
        strike.className = "ef-strike";
        strike.setAttribute("aria-label", "Eliminate option " + letter);
        choices.set(letter, choice);
        strikes.set(letter, strike);
        row.append(choice, strike);
        root.append(row);
    }
    const skip = button("Skip · 0 marks", () => choose(data.skip));
    skip.className = "ef-skip";
    skip.dataset.efPick = data.options.length === 4 ? "E" : "SKIP";
    choices.set(data.skip, skip);
    root.append(skip);
    if (data.scratch) {
        const workspace = node("details");
        workspace.append(node("summary", "Rough work"));
        const pad = node("textarea");
        pad.rows = 4;
        pad.maxLength = 4000;
        pad.setAttribute("aria-label", "Rough work for this question");
        pad.placeholder = "Write a calculation or a quick note";
        const key = "examforge-rough-work:" + data.context.split(":").slice(0, 3).join(":");
        try { pad.value = sessionStorage.getItem(key) || ""; } catch {}
        workspace.open = root.dataset.scratchOpen === "true";
        workspace.addEventListener("toggle", () => { root.dataset.scratchOpen = String(workspace.open); });
        pad.addEventListener("input", () => {
            try { sessionStorage.setItem(key, pad.value); } catch {}
        });
        workspace.append(pad);
        root.append(workspace);
        addHighlighter(root, key.replace("rough-work", "highlights"));
    }
    paint();
}

function renderPalette(root, data, send) {
    const filters = node("div");
    filters.className = "ef-filters";
    const progress = node("progress");
    progress.max = data.questions.length;
    progress.value = data.questions.filter(q => !q.blank).length;
    progress.setAttribute("aria-label", "Answered or explicitly skipped");
    root.append(progress);
    const range = node("select");
    range.setAttribute("aria-label", "Question range");
    const grid = node("div");
    grid.className = "ef-tiles";
    grid.setAttribute("aria-label", "Question numbers");
    const empty = node("p", "No questions match this filter.");
    const status = node("span");
    status.setAttribute("role", "status");
    status.hidden = true;
    root.append(filters, range, grid, empty, status);
    let filter = root.dataset.filter || "All";
    let pending = false;
    const items = [["All", () => true], ["Unanswered", q => q.blank],
        ["Marked", q => q.marked], ["Marked and unanswered", q => q.blank && q.marked],
        ["Skipped", q => q.status === "SKIPPED"]];
    const labels = {NOT_VISITED: "unvisited", UNANSWERED: "unanswered",
        ANSWERED: "answered", ANSWERED_MARKED: "answered", MARKED: "unanswered", SKIPPED: "skipped"};
    let visible;

    function drawTiles() {
        const start = Number(range.value) * 25;
        grid.replaceChildren();
        for (const q of visible.slice(start, start + 25)) {
            const tile = button(String(q.index + 1), () => {
                if (pending || q.index === data.current) return;
                pending = true;
                status.hidden = false;
                status.textContent = "Opening question " + (q.index + 1) + "…";
                send("navigate", q.index);
            });
            tile.dataset.status = q.status;
            if (q.marked) tile.dataset.marked = "true";
            const label = labels[q.status] || "unanswered";
            tile.setAttribute("aria-label", "Question " + (q.index + 1) + ", " + label + (q.marked ? ", marked" : ""));
            if (q.index === data.current) tile.setAttribute("aria-current", "step");
            const icons = node("span", (label === "answered" ? "✓" : "") + (q.marked ? " ⚑" : ""));
            icons.className = "ef-tile-icons";
            icons.setAttribute("aria-hidden", "true");
            tile.append(icons);
            grid.append(tile);
        }
    }

    const nextBlank = data.questions.find(q => q.blank && q.index > data.current)
        || data.questions.find(q => q.blank && q.index !== data.current);
    if (nextBlank) {
        const jump = button("Next unanswered", () => {
            if (pending) return;
            pending = true;
            status.hidden = false;
            status.textContent = "Opening question " + (nextBlank.index + 1) + "…";
            send("navigate", nextBlank.index);
        });
        root.append(jump);
    }

    function drawRange(restorePage = false) {
        visible = data.questions.filter(items.find(([name]) => name === filter)[1]);
        range.replaceChildren();
        for (let start = 0; start < visible.length; start += 25) {
            const end = Math.min(start + 24, visible.length - 1);
            const option = node("option", "Questions " + (visible[start].index + 1) + "–" + (visible[end].index + 1));
            option.value = String(start / 25);
            range.append(option);
        }
        range.hidden = visible.length <= 25;
        empty.hidden = visible.length !== 0;
        const currentPage = Math.max(0, Math.floor(visible.findIndex(q => q.index === data.current) / 25));
        const restored = restorePage && root.dataset.context === data.context ? Number(root.dataset.page) : currentPage;
        range.value = String(restored >= 0 && restored < range.options.length ? restored : currentPage);
        root.dataset.page = range.value;
        for (const control of filters.children) {
            control.setAttribute("aria-pressed", String(control.textContent === filter));
        }
        drawTiles();
    }
    for (const [label] of items) filters.append(button(label, () => {
        filter = root.dataset.filter = label;
        drawRange();
    }));
    range.addEventListener("change", () => {
        root.dataset.page = range.value;
        drawTiles();
    });
    drawRange(true);
}

export default function ({parentElement, data, setTriggerValue}) {
    const root = parentElement.querySelector(".ef-browser-controls");
    // One packet in flight per question. Later taps repaint immediately and
    // only the latest selection is sent once the first receipt is acknowledged.
    const flight = root.efFlight;
    let queued;
    if (flight && flight.context === data.context) {
        if (data.receipt === flight.receipt) {
            queued = flight.queued;
        } else if (data.receipt === flight.base && performance.now() - flight.started < 8000) {
            return;
        }
    }
    delete root.efFlight;
    const pad = root.querySelector("textarea");
    const selection = pad && pad === document.activeElement && root.dataset.context === data.context
        ? [pad.selectionStart, pad.selectionEnd] : null;
    const buttons = [...root.querySelectorAll("button")];
    const focused = buttons.indexOf(document.activeElement);
    root.replaceChildren();
    const channel = data.options ? "choices" : "palette";
    const key = data.context.split(":")[0] + ":" + channel;
    const previous = pendingActions.get(key);
    if (previous && (root.dataset.context || data.context) === previous.context) {
        performance.measure("examforge:" + previous.type + ":result", {start: previous.started});
        pendingActions.delete(key);
    }
    const send = (type, value) => {
        const started = performance.now();
        const packet = {context: data.context, type, value};
        if (type === "choices") {
            if (root.efFlight && started - root.efFlight.started < 8000) {
                root.efFlight.queued = value;
                return;
            }
            packet.base = data.receipt ?? null;
            packet.receipt = crypto.getRandomValues(new Uint32Array(4)).join("-");
            const pending = root.efFlight = {...packet, started};
            setTimeout(() => {
                if (!root.isConnected || root.efFlight !== pending) return;
                const warning = node("div", "Answer not yet confirmed. ");
                warning.setAttribute("role", "status");
                warning.append(button("Retry", () => {
                    if (root.efFlight !== pending) return;
                    warning.remove();
                    // Repeat the same receipt so a delayed response is idempotent.
                    setTriggerValue("action", packet);
                }));
                root.prepend(warning);
            }, 8000);
            root.setAttribute("aria-busy", "true");
        }
        pendingActions.set(key, {started, type, context: data.context});
        requestAnimationFrame(() => requestAnimationFrame(() => {
            performance.measure("examforge:" + type + ":feedback", {start: started});
        }));
        setTriggerValue("action", packet);
    };
    root.removeAttribute("aria-busy");
    if (data.options) renderChoices(root, queued ? {...data, ...queued} : data, send);
    else renderPalette(root, data, send);
    if (queued) send("choices", queued);
    if (selection) {
        const input = root.querySelector("textarea");
        input?.focus({preventScroll: true});
        input?.setSelectionRange(...selection);
    }
    if (focused >= 0 && root.dataset.context === data.context) {
        root.querySelectorAll("button")[focused]?.focus({preventScroll: true});
    }
    root.dataset.context = data.context;
}

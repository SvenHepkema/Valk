// Reusable SQL editor: textarea + Run button + Reset button + Cmd/Ctrl+Enter
// shortcut + inline error display.
//
// Usage:
//   const ed = mountSqlEditor(containerEl, {
//     initialSql: "SELECT * FROM kernels",   // shown on mount (often the persisted query)
//     defaultSql: "SELECT * FROM kernels",   // what Reset restores to
//     onRun: async (sql) => { ... },
//   });
//   ed.setSql(newSql)
//   ed.setDefaultSql(sql)   // update what Reset restores (e.g. on tab/partition switch)
//   ed.setError(msg | null)
//   ed.setBusy(bool)
export function mountSqlEditor(container, { initialSql, defaultSql, onRun }) {
  container.innerHTML = "";
  container.className = "sql-editor";

  // If no explicit default is given, fall back to whatever was shown initially.
  let _defaultSql = defaultSql != null ? defaultSql : initialSql;

  const ta = document.createElement("textarea");
  ta.className = "sql-editor-input";
  ta.spellcheck = false;
  ta.value = initialSql;
  ta.rows = 3;
  container.appendChild(ta);

  const bar = document.createElement("div");
  bar.className = "sql-editor-bar";
  container.appendChild(bar);

  const runBtn = document.createElement("button");
  runBtn.type = "button";
  runBtn.className = "sql-editor-run";
  runBtn.textContent = "Run";
  bar.appendChild(runBtn);

  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "sql-editor-reset";
  resetBtn.textContent = "Reset";
  resetBtn.title = "Reset to the default query for this table";
  bar.appendChild(resetBtn);

  const hint = document.createElement("span");
  hint.className = "sql-editor-hint";
  hint.textContent = "Cmd/Ctrl+Enter to run";
  bar.appendChild(hint);

  const errEl = document.createElement("div");
  errEl.className = "sql-editor-error";
  errEl.style.display = "none";
  container.appendChild(errEl);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      await onRun(ta.value);
    } catch (err) {
      setError(err?.message || String(err));
    } finally {
      setBusy(false);
    }
  };

  const reset = async () => {
    ta.value = _defaultSql;
    // Run it so the result + persisted state + selection all reflect the reset,
    // matching what pressing Run after editing would do.
    await run();
  };

  runBtn.addEventListener("click", run);
  resetBtn.addEventListener("click", reset);
  ta.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      run();
    }
  });

  function setSql(sql) {
    ta.value = sql;
  }
  function setDefaultSql(sql) {
    _defaultSql = sql;
  }
  function setError(msg) {
    if (!msg) {
      errEl.style.display = "none";
      errEl.textContent = "";
    } else {
      errEl.style.display = "block";
      errEl.textContent = msg;
    }
  }
  function setBusy(busy) {
    runBtn.disabled = busy;
    resetBtn.disabled = busy;
    runBtn.textContent = busy ? "Running…" : "Run";
  }
  function getSql() {
    return ta.value;
  }

  return { setSql, setDefaultSql, setError, setBusy, getSql, run, reset };
}

(() => {
  const button = document.querySelector('#copy-citation');
  const citation = document.querySelector('#citation-text');
  const status = document.querySelector('#citation-status');
  if (!button || !citation || !status) return;

  function copyFallback(text) {
    const field = document.createElement('textarea');
    field.value = text;
    field.readOnly = true;
    field.style.cssText = 'position:fixed;left:-9999px;top:0;';
    document.body.append(field);
    try {
      field.select();
      return document.execCommand('copy');
    } finally {
      field.remove();
    }
  }

  button.hidden = false;
  let resetTimer;
  button.addEventListener('click', async () => {
    clearTimeout(resetTimer);
    button.disabled = true;
    status.textContent = '';
    const text = citation.textContent;
    let copied = false;
    let usedFallback = false;
    try {
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(text);
          copied = true;
        } catch {
          // Try the user-initiated fallback when clipboard access is denied.
        }
      }
      if (!copied) {
        usedFallback = true;
        copied = copyFallback(text);
      }
    } catch {
      copied = false;
    } finally {
      button.disabled = false;
      if (usedFallback) button.focus({ preventScroll: true });
    }

    button.textContent = copied ? 'Copied!' : 'Copy';
    status.textContent = copied
      ? 'Copied to clipboard.'
      : 'Copy failed. Select the citation text and copy it manually.';
    if (copied) resetTimer = setTimeout(() => { button.textContent = 'Copy'; }, 2000);
  });
})();
